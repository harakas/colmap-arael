// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/sfm/observation_manager.h"

#include "colmap/estimators/alignment.h"
#include "colmap/geometry/triangulation.h"
#include "colmap/math/math.h"
#include "colmap/scene/camera.h"
#include "colmap/scene/projection.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/logging.h"
#include "colmap/util/threading.h"

#include <algorithm>
#include <cassert>
#include <limits>

namespace colmap {
namespace {

// Call the function for each 3D point using multiple threads. The points are
// split into chunks and the function collects the output for its point in the
// result of the chunk. Returns the results in the order of the points.
template <typename Result, typename Func>
std::vector<Result> ProcessPoints3DInChunks(
    const FlatHashSet<point3D_t>& point3D_ids,
    const int num_threads,
    const Func& func) {
  constexpr size_t kChunkSize = 4096;
  const std::vector<point3D_t> ordered_point3D_ids(point3D_ids.begin(),
                                                   point3D_ids.end());
  const size_t num_chunks =
      (ordered_point3D_ids.size() + kChunkSize - 1) / kChunkSize;
  std::vector<Result> results(num_chunks);

  const auto process_chunk = [&](const size_t chunk_idx) {
    const size_t end =
        std::min((chunk_idx + 1) * kChunkSize, ordered_point3D_ids.size());
    for (size_t i = chunk_idx * kChunkSize; i < end; ++i) {
      func(ordered_point3D_ids[i], results[chunk_idx]);
    }
  };

  const size_t num_effective_threads =
      std::min<size_t>(GetEffectiveNumThreads(num_threads), num_chunks);
  if (num_effective_threads <= 1) {
    for (size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
      process_chunk(chunk_idx);
    }
    return results;
  }

  ThreadPool thread_pool(num_effective_threads);
  for (size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    thread_pool.AddTask(process_chunk, chunk_idx);
  }
  thread_pool.Wait();
  return results;
}

}  // namespace

bool MergeAndFilterReconstructions(const double max_reproj_error,
                                   const Reconstruction& src_reconstruction,
                                   Reconstruction& tgt_reconstruction) {
  if (!MergeReconstructions(
          max_reproj_error, src_reconstruction, tgt_reconstruction)) {
    return false;
  }
  ObservationManager(tgt_reconstruction)
      .FilterAllPoints3D(max_reproj_error, /*min_tri_angle=*/0);
  return true;
}

ObservationManager::ObservationManager(
    class Reconstruction& reconstruction,
    std::shared_ptr<const CorrespondenceGraph> correspondence_graph)
    : reconstruction_(reconstruction),
      correspondence_graph_(std::move(correspondence_graph)) {
  // Add image pairs.
  if (correspondence_graph_) {
    image_pair_stats_.reserve(correspondence_graph_->NumImagePairs());
    for (const auto& [pair_id, num_matches] :
         correspondence_graph_->NumMatchesBetweenAllImages()) {
      ImagePairStat image_pair_stat;
      image_pair_stat.num_total_corrs = num_matches;
      image_pair_stats_.emplace(pair_id, image_pair_stat);
    }
  }

  // Add image stats.
  image_stats_.reserve(reconstruction_.NumImages());
  for (const auto& [image_id, image] : reconstruction_.Images()) {
    image_stats_.emplace(image_id, InitImageStat(image_id, image));
  }

  // If an existing model was loaded from disk and there were already images
  // registered previously, we need to initialize the observation bookkeeping.
  const auto& reg_frame_ids = reconstruction_.RegFrameIds();
  reg_frame_ids_.insert(reg_frame_ids.begin(), reg_frame_ids.end());
  for (const image_t image_id : reconstruction_.RegImageIds()) {
    const Image& image = reconstruction_.Image(image_id);
    for (point2D_t point2D_idx = 0; point2D_idx < image.NumPoints2D();
         ++point2D_idx) {
      if (image.Point2D(point2D_idx).HasPoint3D()) {
        SetObservationAsTriangulated(
            image_id, point2D_idx, /*is_continued_point3D=*/false);
      }
      if (correspondence_graph_) {
        const auto corr_range =
            correspondence_graph_->FindCorrespondences(image_id, point2D_idx);
        for (const auto* corr = corr_range.beg; corr < corr_range.end; ++corr) {
          image_stats_[corr->image_id].num_visible_correspondences += 1;
        }
      }
    }
  }
}

void ObservationManager::AddImage(const image_t image_id) {
  THROW_CHECK(image_stats_.find(image_id) == image_stats_.end())
      << "Image " << image_id << " already exists in the ObservationManager";
  THROW_CHECK(reconstruction_.ExistsImage(image_id))
      << "Image " << image_id << " must be added to the Reconstruction first";
  if (correspondence_graph_) {
    THROW_CHECK(correspondence_graph_->ExistsImage(image_id))
        << "Image " << image_id
        << " must be added to the CorrespondenceGraph first";
  }
  const Image& image = reconstruction_.Image(image_id);
  auto& stats = image_stats_.emplace(image_id, InitImageStat(image_id, image))
                    .first->second;
  if (!correspondence_graph_) {
    return;
  }

  // Collect neighbor images and catch up visibility from already-registered
  // neighbors (both correspondences and already-triangulated 3D points).
  const auto& images = reconstruction_.Images();
  FlatHashSet<image_t> neighbors;
  for (point2D_t point2D_idx = 0; point2D_idx < image.NumPoints2D();
       ++point2D_idx) {
    const auto range =
        correspondence_graph_->FindCorrespondences(image_id, point2D_idx);
    for (const auto* corr = range.beg; corr < range.end; ++corr) {
      const auto image_it = images.find(corr->image_id);
      if (image_it == images.end()) {
        continue;
      }
      neighbors.insert(corr->image_id);
      const Image& neighbor = image_it->second;
      if (reg_frame_ids_.contains(neighbor.FrameId())) {
        ++stats.num_visible_correspondences;
        if (neighbor.Point2D(corr->point2D_idx).HasPoint3D()) {
          IncrementCorrespondenceHasPoint3D(image_id, point2D_idx);
        }
      }
    }
  }

  for (const image_t neighbor_id : neighbors) {
    const auto it = image_stats_.find(neighbor_id);
    if (it == image_stats_.end()) {
      continue;
    }
    const image_pair_t pair_id = ImagePairToPairId(image_id, neighbor_id);
    ImagePairStat pair_stats;
    pair_stats.num_total_corrs =
        correspondence_graph_->NumMatchesBetweenImages(image_id, neighbor_id);
    image_pair_stats_.try_emplace(pair_id, pair_stats);
    auto& neighbor_stats = it->second;
    neighbor_stats.num_observations =
        correspondence_graph_->NumObservationsForImage(neighbor_id);
    neighbor_stats.num_correspondences =
        correspondence_graph_->NumCorrespondencesForImage(neighbor_id);
  }
}

ObservationManager::ImageStat ObservationManager::InitImageStat(
    const image_t image_id, const Image& image) const {
  const Camera& camera = *image.CameraPtr();
  ImageStat image_stat;
  image_stat.point3D_visibility_pyramid = VisibilityPyramid(
      kNumPoint3DVisibilityPyramidLevels, camera.width, camera.height);
  image_stat.num_visible_correspondences = 0;
  image_stat.num_correspondences_have_point3D.resize(image.NumPoints2D(), 0);
  image_stat.num_visible_points3D = 0;
  if (correspondence_graph_ && correspondence_graph_->ExistsImage(image_id)) {
    image_stat.num_observations =
        correspondence_graph_->NumObservationsForImage(image_id);
    image_stat.num_correspondences =
        correspondence_graph_->NumCorrespondencesForImage(image_id);
  }
  return image_stat;
}

void ObservationManager::IncrementCorrespondenceHasPoint3D(
    const image_t image_id, const point2D_t point2D_idx) {
  const Image& image = reconstruction_.Image(image_id);
  const Point2D& point2D = image.Point2D(point2D_idx);
  ImageStat& stats = image_stats_.at(image_id);

  stats.num_correspondences_have_point3D[point2D_idx] += 1;
  if (stats.num_correspondences_have_point3D[point2D_idx] == 1) {
    stats.num_visible_points3D += 1;
    stats.point3D_visibility_pyramid.SetPoint(point2D.xy(0), point2D.xy(1));
  }

  THROW_CHECK_LE(stats.num_visible_points3D, stats.num_observations);
}

void ObservationManager::DecrementCorrespondenceHasPoint3D(
    const image_t image_id, const point2D_t point2D_idx) {
  const Image& image = reconstruction_.Image(image_id);
  const Point2D& point2D = image.Point2D(point2D_idx);
  ImageStat& stats = image_stats_.at(image_id);

  THROW_CHECK_GT(stats.num_correspondences_have_point3D[point2D_idx], 0)
      << "Correspondence counter underflow for image " << image_id
      << " point2D " << point2D_idx;
  stats.num_correspondences_have_point3D[point2D_idx] -= 1;
  if (stats.num_correspondences_have_point3D[point2D_idx] == 0) {
    stats.num_visible_points3D -= 1;
    stats.point3D_visibility_pyramid.ResetPoint(point2D.xy(0), point2D.xy(1));
  }

  THROW_CHECK_LE(stats.num_visible_points3D, stats.num_observations);
}

void ObservationManager::SetObservationAsTriangulated(
    const image_t image_id,
    const point2D_t point2D_idx,
    const bool is_continued_point3D) {
  if (correspondence_graph_ == nullptr) {
    return;
  }
  const Image& image = reconstruction_.Image(image_id);
  THROW_CHECK(image.HasPose());

  const Point2D& point2D = image.Point2D(point2D_idx);
  THROW_CHECK(point2D.HasPoint3D());

  const auto corr_range =
      correspondence_graph_->FindCorrespondences(image_id, point2D_idx);
  for (const auto* corr = corr_range.beg; corr < corr_range.end; ++corr) {
    Image& corr_image = reconstruction_.Image(corr->image_id);
    const Point2D& corr_point2D = corr_image.Point2D(corr->point2D_idx);
    IncrementCorrespondenceHasPoint3D(corr->image_id, corr->point2D_idx);
    // Update number of shared 3D points between image pairs and make sure to
    // only count the correspondences once (not twice forward and backward).
    if (point2D.point3D_id == corr_point2D.point3D_id &&
        (is_continued_point3D || image_id < corr->image_id)) {
      const image_pair_t pair_id = ImagePairToPairId(image_id, corr->image_id);
      auto& stats = image_pair_stats_[pair_id];
      stats.num_tri_corrs += 1;
      THROW_CHECK_LE(stats.num_tri_corrs, stats.num_total_corrs)
          << "The correspondence graph must not contain duplicate matches: "
          << corr->image_id << " " << corr->point2D_idx;
    }
  }
}

void ObservationManager::ResetTriObservations(const image_t image_id,
                                              const point2D_t point2D_idx,
                                              const bool is_deleted_point3D) {
  if (correspondence_graph_ == nullptr) {
    return;
  }
  const Image& image = reconstruction_.Image(image_id);
  THROW_CHECK(image.HasPose());
  const Point2D& point2D = image.Point2D(point2D_idx);
  THROW_CHECK(point2D.HasPoint3D());

  const auto corr_range =
      correspondence_graph_->FindCorrespondences(image_id, point2D_idx);
  for (const auto* corr = corr_range.beg; corr < corr_range.end; ++corr) {
    Image& corr_image = reconstruction_.Image(corr->image_id);
    const Point2D& corr_point2D = corr_image.Point2D(corr->point2D_idx);
    DecrementCorrespondenceHasPoint3D(corr->image_id, corr->point2D_idx);
    // Update number of shared 3D points between image pairs and make sure to
    // only count the correspondences once (not twice forward and backward).
    if (point2D.point3D_id == corr_point2D.point3D_id &&
        (!is_deleted_point3D || image_id < corr->image_id)) {
      const image_pair_t pair_id = ImagePairToPairId(image_id, corr->image_id);
      THROW_CHECK_GT(image_pair_stats_[pair_id].num_tri_corrs, 0)
          << "The scene graph must not contain duplicate matches";
      image_pair_stats_[pair_id].num_tri_corrs -= 1;
    }
  }
}

point3D_t ObservationManager::AddPoint3D(const Eigen::Vector3d& xyz,
                                         const Track& track,
                                         const Eigen::Vector3ub& color) {
  const point3D_t point3D_id = reconstruction_.AddPoint3D(xyz, track, color);

  for (const auto& track_el : track.Elements()) {
    SetObservationAsTriangulated(track_el.image_id,
                                 track_el.point2D_idx,
                                 /*is_continued_point3D=*/false);
  }

  return point3D_id;
}

void ObservationManager::AddObservation(const point3D_t point3D_id,
                                        const TrackElement& track_el) {
  reconstruction_.AddObservation(point3D_id, track_el);
  SetObservationAsTriangulated(
      track_el.image_id, track_el.point2D_idx, /*is_continued_point3D=*/true);
}

void ObservationManager::DeletePoint3D(const point3D_t point3D_id) {
  // Note: Do not change order of these instructions, especially with respect to
  // `ObservationManager::ResetTriObservations`
  const Track& track = reconstruction_.Point3D(point3D_id).track;
  for (const auto& track_el : track.Elements()) {
    ResetTriObservations(
        track_el.image_id, track_el.point2D_idx, /*is_deleted_point3D=*/true);
  }

  reconstruction_.DeletePoint3D(point3D_id);
}

void ObservationManager::DeleteObservation(const image_t image_id,
                                           const point2D_t point2D_idx) {
  // Note: Do not change order of these instructions, especially with respect to
  // `ObservationManager::ResetTriObservations`
  Image& image = reconstruction_.Image(image_id);
  const point3D_t point3D_id = image.Point2D(point2D_idx).point3D_id;
  struct Point3D& point3D = reconstruction_.Point3D(point3D_id);

  if (point3D.track.Length() <= 2) {
    DeletePoint3D(point3D_id);
    return;
  }

  ResetTriObservations(image_id, point2D_idx, /*is_deleted_point3D=*/false);
  reconstruction_.DeleteObservation(image_id, point2D_idx);
}

point3D_t ObservationManager::MergePoints3D(const point3D_t point3D_id1,
                                            const point3D_t point3D_id2) {
  const Track& track1 = reconstruction_.Point3D(point3D_id1).track;
  for (const auto& track_el : track1.Elements()) {
    ResetTriObservations(
        track_el.image_id, track_el.point2D_idx, /*is_deleted_point3D=*/true);
  }
  const Track& track2 = reconstruction_.Point3D(point3D_id2).track;
  for (const auto& track_el : track2.Elements()) {
    ResetTriObservations(
        track_el.image_id, track_el.point2D_idx, /*is_deleted_point3D=*/true);
  }

  const point3D_t merged_point3D_id =
      reconstruction_.MergePoints3D(point3D_id1, point3D_id2);

  const Track track = reconstruction_.Point3D(merged_point3D_id).track;
  for (const auto& track_el : track.Elements()) {
    SetObservationAsTriangulated(track_el.image_id,
                                 track_el.point2D_idx,
                                 /*is_continued_point3D=*/false);
  }
  return merged_point3D_id;
}

size_t ObservationManager::FilterPoints3D(
    const double max_reproj_error,
    const double min_tri_angle,
    const FlatHashSet<point3D_t>& point3D_ids,
    const int num_threads) {
  // Important: First filter observations and points with large reprojection
  // error, so that observations with large reprojection error do not make
  // a point stable through a large triangulation angle.
  size_t num_filtered_observations = 0;
  num_filtered_observations += FilterPoints3DWithLargeReprojectionError(
      max_reproj_error, point3D_ids, ReprojectionErrorType::PIXEL, num_threads);
  num_filtered_observations += FilterPoints3DWithSmallTriangulationAngle(
      min_tri_angle, point3D_ids, num_threads);
  return num_filtered_observations;
}

size_t ObservationManager::FilterPoints3DInImages(
    const double max_reproj_error,
    const double min_tri_angle,
    const FlatHashSet<image_t>& image_ids,
    const int num_threads) {
  FlatHashSet<point3D_t> point3D_ids;
  for (const image_t image_id : image_ids) {
    const Image& image = reconstruction_.Image(image_id);
    for (const Point2D& point2D : image.Points2D()) {
      if (point2D.HasPoint3D()) {
        point3D_ids.insert(point2D.point3D_id);
      }
    }
  }
  return FilterPoints3D(
      max_reproj_error, min_tri_angle, point3D_ids, num_threads);
}

size_t ObservationManager::FilterAllPoints3D(const double max_reproj_error,
                                             const double min_tri_angle,
                                             const int num_threads) {
  return FilterPoints3D(max_reproj_error,
                        min_tri_angle,
                        reconstruction_.Point3DIds(),
                        num_threads);
}

size_t ObservationManager::FilterPoints3DWithShortTracks(
    const size_t min_track_length) {
  size_t num_filtered_observations = 0;
  const FlatHashSet<point3D_t> point3D_ids = reconstruction_.Point3DIds();
  for (const point3D_t point3D_id : point3D_ids) {
    const struct Point3D& point3D = reconstruction_.Point3D(point3D_id);
    if (point3D.track.Length() < min_track_length) {
      num_filtered_observations += point3D.track.Length();
      DeletePoint3D(point3D_id);
    }
  }
  return num_filtered_observations;
}

size_t ObservationManager::FilterObservationsWithNegativeDepth(
    const double min_relative_depth) {
  THROW_CHECK_GE(min_relative_depth, 0);
  THROW_CHECK_LT(min_relative_depth, 1);
  // Same as in HasPointPositiveDepth.
  constexpr double kMinDepth = std::numeric_limits<double>::epsilon();
  size_t num_filtered = 0;
  std::vector<std::pair<point2D_t, double>> depths;
  std::vector<double> positive_depths;
  for (const frame_t frame_id : reconstruction_.RegFrameIds()) {
    for (const data_t& data_id : reconstruction_.Frame(frame_id).ImageIds()) {
      const Image& image = reconstruction_.Image(data_id.id);
      if (image.CameraPtr()->IsSpherical()) {
        continue;
      }
      const Eigen::Matrix3x4d cam_from_world = image.CamFromWorld().ToMatrix();
      depths.clear();
      positive_depths.clear();
      for (point2D_t point2D_idx = 0; point2D_idx < image.NumPoints2D();
           ++point2D_idx) {
        const Point2D& point2D = image.Point2D(point2D_idx);
        if (point2D.HasPoint3D()) {
          const struct Point3D& point3D =
              reconstruction_.Point3D(point2D.point3D_id);
          const double depth =
              cam_from_world.row(2).dot(point3D.xyz.homogeneous());
          depths.emplace_back(point2D_idx, depth);
          if (depth >= kMinDepth) {
            positive_depths.push_back(depth);
          }
        }
      }

      double min_depth = kMinDepth;
      if (min_relative_depth > 0 && !positive_depths.empty()) {
        min_depth =
            std::max(min_depth, min_relative_depth * Median(positive_depths));
      }

      for (const auto& [point2D_idx, depth] : depths) {
        // Deleting an observation can delete the 3D point and with it another
        // observation in the same image.
        if (!(depth >= min_depth) && image.Point2D(point2D_idx).HasPoint3D()) {
          DeleteObservation(data_id.id, point2D_idx);
          num_filtered += 1;
        }
      }
    }
  }
  return num_filtered;
}

std::vector<point3D_t>
ObservationManager::FindPoints3DWithSmallTriangulationAngle(
    const double min_tri_angle,
    const FlatHashSet<point3D_t>& point3D_ids,
    const int num_threads) const {
  // Minimum triangulation angle in radians.
  const double min_tri_angle_rad = DegToRad(min_tri_angle);

  struct ChunkResult {
    // Cache for image projection centers.
    FlatHashMap<image_t, Eigen::Vector3d> proj_centers;
    std::vector<point3D_t> point3D_ids;
  };
  const auto chunk_results = ProcessPoints3DInChunks<ChunkResult>(
      point3D_ids,
      num_threads,
      [&](const point3D_t point3D_id, ChunkResult& result) {
        if (reconstruction_.ExistsPoint3D(point3D_id) &&
            !HasPoint3DSufficientTriangulationAngle(
                point3D_id, min_tri_angle_rad, result.proj_centers)) {
          result.point3D_ids.push_back(point3D_id);
        }
      });

  std::vector<point3D_t> small_angle_point3D_ids;
  for (const ChunkResult& result : chunk_results) {
    small_angle_point3D_ids.insert(small_angle_point3D_ids.end(),
                                   result.point3D_ids.begin(),
                                   result.point3D_ids.end());
  }
  return small_angle_point3D_ids;
}

size_t ObservationManager::FilterPoints3DWithSmallTriangulationAngle(
    const double min_tri_angle,
    const FlatHashSet<point3D_t>& point3D_ids,
    const int num_threads) {
  size_t num_filtered_observations = 0;
  for (const point3D_t point3D_id : FindPoints3DWithSmallTriangulationAngle(
           min_tri_angle, point3D_ids, num_threads)) {
    num_filtered_observations +=
        reconstruction_.Point3D(point3D_id).track.Length();
    DeletePoint3D(point3D_id);
  }
  return num_filtered_observations;
}

bool ObservationManager::HasPoint3DSufficientTriangulationAngle(
    const point3D_t point3D_id,
    const double min_tri_angle_rad,
    FlatHashMap<image_t, Eigen::Vector3d>& proj_centers) const {
  const struct Point3D& point3D = reconstruction_.Point3D(point3D_id);

  // Calculate triangulation angle for all pairwise combinations of image
  // poses in the track.
  for (size_t i1 = 0; i1 < point3D.track.Length(); ++i1) {
    const image_t image_id1 = point3D.track.Element(i1).image_id;

    Eigen::Vector3d proj_center1;
    if (proj_centers.count(image_id1) == 0) {
      const Image& image1 = reconstruction_.Image(image_id1);
      proj_center1 = image1.ProjectionCenter();
      proj_centers.emplace(image_id1, proj_center1);
    } else {
      proj_center1 = proj_centers.at(image_id1);
    }

    for (size_t i2 = 0; i2 < i1; ++i2) {
      const image_t image_id2 = point3D.track.Element(i2).image_id;
      const Eigen::Vector3d& proj_center2 = proj_centers.at(image_id2);

      const double tri_angle =
          CalculateTriangulationAngle(proj_center1, proj_center2, point3D.xyz);
      if (tri_angle >= min_tri_angle_rad) {
        return true;
      }
    }
  }

  return false;
}

size_t ObservationManager::FilterPoints3DWithLargeReprojectionError(
    const double max_error,
    const FlatHashSet<point3D_t>& point3D_ids,
    const ReprojectionErrorType error_type,
    const int num_threads) {
  struct FilteredPoint3D {
    point3D_t point3D_id;
    std::vector<TrackElement> track_els_to_delete;
  };
  using ChunkResult = std::vector<FilteredPoint3D>;

  // Only depends on and modifies the given 3D point.
  const auto test_point3D = [&](const point3D_t point3D_id,
                                ChunkResult& filtered_points3D) {
    if (!reconstruction_.ExistsPoint3D(point3D_id)) {
      return;
    }

    struct Point3D& point3D = reconstruction_.Point3D(point3D_id);

    if (point3D.track.Length() < 2) {
      filtered_points3D.push_back({point3D_id, point3D.track.Elements()});
      return;
    }

    double error_sum = 0.0;
    std::vector<TrackElement> track_els_to_delete;

    for (const auto& track_el : point3D.track.Elements()) {
      const Image& image = reconstruction_.Image(track_el.image_id);
      const Camera& camera = *image.CameraPtr();
      const Point2D& point2D = image.Point2D(track_el.point2D_idx);

      // Each case reports observation_error in the same units as max_error
      // (pixels, normalized chord length, or degrees). Degenerate observations
      // that must always be filtered report an infinite error.
      double observation_error = 0.0;
      switch (error_type) {
        case ReprojectionErrorType::PIXEL:
          observation_error = std::sqrt(CalculateSquaredReprojectionError(
              point2D.xy, point3D.xyz, image.CamFromWorld(), camera));
          break;
        case ReprojectionErrorType::NORMALIZED: {
          const Eigen::Vector3d point3D_in_cam =
              image.CamFromWorld() * point3D.xyz;
          if (camera.IsPerspective()) {
            constexpr double kMinDepth = 1e-12;
            const std::optional<Eigen::Vector2d> cam_point =
                camera.CamFromImg(point2D.xy);
            observation_error =
                (point3D_in_cam.z() >= kMinDepth && cam_point.has_value())
                    ? (point3D_in_cam.hnormalized().head<2>() - *cam_point)
                          .norm()
                    : std::numeric_limits<double>::infinity();
          } else {
            // Omnidirectional cameras (e.g. EQUIRECTANGULAR) have no pinhole
            // z-divide and legitimately observe points behind the local +Z
            // axis, so the cheirality gate and 2D CamFromImg above do not
            // apply. Compare unit bearings instead (chord distance ~= angle for
            // small errors, consistent with the normalized threshold).
            const std::optional<Eigen::Vector3d> cam_ray =
                camera.CamRayFromImg(point2D.xy);
            observation_error =
                cam_ray.has_value()
                    ? (point3D_in_cam.normalized() - *cam_ray).norm()
                    : std::numeric_limits<double>::infinity();
          }
          break;
        }
        case ReprojectionErrorType::ANGULAR:
          observation_error = RadToDeg(CalculateAngularReprojectionError(
              point2D.xy, point3D.xyz, image.CamFromWorld(), camera));
          break;
      }

      if (observation_error > max_error) {
        track_els_to_delete.push_back(track_el);
      } else {
        error_sum += observation_error;
      }
    }

    if (track_els_to_delete.size() < point3D.track.Length() - 1) {
      point3D.error =
          error_sum / (point3D.track.Length() - track_els_to_delete.size());
    }
    if (!track_els_to_delete.empty()) {
      filtered_points3D.push_back({point3D_id, std::move(track_els_to_delete)});
    }
  };

  size_t num_filtered_observations = 0;
  for (const ChunkResult& filtered_points3D :
       ProcessPoints3DInChunks<ChunkResult>(
           point3D_ids, num_threads, test_point3D)) {
    for (const auto& [point3D_id, track_els_to_delete] : filtered_points3D) {
      const size_t track_length =
          reconstruction_.Point3D(point3D_id).track.Length();
      if (track_els_to_delete.size() + 1 >= track_length) {
        num_filtered_observations += track_length;
        DeletePoint3D(point3D_id);
      } else {
        num_filtered_observations += track_els_to_delete.size();
        for (const auto& track_el : track_els_to_delete) {
          DeleteObservation(track_el.image_id, track_el.point2D_idx);
        }
      }
    }
  }

  return num_filtered_observations;
}

void ObservationManager::RegisterFrame(const frame_t frame_id) {
  const Frame& frame = reconstruction_.Frame(frame_id);
  for (const data_t& data_id : frame.ImageIds()) {
    Image& image = reconstruction_.Image(data_id.id);
    const auto num_points2D = image.NumPoints2D();
    for (point2D_t point2D_idx = 0; point2D_idx < num_points2D; ++point2D_idx) {
      if (correspondence_graph_) {
        const auto corr_range =
            correspondence_graph_->FindCorrespondences(data_id.id, point2D_idx);
        for (const auto* corr = corr_range.beg; corr < corr_range.end; ++corr) {
          image_stats_[corr->image_id].num_visible_correspondences += 1;
        }
      }
    }
  }
  reconstruction_.RegisterFrame(frame_id);
  reg_frame_ids_.insert(frame_id);
}

void ObservationManager::DeRegisterFrame(const frame_t frame_id) {
  const Frame& frame = reconstruction_.Frame(frame_id);
  for (const data_t& data_id : frame.ImageIds()) {
    Image& image = reconstruction_.Image(data_id.id);
    const auto num_points2D = image.NumPoints2D();
    for (point2D_t point2D_idx = 0; point2D_idx < num_points2D; ++point2D_idx) {
      if (correspondence_graph_) {
        const auto corr_range =
            correspondence_graph_->FindCorrespondences(data_id.id, point2D_idx);
        for (const auto* corr = corr_range.beg; corr < corr_range.end; ++corr) {
          auto& stats = image_stats_[corr->image_id];
          THROW_CHECK_GT(stats.num_visible_correspondences, 0)
              << "Visible correspondences underflow for image "
              << corr->image_id << " when deregistering frame " << frame_id;
          stats.num_visible_correspondences -= 1;
        }
      }
      if (image.Point2D(point2D_idx).HasPoint3D()) {
        DeleteObservation(data_id.id, point2D_idx);
      }
    }
  }
  reconstruction_.DeRegisterFrame(frame_id);
  reg_frame_ids_.erase(frame_id);
}

std::vector<frame_t> ObservationManager::FindFramesToFilter(
    const double min_focal_length_ratio,
    const double max_focal_length_ratio,
    const double max_extra_param,
    const int min_num_observations) const {
  std::vector<frame_t> frame_ids;
  for (const frame_t frame_id : reconstruction_.RegFrameIds()) {
    const Frame& frame = reconstruction_.Frame(frame_id);
    bool bogus_camera = false;
    int num_observations = 0;
    for (const data_t& data_id : frame.ImageIds()) {
      const Image& image = reconstruction_.Image(data_id.id);
      num_observations += image.NumPoints3D();
      if (image.CameraPtr()->HasBogusParams(min_focal_length_ratio,
                                            max_focal_length_ratio,
                                            max_extra_param)) {
        bogus_camera = true;
        break;
      }
    }
    if (bogus_camera || num_observations < min_num_observations) {
      frame_ids.push_back(frame_id);
    }
  }
  return frame_ids;
}

std::ostream& operator<<(std::ostream& stream,
                         const ObservationManager& obs_manager) {
  stream << "ObservationManager(reconstruction=" << obs_manager.reconstruction_
         << ", correspondence_graph=";
  if (obs_manager.correspondence_graph_ == nullptr) {
    stream << "null";
  } else {
    stream << obs_manager.correspondence_graph_;
  }
  stream << ")";
  return stream;
}

}  // namespace colmap
