// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/sfm/incremental_triangulator.h"

#include "colmap/scene/database_cache.h"
#include "colmap/scene/database_sqlite.h"
#include "colmap/scene/reconstruction_matchers.h"
#include "colmap/scene/synthetic.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

void DeleteAllPoints3D(Reconstruction& reconstruction) {
  std::vector<point3D_t> point3D_ids_to_delete;
  for (const auto point3D_id : reconstruction.Point3DIds()) {
    point3D_ids_to_delete.push_back(point3D_id);
  }
  for (const auto point3D_id : point3D_ids_to_delete) {
    reconstruction.DeletePoint3D(point3D_id);
  }
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
}

void DeleteOneObservationFromEachTrack(Reconstruction& reconstruction) {
  for (const auto& [_, point3D] : reconstruction.Points3D()) {
    ASSERT_GT(point3D.track.Length(), 0);
    reconstruction.DeleteObservation(point3D.track.Element(0).image_id,
                                     point3D.track.Element(0).point2D_idx);
  }
  EXPECT_EQ(reconstruction.ComputeNumObservations(),
            reconstruction.NumPoints3D() * (reconstruction.NumRegImages() - 1));
}

void SplitPoint3D(Reconstruction& reconstruction, point3D_t point3D_id) {
  auto& point3D = reconstruction.Point3D(point3D_id);
  ASSERT_GE(point3D.track.Length(), 4);
  Track split_track;
  for (size_t i = point3D.track.Length() / 2; i < point3D.track.Length(); ++i) {
    const auto& track_el = point3D.track.Element(i);
    split_track.AddElement(track_el);
    reconstruction.Image(track_el.image_id)
        .ResetPoint3DForPoint2D(track_el.point2D_idx);
  }
  point3D.track.Elements().resize(point3D.track.Length() / 2);
  const point3D_t new_point3D_id =
      reconstruction.AddPoint3D(point3D.xyz, split_track);
  for (const auto& track_el : split_track.Elements()) {
    reconstruction.Image(track_el.image_id)
        .SetPoint3DForPoint2D(track_el.point2D_idx, new_point3D_id);
  }
}

TEST(IncrementalTriangulator, Print) {
  Reconstruction reconstruction;
  IncrementalTriangulator triangulator(std::make_shared<CorrespondenceGraph>(),
                                       reconstruction);
  std::ostringstream stream;
  stream << triangulator;
  EXPECT_EQ(
      stream.str(),
      "IncrementalTriangulator(reconstruction=Reconstruction(num_rigs=0, "
      "num_cameras=0, num_frames=0, num_reg_frames=0, num_images=0, "
      "num_points3D=0), correspondence_graph=CorrespondenceGraph(num_images=0, "
      "num_image_pairs=0))");
}

TEST(IncrementalTriangulator, ModifiedPoints3D) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 3;
  synthetic_options.num_points3D = 50;
  SynthesizeDataset(synthetic_options, &reconstruction, database.get());

  auto cache = DatabaseCache::Create(*database, DatabaseCache::Options());

  IncrementalTriangulator triangulator(cache->CorrespondenceGraph(),
                                       reconstruction);

  EXPECT_THAT(triangulator.GetModifiedPoints3D(), testing::IsEmpty());

  auto points3D_it = reconstruction.Points3D().begin();
  const point3D_t point3D_id1 = (points3D_it++)->first;
  const point3D_t point3D_id2 = (points3D_it++)->first;

  triangulator.AddModifiedPoint3D(point3D_id1);
  EXPECT_EQ(triangulator.GetModifiedPoints3D().size(), 1);
  EXPECT_EQ(triangulator.GetModifiedPoints3D().count(point3D_id1), 1);

  triangulator.AddModifiedPoint3D(point3D_id2);
  EXPECT_EQ(triangulator.GetModifiedPoints3D().size(), 2);
  EXPECT_EQ(triangulator.GetModifiedPoints3D().count(point3D_id2), 1);

  triangulator.AddModifiedPoint3D(point3D_id1);
  EXPECT_EQ(triangulator.GetModifiedPoints3D().size(), 2);

  triangulator.ClearModifiedPoints3D();
  EXPECT_TRUE(triangulator.GetModifiedPoints3D().empty());
}

TEST(IncrementalTriangulator, ModifiedPoints3DRemovesNonExistent) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 3;
  synthetic_options.num_points3D = 10;
  SynthesizeDataset(synthetic_options, &reconstruction, database.get());

  auto cache = DatabaseCache::Create(*database, DatabaseCache::Options());

  IncrementalTriangulator triangulator(cache->CorrespondenceGraph(),
                                       reconstruction);

  auto point3D_ids = reconstruction.Point3DIds();
  ASSERT_GE(point3D_ids.size(), 1);
  const point3D_t point3D_id = *point3D_ids.begin();

  triangulator.AddModifiedPoint3D(point3D_id);
  EXPECT_EQ(triangulator.GetModifiedPoints3D().size(), 1);
  reconstruction.DeletePoint3D(point3D_id);
  EXPECT_TRUE(triangulator.GetModifiedPoints3D().empty());
}

TEST(IncrementalTriangulator, Copy) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 5;
  synthetic_options.num_points3D = 20;
  SynthesizeDataset(synthetic_options, &reconstruction, database.get());

  auto cache = DatabaseCache::Create(*database, DatabaseCache::Options());

  DeleteOneObservationFromEachTrack(reconstruction);

  IncrementalTriangulator::Options options;
  options.num_threads = 4;

  // The copy can be used after the original, with its threads, is destroyed.
  auto triangulator = std::make_unique<IncrementalTriangulator>(
      cache->CorrespondenceGraph(), reconstruction);
  EXPECT_EQ(
      triangulator->CompleteImage(options, reconstruction.RegImageIds().at(0)),
      0);
  IncrementalTriangulator copy(*triangulator);
  triangulator.reset();
  EXPECT_EQ(copy.CompleteAllTracks(options), synthetic_options.num_points3D);
}

TEST(IncrementalTriangulator, TriangulateImage) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 5;
  synthetic_options.num_points3D = 20;
  SynthesizeDataset(synthetic_options, &reconstruction, database.get());

  auto cache = DatabaseCache::Create(*database, DatabaseCache::Options());

  DeleteAllPoints3D(reconstruction);

  IncrementalTriangulator triangulator(cache->CorrespondenceGraph(),
                                       reconstruction);
  size_t total_tris = 0;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    total_tris += triangulator.TriangulateImage(
        IncrementalTriangulator::Options(), image_id);
  }

  EXPECT_EQ(reconstruction.NumPoints3D(), synthetic_options.num_points3D);
  EXPECT_EQ(total_tris,
            synthetic_options.num_points3D * reconstruction.NumRegImages());
}

TEST(IncrementalTriangulator, CompleteImage) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 5;
  synthetic_options.num_points3D = 20;
  SynthesizeDataset(synthetic_options, &reconstruction, database.get());

  auto cache = DatabaseCache::Create(*database, DatabaseCache::Options());

  DeleteOneObservationFromEachTrack(reconstruction);

  IncrementalTriangulator triangulator(cache->CorrespondenceGraph(),
                                       reconstruction);

  triangulator.CompleteImage(IncrementalTriangulator::Options(),
                             reconstruction.RegImageIds().at(0));
  EXPECT_EQ(reconstruction.NumPoints3D(), synthetic_options.num_points3D);
  EXPECT_EQ(
      reconstruction.ComputeNumObservations(),
      synthetic_options.num_points3D * (reconstruction.NumRegImages() - 1));
}

TEST(IncrementalTriangulator, CompleteTracks) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 3;
  synthetic_options.num_points3D = 20;
  SynthesizeDataset(synthetic_options, &reconstruction, database.get());

  auto cache = DatabaseCache::Create(*database, DatabaseCache::Options());

  DeleteOneObservationFromEachTrack(reconstruction);

  IncrementalTriangulator triangulator(cache->CorrespondenceGraph(),
                                       reconstruction);

  const size_t num_completions =
      triangulator.CompleteTracks(IncrementalTriangulator::Options(),
                                  {reconstruction.Points3D().begin()->first});
  EXPECT_EQ(reconstruction.NumPoints3D(), synthetic_options.num_points3D);
  EXPECT_EQ(num_completions, 1);
  EXPECT_EQ(reconstruction.ComputeNumObservations(),
            synthetic_options.num_points3D * reconstruction.NumRegImages() -
                synthetic_options.num_points3D + 1);
}

TEST(IncrementalTriangulator, CompleteAllTracks) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 3;
  synthetic_options.num_points3D = 20;
  SynthesizeDataset(synthetic_options, &reconstruction, database.get());

  auto cache = DatabaseCache::Create(*database, DatabaseCache::Options());

  DeleteOneObservationFromEachTrack(reconstruction);

  IncrementalTriangulator triangulator(cache->CorrespondenceGraph(),
                                       reconstruction);

  const size_t num_completions =
      triangulator.CompleteAllTracks(IncrementalTriangulator::Options());
  EXPECT_EQ(reconstruction.NumPoints3D(), synthetic_options.num_points3D);
  EXPECT_EQ(num_completions, synthetic_options.num_points3D);
  EXPECT_EQ(reconstruction.ComputeNumObservations(),
            synthetic_options.num_points3D * reconstruction.NumRegImages());
}

TEST(IncrementalTriangulator, CompleteAllTracksWithAbsentImage) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 2;
  synthetic_options.num_points3D = 20;
  SynthesizeDataset(synthetic_options, &reconstruction);
  DeleteAllPoints3D(reconstruction);

  // The correspondence graph may contain images that are not (yet) part of the
  // reconstruction.
  auto correspondence_graph = std::make_shared<CorrespondenceGraph>();
  for (const auto& [image_id, image] : reconstruction.Images()) {
    correspondence_graph->AddImage(image_id, image.NumPoints2D());
  }
  constexpr image_t kAbsentImageId = 100;
  correspondence_graph->AddImage(kAbsentImageId, 1);
  TwoViewGeometry two_view_geometry;
  two_view_geometry.inlier_matches.emplace_back(0, 0);
  correspondence_graph->AddTwoViewGeometry(
      reconstruction.Images().begin()->first,
      kAbsentImageId,
      two_view_geometry);
  correspondence_graph->Finalize();

  IncrementalTriangulator triangulator(correspondence_graph, reconstruction);
  EXPECT_EQ(triangulator.CompleteAllTracks(IncrementalTriangulator::Options()),
            0);
}

TEST(IncrementalTriangulator, MergeTracks) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 10;
  synthetic_options.num_points3D = 5;
  SynthesizeDataset(synthetic_options, &reconstruction, database.get());

  auto cache = DatabaseCache::Create(*database, DatabaseCache::Options());

  auto points3D_it = reconstruction.Points3D().begin();
  const point3D_t point3D_id1 = (points3D_it++)->first;
  const point3D_t point3D_id2 = (points3D_it++)->first;

  SplitPoint3D(reconstruction, point3D_id1);
  SplitPoint3D(reconstruction, point3D_id2);

  EXPECT_EQ(reconstruction.NumPoints3D(), synthetic_options.num_points3D + 2);

  IncrementalTriangulator triangulator(cache->CorrespondenceGraph(),
                                       reconstruction);

  const size_t num_merged = triangulator.MergeTracks(
      IncrementalTriangulator::Options(), {point3D_id1});
  EXPECT_EQ(num_merged, reconstruction.NumRegImages());
  EXPECT_EQ(reconstruction.NumPoints3D(), synthetic_options.num_points3D + 1);
}

TEST(IncrementalTriangulator, MergeAllTracks) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 10;
  synthetic_options.num_points3D = 5;
  SynthesizeDataset(synthetic_options, &reconstruction, database.get());

  auto cache = DatabaseCache::Create(*database, DatabaseCache::Options());

  auto points3D_it = reconstruction.Points3D().begin();
  const point3D_t point3D_id1 = (points3D_it++)->first;
  const point3D_t point3D_id2 = (points3D_it++)->first;

  SplitPoint3D(reconstruction, point3D_id1);
  SplitPoint3D(reconstruction, point3D_id2);

  EXPECT_EQ(reconstruction.NumPoints3D(), synthetic_options.num_points3D + 2);

  IncrementalTriangulator triangulator(cache->CorrespondenceGraph(),
                                       reconstruction);

  const size_t num_merged =
      triangulator.MergeAllTracks(IncrementalTriangulator::Options());
  EXPECT_EQ(num_merged, 2 * reconstruction.NumRegImages());
  EXPECT_EQ(reconstruction.NumPoints3D(), synthetic_options.num_points3D);
}

// A reconstruction in which some tracks can be completed or merged and others
// cannot.
Reconstruction SynthesizeImperfectReconstruction(
    const SyntheticDatasetOptions::MatchConfig match_config,
    Database& database) {
  SetPRNGSeed(0);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 4;
  synthetic_options.num_cameras_per_rig = 2;
  synthetic_options.num_frames_per_rig = 3;
  synthetic_options.num_points3D = 200;
  synthetic_options.track_length = 8;
  synthetic_options.match_config = match_config;
  SynthesizeDataset(synthetic_options, &reconstruction, &database);
  SyntheticNoiseOptions noise_options;
  noise_options.point2D_stddev = 1.0;
  noise_options.point3D_stddev = 0.01;
  SynthesizeNoise(noise_options, &reconstruction);

  for (const point3D_t point3D_id : reconstruction.Point3DIds()) {
    if (point3D_id % 2 == 0) {
      SplitPoint3D(reconstruction, point3D_id);
    }
    if (point3D_id % 3 == 0) {
      const Track& track = reconstruction.Point3D(point3D_id).track;
      const TrackElement track_el = track.Element(point3D_id % track.Length());
      reconstruction.DeleteObservation(track_el.image_id, track_el.point2D_idx);
    }
  }

  // Images without a pose or with bogus camera parameters.
  reconstruction.DeRegisterFrame(reconstruction.RegFrameIds().front());
  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);
  camera.SetFocalLength(1e6);

  return reconstruction;
}

class ParameterizedAllTracksTests
    : public ::testing::TestWithParam<SyntheticDatasetOptions::MatchConfig> {};

TEST_P(ParameterizedAllTracksTests, SameAsEachTrack) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const Reconstruction initial_reconstruction =
      SynthesizeImperfectReconstruction(GetParam(), *database);
  const auto cache = DatabaseCache::Create(*database, DatabaseCache::Options());
  IncrementalTriangulator::Options options;
  options.num_threads = 4;

  Reconstruction reconstruction1 = initial_reconstruction;
  IncrementalTriangulator triangulator1(cache->CorrespondenceGraph(),
                                        reconstruction1);
  Reconstruction reconstruction2 = initial_reconstruction;
  IncrementalTriangulator triangulator2(cache->CorrespondenceGraph(),
                                        reconstruction2);

  const size_t num_completed = triangulator1.CompleteAllTracks(options);
  EXPECT_GT(num_completed, 0);
  EXPECT_EQ(triangulator2.CompleteTracks(options, reconstruction2.Point3DIds()),
            num_completed);
  EXPECT_THAT(reconstruction1, ReconstructionEq(reconstruction2));

  const size_t num_merged = triangulator1.MergeAllTracks(options);
  EXPECT_GT(num_merged, 0);
  EXPECT_EQ(triangulator2.MergeTracks(options, reconstruction2.Point3DIds()),
            num_merged);
  EXPECT_THAT(reconstruction1, ReconstructionEq(reconstruction2));

  EXPECT_EQ(triangulator1.GetModifiedPoints3D(),
            triangulator2.GetModifiedPoints3D());
}

INSTANTIATE_TEST_SUITE_P(
    IncrementalTriangulator,
    ParameterizedAllTracksTests,
    ::testing::Values(SyntheticDatasetOptions::MatchConfig::EXHAUSTIVE,
                      SyntheticDatasetOptions::MatchConfig::CHAINED));

class ParameterizedCompleteImageTests
    : public ::testing::TestWithParam<
          std::tuple<SyntheticDatasetOptions::MatchConfig, int>> {};

// With a single thread, all 2D points are tried one after the other.
TEST_P(ParameterizedCompleteImageTests, SameAsSingleThread) {
  const auto [match_config, max_transitivity] = GetParam();
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction1 =
      SynthesizeImperfectReconstruction(match_config, *database);
  for (const point3D_t point3D_id : reconstruction1.Point3DIds()) {
    if (point3D_id % 5 == 1) {
      reconstruction1.DeletePoint3D(point3D_id);
    }
  }
  Reconstruction reconstruction2 = reconstruction1;
  const size_t num_points3D = reconstruction1.NumPoints3D();
  const size_t num_observations = reconstruction1.ComputeNumObservations();

  const auto cache = DatabaseCache::Create(*database, DatabaseCache::Options());
  IncrementalTriangulator triangulator1(cache->CorrespondenceGraph(),
                                        reconstruction1);
  IncrementalTriangulator triangulator2(cache->CorrespondenceGraph(),
                                        reconstruction2);
  IncrementalTriangulator::Options options1;
  options1.max_transitivity = max_transitivity;
  options1.num_threads = 4;
  IncrementalTriangulator::Options options2 = options1;
  options2.num_threads = 1;

  size_t num_completed = 0;
  for (const image_t image_id : reconstruction1.RegImageIds()) {
    const size_t num_completed_in_image =
        triangulator1.CompleteImage(options1, image_id);
    EXPECT_EQ(triangulator2.CompleteImage(options2, image_id),
              num_completed_in_image);
    num_completed += num_completed_in_image;
  }

  // Existing 3D points have new observations, and there are new 3D points.
  size_t modified_track_length = 0;
  for (const point3D_t point3D_id : triangulator1.GetModifiedPoints3D()) {
    modified_track_length += reconstruction1.Point3D(point3D_id).track.Length();
  }
  EXPECT_GT(modified_track_length, num_completed);
  EXPECT_GT(reconstruction1.NumPoints3D(), num_points3D);
  EXPECT_EQ(reconstruction1.ComputeNumObservations(),
            num_observations + num_completed);

  EXPECT_THAT(reconstruction1, ReconstructionEq(reconstruction2));
  EXPECT_EQ(triangulator1.GetModifiedPoints3D(),
            triangulator2.GetModifiedPoints3D());
}

INSTANTIATE_TEST_SUITE_P(
    IncrementalTriangulator,
    ParameterizedCompleteImageTests,
    ::testing::Combine(
        ::testing::Values(SyntheticDatasetOptions::MatchConfig::EXHAUSTIVE,
                          SyntheticDatasetOptions::MatchConfig::CHAINED),
        ::testing::Values(1, 3)));

// Completing the 3D point of the first 2D point in image 1 also adds the second
// 2D point, which could not be triangulated before. From there, one more
// observation can be added.
TEST(IncrementalTriangulator, CompleteImageWithAddedPoint2D) {
  const Eigen::Vector3d xyz(0.1, 0.2, 5);
  Reconstruction initial_reconstruction;
  const Camera camera = Camera::CreateFromModelId(
      /*camera_id=*/1, SimplePinholeCameraModel::model_id, 1000, 1000, 1000);
  initial_reconstruction.AddCameraWithTrivialRig(camera);
  auto correspondence_graph = std::make_shared<CorrespondenceGraph>();
  // All images but the second have almost the same projection center.
  const std::vector<double> centers = {0, 1, 0.001, 0.002};
  for (size_t i = 0; i < centers.size(); ++i) {
    const Rigid3d cam_from_world(Eigen::Quaterniond::Identity(),
                                 Eigen::Vector3d(-centers[i], 0, 0));
    const Eigen::Vector2d xy = *camera.ImgFromCam(cam_from_world * xyz);
    Image image;
    image.SetImageId(i + 1);
    image.SetName(std::to_string(i + 1));
    image.SetCameraId(camera.camera_id);
    image.SetPoints2D(std::vector<Eigen::Vector2d>(i == 0 ? 2 : 1, xy));
    correspondence_graph->AddImage(image.ImageId(), image.NumPoints2D());
    initial_reconstruction.AddImageWithTrivialFrame(std::move(image),
                                                    cam_from_world);
  }
  const auto add_match = [&](const image_t image_id1,
                             const point2D_t point2D_idx1,
                             const image_t image_id2,
                             const point2D_t point2D_idx2) {
    TwoViewGeometry two_view_geometry;
    two_view_geometry.inlier_matches.emplace_back(point2D_idx1, point2D_idx2);
    correspondence_graph->AddTwoViewGeometry(
        image_id1, image_id2, two_view_geometry);
  };
  add_match(1, 0, 2, 0);
  add_match(2, 0, 3, 0);
  add_match(1, 1, 3, 0);
  add_match(1, 1, 4, 0);
  correspondence_graph->Finalize();
  Track track;
  track.AddElement(1, 0);
  track.AddElement(2, 0);
  const point3D_t point3D_id = initial_reconstruction.AddPoint3D(xyz, track);

  IncrementalTriangulator::Options options;
  options.complete_max_transitivity = 2;
  for (const int num_threads : {1, 4}) {
    options.num_threads = num_threads;
    Reconstruction reconstruction = initial_reconstruction;
    IncrementalTriangulator triangulator(correspondence_graph, reconstruction);
    EXPECT_EQ(triangulator.CompleteImage(options, /*image_id=*/1), 3);
    EXPECT_EQ(reconstruction.NumPoints3D(), 1);
    EXPECT_EQ(reconstruction.Point3D(point3D_id).track.Length(), 5);
  }
}

TEST(IncrementalTriangulator, Retriangulate) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 5;
  synthetic_options.num_points3D = 20;
  SynthesizeDataset(synthetic_options, &reconstruction, database.get());

  DeleteAllPoints3D(reconstruction);

  auto cache = DatabaseCache::Create(*database, DatabaseCache::Options());

  IncrementalTriangulator triangulator(cache->CorrespondenceGraph(),
                                       reconstruction);

  const size_t num_tris =
      triangulator.Retriangulate(IncrementalTriangulator::Options());
  EXPECT_EQ(num_tris,
            synthetic_options.num_points3D * reconstruction.NumRegImages());
  EXPECT_EQ(reconstruction.NumPoints3D(), synthetic_options.num_points3D);
}

}  // namespace
}  // namespace colmap
