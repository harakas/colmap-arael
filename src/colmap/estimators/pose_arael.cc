// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/pose_arael.h"

#include "colmap/estimators/bundle_adjustment_arael_internal.h"
#include "colmap/util/logging.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <arael/eigen.hpp>
#include <pose_problem.hpp>

namespace colmap {
namespace {

namespace pose_problem = colmap_arael::pose_problem;

pose_problem::LmConfig CreateLmConfig(
    const AbsolutePoseRefinementOptions& options) {
  // Nielsen's damping schedule, starting where Ceres' does.
  pose_problem::LmConfig config = pose_problem::LmConfig::ill_conditioned();
  config.initial_lambda = 1e-4;
  config.num_threads = 1;
  config.max_iters = options.max_num_iterations;
  // Ceres' relative cost tolerance: the first small step ends the solve.
  config.min_iters = 1;
  config.patience = 1;
  config.rel_precision = 1e-6;
  // As in Ceres, a parameter that no observation depends on, such as the
  // distortion of a point on the optical axis, stays where it is.
  config.min_diagonal = 1e-6;
  return config;
}

bool AllFinite(const Rigid3d& pose, const Camera& camera) {
  return pose.params.allFinite() &&
         std::all_of(camera.params.begin(),
                     camera.params.end(),
                     [](const double param) { return std::isfinite(param); });
}

}  // namespace

bool RefineAbsolutePoseArael(const AbsolutePoseRefinementOptions& options,
                             const std::vector<char>& inlier_mask,
                             const std::vector<Eigen::Vector2d>& points2D,
                             const std::vector<Eigen::Vector3d>& points3D,
                             Rigid3d* cam_from_world,
                             Camera* camera) {
  THROW_CHECK_EQ(inlier_mask.size(), points2D.size());
  THROW_CHECK_EQ(points2D.size(), points3D.size());
  THROW_CHECK(!options.use_position_prior);
  options.Check();

  std::vector<arael::vect3d> obs_points;
  std::vector<arael::vect2d> obs_pixels;
  obs_points.reserve(points3D.size());
  obs_pixels.reserve(points2D.size());
  for (size_t i = 0; i < points2D.size(); ++i) {
    if (inlier_mask[i]) {
      obs_points.push_back(arael::vect3d::from_eigen(points3D[i]));
      obs_pixels.push_back(arael::vect2d::from_eigen(points2D[i]));
    }
  }
  if (obs_points.empty() || options.max_num_iterations == 0) {
    return true;
  }

  pose_problem::PoseProblem problem;
  problem.set_k2(options.loss_function_scale * options.loss_function_scale);
  pose_problem::PoseView view = problem.views().push();
  internal::SetIntrinsics(view, *camera);
  internal::SetIntrinsicsOptimize(view,
                                  *camera,
                                  options.refine_focal_length,
                                  /*pp=*/false,
                                  options.refine_extra_params);
  view.set_rot(arael::quaternd::from_eigen(
      Eigen::Quaterniond(cam_from_world->rotation()).normalized()));
  view.set_tx(cam_from_world->translation().x());
  view.set_ty(cam_from_world->translation().y());
  view.set_tz(cam_from_world->translation().z());
  const uint32_t num_obs = static_cast<uint32_t>(obs_points.size());
  view.obs().push_many(num_obs);
  THROW_CHECK(view.obs().set_point(0, obs_points.data(), num_obs));
  THROW_CHECK(view.obs().set_px(0, obs_pixels.data(), num_obs));

  pose_problem::SolveResult result = pose_problem::SolveResult::err({});
  try {
    result = problem.solve_dense(CreateLmConfig(options));
  } catch (const arael::PanicError& error) {
    LOG(ERROR) << "arael pose refinement panicked: " << error.what();
    return false;
  }

  if (result.is_err()) {
    const pose_problem::SolveError& error = result.error();
    LOG(ERROR) << "arael pose refinement failed: "
               << arael::as_str(error.status)
               << (error.message == nullptr ? "" : ": ")
               << (error.message == nullptr ? "" : error.message);
    // After a cost jump the last accepted state is still a refined pose, as
    // in the bundle adjustment.
    if (!error.partial ||
        error.failure.kind != arael::SolveFailureKind::CostJump) {
      return false;
    }
  } else if (options.print_summary || VLOG_IS_ON(1)) {
    LOG(INFO) << "Pose refinement report\n" << result.value().report();
  }

  const pose_problem::PoseView refined = problem.views()[0];
  const Rigid3d refined_cam_from_world(
      refined.rot().to_eigen().normalized(),
      Eigen::Vector3d(refined.tx(), refined.ty(), refined.tz()));
  Camera refined_camera = *camera;
  internal::GetIntrinsics(refined, refined_camera);
  if (!AllFinite(refined_cam_from_world, refined_camera)) {
    LOG(ERROR) << "arael pose refinement gave a pose or camera that is not "
                  "finite";
    return false;
  }
  *cam_from_world = refined_cam_from_world;
  camera->params = refined_camera.params;
  return true;
}

}  // namespace colmap
