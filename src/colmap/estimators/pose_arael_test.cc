// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/pose_arael.h"

#include "colmap/geometry/rigid3_matchers.h"
#include "colmap/math/random.h"
#include "colmap/sensor/models.h"
#include "colmap/util/eigen_alignment.h"

#include <cmath>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace {

// Observations of random points in front of a camera, and a start near the
// camera's true pose.
struct PoseProblem {
  Rigid3d cam_from_world;
  Camera camera;
  std::vector<Eigen::Vector2d> points2D;
  std::vector<Eigen::Vector3d> points3D;
  std::vector<char> inlier_mask;
  Rigid3d init_cam_from_world;
  Camera init_camera;
};

// With noise, a twentieth of the inliers is off by 30 px, which the loss has
// to bear. A tenth of the observations is garbage outside the inlier mask.
PoseProblem CreatePoseProblem(const CameraModelId model_id,
                              const std::vector<double>& params,
                              const double noise,
                              const int num_points = 400) {
  SetPRNGSeed(1);
  PoseProblem problem;
  problem.camera.camera_id = 1;
  problem.camera.model_id = model_id;
  problem.camera.width = 1024;
  problem.camera.height = 768;
  problem.camera.params = params;
  problem.cam_from_world =
      Rigid3d(Eigen::Quaterniond(Eigen::AngleAxisd(
                  0.7, Eigen::Vector3d(1, 2, 3).normalized())),
              Eigen::Vector3d(0.3, -0.2, 0.5));
  const Rigid3d world_from_cam = Inverse(problem.cam_from_world);
  while (problem.points2D.size() < static_cast<size_t>(num_points)) {
    const double depth = RandomUniformReal(2.0, 10.0);
    const Eigen::Vector3d in_cam(depth * RandomUniformReal(-0.5, 0.5),
                                 depth * RandomUniformReal(-0.4, 0.4),
                                 depth);
    const std::optional<Eigen::Vector2d> pixel =
        problem.camera.ImgFromCam(in_cam);
    if (!pixel) {
      continue;
    }
    const size_t i = problem.points2D.size();
    const bool inlier = i % 10 != 3;
    problem.points3D.push_back(world_from_cam * in_cam);
    problem.points2D.push_back(*pixel);
    problem.inlier_mask.push_back(inlier);
    if (!inlier) {
      problem.points2D.back() = Eigen::Vector2d(-5000, 1e5);
    } else if (noise > 0) {
      problem.points2D.back() += Eigen::Vector2d(RandomGaussian(0.0, noise),
                                                 RandomGaussian(0.0, noise));
      if (i % 20 == 7) {
        problem.points2D.back().x() += 30;
      }
    }
  }
  problem.init_cam_from_world =
      Rigid3d(Eigen::Quaterniond(Eigen::AngleAxisd(
                  0.02, Eigen::Vector3d(-1, 1, 0.5).normalized())),
              Eigen::Vector3d(0.05, -0.04, 0.06)) *
      problem.cam_from_world;
  problem.init_camera = problem.camera;
  return problem;
}

PoseProblem CreateSimpleRadialProblem(const double noise) {
  return CreatePoseProblem(
      SimpleRadialCameraModel::model_id, {1000, 512, 384, -0.1}, noise);
}

double PoseCost(const PoseProblem& problem,
                const Rigid3d& cam_from_world,
                const Camera& camera) {
  double cost = 0;
  for (size_t i = 0; i < problem.points2D.size(); ++i) {
    if (!problem.inlier_mask[i]) {
      continue;
    }
    const std::optional<Eigen::Vector2d> pixel =
        camera.ImgFromCam(cam_from_world * problem.points3D[i]);
    if (pixel) {
      cost += 0.5 * std::log1p((*pixel - problem.points2D[i]).squaredNorm());
    }
  }
  return cost;
}

struct Refined {
  bool success = false;
  Rigid3d cam_from_world;
  Camera camera;
};

Refined Refine(const PoseProblem& problem,
               AbsolutePoseRefinementOptions options,
               const BundleAdjustmentBackend backend) {
  options.backend = backend;
  Refined refined;
  refined.cam_from_world = problem.init_cam_from_world;
  refined.camera = problem.init_camera;
  refined.success = RefineAbsolutePose(options,
                                       problem.inlier_mask,
                                       problem.points2D,
                                       problem.points3D,
                                       &refined.cam_from_world,
                                       &refined.camera);
  return refined;
}

AbsolutePoseRefinementOptions RefineIntrinsicsOptions() {
  AbsolutePoseRefinementOptions options;
  options.refine_focal_length = true;
  options.refine_extra_params = true;
  return options;
}

struct CameraCase {
  CameraModelId model_id;
  std::vector<double> params;
};

std::vector<CameraCase> EveryCameraModel() {
  return {
      {PinholeCameraModel::model_id, {1000, 1010, 512, 384}},
      {SimplePinholeCameraModel::model_id, {1000, 512, 384}},
      {SimpleRadialCameraModel::model_id, {1000, 512, 384, -0.1}},
      {RadialCameraModel::model_id, {1000, 512, 384, -0.1, 0.02}},
      {OpenCVCameraModel::model_id,
       {1000, 1010, 512, 384, -0.1, 0.02, 0.001, -0.002}},
      {FullOpenCVCameraModel::model_id,
       {1000,
        1010,
        512,
        384,
        -0.1,
        0.02,
        0.001,
        -0.002,
        0.005,
        -0.05,
        0.01,
        0.002}},
      {OpenCVFisheyeCameraModel::model_id,
       {600, 610, 512, 384, -0.02, 0.005, -0.001, 0.0005}},
      {ThinPrismFisheyeCameraModel::model_id,
       {600,
        610,
        512,
        384,
        -0.02,
        0.005,
        0.001,
        -0.001,
        -0.001,
        0.0005,
        0.0005,
        -0.0005}},
      {RadTanThinPrismFisheyeModel::model_id,
       {600,
        610,
        512,
        384,
        -0.02,
        0.005,
        -0.001,
        0.0005,
        0.0001,
        -0.0001,
        0.001,
        -0.001,
        0.0005,
        -0.0005,
        0.0003,
        -0.0003}},
      {SimpleRadialFisheyeCameraModel::model_id, {600, 512, 384, -0.02}},
      {RadialFisheyeCameraModel::model_id, {600, 512, 384, -0.02, 0.005}},
      {FOVCameraModel::model_id, {600, 610, 512, 384, 0.8}},
      {SimpleFisheyeCameraModel::model_id, {600, 512, 384}},
      {FisheyeCameraModel::model_id, {600, 610, 512, 384}},
      {SkewedPinholeCameraModel::model_id, {1000, 1010, 512, 384, 5}},
      {SimpleDivisionCameraModel::model_id, {1000, 512, 384, -0.1}},
      {DivisionCameraModel::model_id, {1000, 1010, 512, 384, -0.1}},
      {EUCMCameraModel::model_id, {600, 610, 512, 384, 0.6, 1.1}},
      {EquirectangularCameraModel::model_id, {1024, 512}},
  };
}

// The refinement reaches the cost of the Ceres solve on noisy observations
// with outliers, for every camera model, with the pose alone and with the
// intrinsics.
TEST(RefineAbsolutePoseArael, MatchesCeres) {
  std::set<CameraModelId> model_ids;
  for (const CameraCase& test_case : EveryCameraModel()) {
    model_ids.insert(test_case.model_id);
    for (const bool refine_intrinsics : {false, true}) {
      SCOPED_TRACE(CameraModelIdToName(test_case.model_id) +
                   (refine_intrinsics ? ", intrinsics" : ", pose"));
      PoseProblem problem =
          CreatePoseProblem(test_case.model_id, test_case.params, 0.5);
      if (refine_intrinsics) {
        for (const size_t idx : problem.init_camera.FocalLengthIdxs()) {
          problem.init_camera.params[idx] *= 1.03;
        }
      }
      const AbsolutePoseRefinementOptions options =
          refine_intrinsics ? RefineIntrinsicsOptions()
                            : AbsolutePoseRefinementOptions();
      const Refined ceres =
          Refine(problem, options, BundleAdjustmentBackend::CERES);
      const Refined arael =
          Refine(problem, options, BundleAdjustmentBackend::ARAEL);
      ASSERT_TRUE(ceres.success);
      ASSERT_TRUE(arael.success);

      const double init_cost =
          PoseCost(problem, problem.init_cam_from_world, problem.init_camera);
      const double ceres_cost =
          PoseCost(problem, ceres.cam_from_world, ceres.camera);
      const double arael_cost =
          PoseCost(problem, arael.cam_from_world, arael.camera);
      EXPECT_LT(ceres_cost, 0.5 * init_cost);
      EXPECT_NEAR(arael_cost, ceres_cost, 1e-3 * ceres_cost);
      EXPECT_THAT(arael.cam_from_world,
                  Rigid3dNear(ceres.cam_from_world,
                              /*rtol=*/2e-3,
                              /*ttol=*/2e-2));
      EXPECT_NEAR(arael.cam_from_world.rotation().norm(), 1.0, 1e-12);
    }
  }
  // A model added upstream later fails here until it has a case.
  size_t num_models = 0;
  while (ExistsCameraModelWithId(static_cast<CameraModelId>(num_models))) {
    ++num_models;
  }
  EXPECT_EQ(model_ids.size(), num_models);
}

// Exact observations give back the pose and the intrinsics.
TEST(RefineAbsolutePoseArael, RecoversExactPose) {
  PoseProblem problem = CreateSimpleRadialProblem(/*noise=*/0);
  problem.init_camera.params = {900, 512, 384, 0.0};
  const Refined refined = Refine(
      problem, RefineIntrinsicsOptions(), BundleAdjustmentBackend::ARAEL);
  ASSERT_TRUE(refined.success);
  EXPECT_THAT(
      refined.cam_from_world,
      Rigid3dNear(problem.cam_from_world, /*rtol=*/1e-6, /*ttol=*/1e-6));
  EXPECT_NEAR(refined.camera.params[0], 1000, 1e-3);
  EXPECT_NEAR(refined.camera.params[3], -0.1, 1e-6);

  // From the solution itself, where the cost is zero.
  problem.init_cam_from_world = problem.cam_from_world;
  problem.init_camera = problem.camera;
  const Refined unchanged = Refine(
      problem, RefineIntrinsicsOptions(), BundleAdjustmentBackend::ARAEL);
  ASSERT_TRUE(unchanged.success);
  EXPECT_THAT(
      unchanged.cam_from_world,
      Rigid3dNear(problem.cam_from_world, /*rtol=*/1e-9, /*ttol=*/1e-9));
}

// Only the parameters asked for move; the principal point never does.
TEST(RefineAbsolutePoseArael, ConstantIntrinsicsKeepTheirValues) {
  const PoseProblem problem = CreateSimpleRadialProblem(/*noise=*/0.5);
  const std::vector<double>& init = problem.init_camera.params;
  for (const bool focal : {false, true}) {
    for (const bool extra : {false, true}) {
      SCOPED_TRACE(std::to_string(focal) + std::to_string(extra));
      AbsolutePoseRefinementOptions options;
      options.refine_focal_length = focal;
      options.refine_extra_params = extra;
      const Refined refined =
          Refine(problem, options, BundleAdjustmentBackend::ARAEL);
      ASSERT_TRUE(refined.success);
      EXPECT_EQ(refined.camera.params[0] != init[0], focal);
      EXPECT_EQ(refined.camera.params[1], init[1]);
      EXPECT_EQ(refined.camera.params[2], init[2]);
      EXPECT_EQ(refined.camera.params[3] != init[3], extra);
    }
  }
}

// The loss scale is the one of the options.
TEST(RefineAbsolutePoseArael, LossScale) {
  const PoseProblem problem = CreateSimpleRadialProblem(/*noise=*/0.5);
  AbsolutePoseRefinementOptions options;
  options.loss_function_scale = 20;
  const Refined ceres =
      Refine(problem, options, BundleAdjustmentBackend::CERES);
  const Refined arael =
      Refine(problem, options, BundleAdjustmentBackend::ARAEL);
  const Refined unit = Refine(
      problem, AbsolutePoseRefinementOptions(), BundleAdjustmentBackend::ARAEL);
  ASSERT_TRUE(ceres.success && arael.success && unit.success);
  const auto distance = [](const Refined& a, const Refined& b) {
    return (a.cam_from_world.TgtOriginInSrc() -
            b.cam_from_world.TgtOriginInSrc())
        .norm();
  };
  // Ceres stops about 1.5% of the distance between the two optima away from
  // its own, arael nearer.
  EXPECT_LT(distance(arael, ceres), 0.05 * distance(unit, ceres));
}

// RefineAbsolutePose() takes the arael solver for ARAEL alone, and Ceres for
// what the arael solver does not do.
TEST(RefineAbsolutePoseArael, BackendOfRefineAbsolutePose) {
  const PoseProblem problem = CreateSimpleRadialProblem(/*noise=*/0.5);
  const AbsolutePoseRefinementOptions options = RefineIntrinsicsOptions();
  EXPECT_EQ(options.backend, BundleAdjustmentBackend::ARAEL);
  const Refined arael =
      Refine(problem, options, BundleAdjustmentBackend::ARAEL);
  const Refined ceres =
      Refine(problem, options, BundleAdjustmentBackend::CERES);

  Refined direct;
  direct.cam_from_world = problem.init_cam_from_world;
  direct.camera = problem.init_camera;
  ASSERT_TRUE(RefineAbsolutePoseArael(options,
                                      problem.inlier_mask,
                                      problem.points2D,
                                      problem.points3D,
                                      &direct.cam_from_world,
                                      &direct.camera));
  EXPECT_EQ(arael.cam_from_world.params, direct.cam_from_world.params);
  EXPECT_EQ(arael.camera.params, direct.camera.params);
  EXPECT_NE(arael.cam_from_world.params, ceres.cam_from_world.params);

  // With a covariance.
  Refined with_cov;
  with_cov.cam_from_world = problem.init_cam_from_world;
  with_cov.camera = problem.init_camera;
  Eigen::Matrix6d cov = Eigen::Matrix6d::Zero();
  ASSERT_TRUE(RefineAbsolutePose(options,
                                 problem.inlier_mask,
                                 problem.points2D,
                                 problem.points3D,
                                 &with_cov.cam_from_world,
                                 &with_cov.camera,
                                 &cov));
  EXPECT_EQ(with_cov.cam_from_world.params, ceres.cam_from_world.params);
  EXPECT_NE(cov, Eigen::Matrix6d::Zero());

  // With a position prior.
  AbsolutePoseRefinementOptions prior_options = options;
  prior_options.use_position_prior = true;
  prior_options.position_prior_in_world =
      problem.cam_from_world.TgtOriginInSrc();
  EXPECT_EQ(Refine(problem, prior_options, BundleAdjustmentBackend::ARAEL)
                .cam_from_world.params,
            Refine(problem, prior_options, BundleAdjustmentBackend::CERES)
                .cam_from_world.params);
}

// Without observations or iterations there is nothing to refine.
TEST(RefineAbsolutePoseArael, NothingToRefine) {
  PoseProblem problem = CreateSimpleRadialProblem(/*noise=*/0.5);
  AbsolutePoseRefinementOptions options = RefineIntrinsicsOptions();
  options.max_num_iterations = 0;
  const Refined no_iterations =
      Refine(problem, options, BundleAdjustmentBackend::ARAEL);
  EXPECT_TRUE(no_iterations.success);
  EXPECT_EQ(no_iterations.cam_from_world.params,
            problem.init_cam_from_world.params);

  problem.inlier_mask.assign(problem.inlier_mask.size(), false);
  const Refined no_inliers = Refine(
      problem, RefineIntrinsicsOptions(), BundleAdjustmentBackend::ARAEL);
  EXPECT_TRUE(no_inliers.success);
  EXPECT_EQ(no_inliers.cam_from_world.params,
            problem.init_cam_from_world.params);
  EXPECT_EQ(no_inliers.camera.params, problem.init_camera.params);
}

// A point on the optical axis says nothing about the focal length and the
// distortion: they stay, and the solve succeeds as it does in Ceres.
TEST(RefineAbsolutePoseArael, ParametersWithoutObservations) {
  PoseProblem problem = CreateSimpleRadialProblem(/*noise=*/0);
  problem.init_cam_from_world = problem.cam_from_world;
  problem.points3D = {Inverse(problem.cam_from_world) *
                      Eigen::Vector3d(0, 0, 4)};
  problem.points2D = {Eigen::Vector2d(512, 384)};
  problem.inlier_mask = {true};
  for (const auto backend :
       {BundleAdjustmentBackend::CERES, BundleAdjustmentBackend::ARAEL}) {
    SCOPED_TRACE(backend);
    const Refined refined = Refine(problem, RefineIntrinsicsOptions(), backend);
    EXPECT_TRUE(refined.success);
    EXPECT_NEAR(refined.camera.params[0], 1000, 1e-6);
    EXPECT_NEAR(refined.camera.params[3], -0.1, 1e-9);
  }
}

// A failed solve leaves the pose and the camera as they were.
TEST(RefineAbsolutePoseArael, FailureLeavesTheInputs) {
  PoseProblem problem = CreateSimpleRadialProblem(/*noise=*/0.5);
  problem.points2D[0].x() = std::numeric_limits<double>::quiet_NaN();
  const Refined refined = Refine(
      problem, RefineIntrinsicsOptions(), BundleAdjustmentBackend::ARAEL);
  EXPECT_FALSE(refined.success);
  EXPECT_EQ(refined.cam_from_world.params, problem.init_cam_from_world.params);
  EXPECT_EQ(refined.camera.params, problem.init_camera.params);
}

}  // namespace
}  // namespace colmap
