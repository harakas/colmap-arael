// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment_arael.h"

#include "colmap/estimators/bundle_adjustment_arael_internal.h"
#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/estimators/solvers/similarity_transform.h"
#include "colmap/geometry/rigid3_matchers.h"
#include "colmap/math/math.h"
#include "colmap/math/random.h"
#include "colmap/scene/database.h"
#include "colmap/scene/reconstruction_matchers.h"
#include "colmap/scene/synthetic.h"
#include "colmap/sensor/models.h"
#include "colmap/util/string.h"
#include "colmap/util/testing.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <ba_problem.hpp>
#include <gtest/gtest.h>

namespace colmap {
namespace {

// Due to pose normalization operations, constant variables may not be perfectly
// fixed during bundle adjustment.
constexpr double kConstantPoseVarEps = 1e-9;

const AraelBundleAdjustmentSummary& GetAraelSummary(
    const BundleAdjustmentSummary* summary) {
  auto* arael_summary =
      dynamic_cast<const AraelBundleAdjustmentSummary*>(summary);
  CHECK_NOTNULL(arael_summary);
  return *arael_summary;
}

std::shared_ptr<BundleAdjustmentSummary> SolveArael(
    BundleAdjustmentOptions options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction) {
  options.backend = BundleAdjustmentBackend::ARAEL;
  options.print_summary = false;
  return CreateDefaultAraelBundleAdjuster(options, config, reconstruction)
      ->Solve();
}

// Options that leave the gauge free, as the Ceres backend has it, on that
// backend's damping floor. The tests that follow the Ceres backend's own
// count the parameters of that problem.
BundleAdjustmentOptions FreeGaugeOptions() {
  BundleAdjustmentOptions options;
  options.arael->gauge = AraelGauge::FREE;
  options.arael->lambda_floor = 1e-8;
  return options;
}

// Options that hold the gauge with three points.
BundleAdjustmentOptions HeldGaugeOptions() {
  BundleAdjustmentOptions options;
  options.arael->gauge = AraelGauge::THREE_POINTS;
  return options;
}

// The gauge is free by default, as in the Ceres backend, with that
// backend's damping floor.
TEST(AraelBundleAdjuster, FreeGaugeByDefault) {
  const BundleAdjustmentOptions options;
  EXPECT_EQ(options.arael->gauge, AraelGauge::FREE);
  EXPECT_LE(options.arael->lambda_floor, 0);  // the free gauge's 1e-8 then
}

TEST(AraelBundleAdjuster, OnlyCostJumpCanKeepAPartial) {
  namespace ba = colmap_arael::ba_problem;
  ba::BaProblem problem;
  problem.poses().push();
  problem.points().push().set_pos({1, 2, 3});
  ba::SolveError error{};
  error.status = arael::LmStatus::SolverFailed;
  error.failure.kind = arael::SolveFailureKind::CostJump;
  error.message = "jumped cost";
  AraelBundleAdjustmentSummary summary;
  int writes = 0;
  auto finish = [&]() {
    internal::HandleAraelSolveFailure(
        problem, error, summary, [&]() { ++writes; });
  };
  finish();
  EXPECT_FALSE(summary.IsSolutionUsable());
  EXPECT_EQ(writes, 0);

  ba::LmResult partial;
  partial.accepted_iterations = 1;
  partial.end_cost = std::numeric_limits<double>::infinity();
  error.partial = partial;
  finish();
  EXPECT_EQ(writes, 1);
  EXPECT_EQ(summary.termination_type,
            BundleAdjustmentTerminationType::NO_CONVERGENCE);
  EXPECT_TRUE(summary.IsSolutionUsable());
  EXPECT_NE(summary.JsonRecord().find("CostJump"), std::string::npos);
  EXPECT_NE(summary.termination_reason.find("jumped cost"), std::string::npos);

  for (const auto kind : {arael::SolveFailureKind::NanCost,
                          arael::SolveFailureKind::NonFiniteLambda,
                          arael::SolveFailureKind::Device,
                          arael::SolveFailureKind::DegenerateDiagonal,
                          arael::SolveFailureKind::Other}) {
    error.failure.kind = kind;
    finish();
    EXPECT_FALSE(summary.IsSolutionUsable());
    EXPECT_EQ(writes, 1);
  }
  error.failure.kind = arael::SolveFailureKind::CostJump;
  problem.points()[0].set_pos({1, 2, std::numeric_limits<double>::infinity()});
  finish();
  EXPECT_FALSE(summary.IsSolutionUsable());
  EXPECT_EQ(writes, 1);
}

TEST(AraelBundleAdjuster, CostJumpRequiresFiniteParameters) {
  namespace ba = colmap_arael::ba_problem;
  ba::BaProblem problem;
  auto pose = problem.poses().push();
  auto cam = problem.cams().push();
  auto rig = problem.rig_cams().push();
  problem.points().push().set_pos({1, 2, 3});
  auto point = problem.points().push();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  ASSERT_TRUE(internal::HasFiniteAraelParameters(problem));
  pose.world_from_rig().set_translation({nan, 0, 0});
  EXPECT_FALSE(internal::HasFiniteAraelParameters(problem));
  pose.world_from_rig().set_translation({1, 0, 0});
  cam.set_fx(inf);
  EXPECT_FALSE(internal::HasFiniteAraelParameters(problem));
  cam.set_fx(1);
  rig.set_e11(nan);
  EXPECT_FALSE(internal::HasFiniteAraelParameters(problem));
  rig.set_e11(0);
  rig.rig_from_cam().set_translation({0, inf, 0});
  EXPECT_FALSE(internal::HasFiniteAraelParameters(problem));
  rig.rig_from_cam().set_translation({1, 0, 0});
  pose.world_from_rig().set_rotation({0, {0, 0, 0}});
  EXPECT_FALSE(internal::HasFiniteAraelParameters(problem));
  pose.world_from_rig().set_rotation(arael::quaternd::identity());
  point.set_pos({0, 0, nan});
  EXPECT_FALSE(internal::HasFiniteAraelParameters(problem));
  point.set_pos({0, 0, 1});
  EXPECT_TRUE(internal::HasFiniteAraelParameters(problem));
}

void ExpectVariableCamera(const Camera& camera, const Camera& orig_camera) {
  const size_t focal_length_idx = SimpleRadialCameraModel::focal_length_idxs[0];
  const size_t extra_param_idx = SimpleRadialCameraModel::extra_params_idxs[0];
  EXPECT_NE(camera.params[focal_length_idx],
            orig_camera.params[focal_length_idx]);
  EXPECT_NE(camera.params[extra_param_idx],
            orig_camera.params[extra_param_idx]);
}

void ExpectConstantCamera(const Camera& camera, const Camera& orig_camera) {
  const size_t focal_length_idx = SimpleRadialCameraModel::focal_length_idxs[0];
  const size_t extra_param_idx = SimpleRadialCameraModel::extra_params_idxs[0];
  EXPECT_EQ(camera.params[focal_length_idx],
            orig_camera.params[focal_length_idx]);
  EXPECT_EQ(camera.params[extra_param_idx],
            orig_camera.params[extra_param_idx]);
}

void ExpectVariableCamFromWorld(const Image& image, const Image& orig_image) {
  EXPECT_THAT(image.CamFromWorld(),
              testing::Not(Rigid3dEq(orig_image.CamFromWorld())));
}

void ExpectConstantCamFromWorld(const Image& image, const Image& orig_image) {
  EXPECT_THAT(
      image.CamFromWorld(),
      Rigid3dNear(
          orig_image.CamFromWorld(), kConstantPoseVarEps, kConstantPoseVarEps));
}

void ExpectVariablePoint(const Point3D& point, const Point3D& orig_point) {
  EXPECT_NE(point.xyz, orig_point.xyz);
}

void ExpectConstantPoint(const Point3D& point, const Point3D& orig_point) {
  EXPECT_EQ(point.xyz, orig_point.xyz);
}

TEST(AraelBundleAdjuster, NominalMultiCameraRig) {
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 3;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 200;
  SynthesizeDataset(synthetic_dataset_options, &gt_reconstruction);

  Reconstruction reconstruction = gt_reconstruction;

  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.point3D_stddev = 0.1;
  synthetic_noise_options.rig_from_world_rotation_stddev = 0.5;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  const auto summary =
      SolveArael(BundleAdjustmentOptions(), config, reconstruction);
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.1,
                                 /*max_proj_center_error=*/0.1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0));
}

TEST(AraelBundleAdjuster, TwoViewRig) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 2;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  const auto summary = SolveArael(FreeGaugeOptions(), config, reconstruction);
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  // 100 points, 4 images, 2 residuals per point per image
  EXPECT_EQ(config.NumResiduals(reconstruction), 800);
  EXPECT_EQ(summary->num_residuals, 800);
  // 100 x 3 point parameters
  // + 2 x 6 rig_from_world parameters
  // + 1 x 6 sensor_from_rig parameters
  // + 2 x 2 camera parameters
  EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters, 322);

  ExpectVariableCamera(reconstruction.Camera(1), orig_reconstruction.Camera(1));
  ExpectVariableCamFromWorld(reconstruction.Image(1),
                             orig_reconstruction.Image(1));

  ExpectVariableCamera(reconstruction.Camera(2), orig_reconstruction.Camera(2));
  ExpectVariableCamFromWorld(reconstruction.Image(2),
                             orig_reconstruction.Image(2));

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(AraelBundleAdjuster, ManyViewRig) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 3;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  const auto summary = SolveArael(FreeGaugeOptions(), config, reconstruction);
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  // 100 points, 30 images, 2 residuals per point per image
  EXPECT_EQ(config.NumResiduals(reconstruction), 6000);
  EXPECT_EQ(summary->num_residuals, 6000);
  // 100 x 3 point parameters
  // + 10 x 6 rig_from_world parameters
  // + 4 x 6 sensor_from_rig parameters
  // + 6 x 2 camera parameters
  EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters, 396);

  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    ExpectVariableCamera(camera, orig_reconstruction.Camera(camera_id));
  }

  for (const image_t image_id : reconstruction.RegImageIds()) {
    ExpectVariableCamFromWorld(reconstruction.Image(image_id),
                               orig_reconstruction.Image(image_id));
  }

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(AraelBundleAdjuster, ManyViewRigConstantSensorFromRig) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 3;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }
  config.SetConstantSensorFromRigPose(reconstruction.Camera(2).SensorId());

  const auto summary = SolveArael(FreeGaugeOptions(), config, reconstruction);
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_EQ(summary->num_residuals, 6000);
  // 100 x 3 point parameters
  // + 10 x 6 rig_from_world parameters
  // + 3 x 6 sensor_from_rig parameters
  // + 6 x 2 camera parameters
  EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters, 390);

  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    ExpectVariableCamera(camera, orig_reconstruction.Camera(camera_id));
  }

  for (const image_t image_id : reconstruction.RegImageIds()) {
    ExpectVariableCamFromWorld(reconstruction.Image(image_id),
                               orig_reconstruction.Image(image_id));
  }

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(AraelBundleAdjuster, ManyViewRigConstantRigFromWorld) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 3;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }
  const frame_t constant_frame_id = 1;
  config.SetConstantRigFromWorldPose(constant_frame_id);

  const auto summary = SolveArael(FreeGaugeOptions(), config, reconstruction);
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_EQ(summary->num_residuals, 6000);
  // 100 x 3 point parameters
  // + 9 x 6 rig_from_world parameters
  // + 4 x 6 sensor_from_rig parameters
  // + 6 x 2 camera parameters
  EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters, 390);

  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    ExpectVariableCamera(camera, orig_reconstruction.Camera(camera_id));
  }

  for (const image_t image_id : reconstruction.RegImageIds()) {
    const auto& image = reconstruction.Image(image_id);
    if (image.FrameId() == constant_frame_id &&
        image.FramePtr()->RigPtr()->IsRefSensor(
            image.CameraPtr()->SensorId())) {
      ExpectConstantCamFromWorld(image, orig_reconstruction.Image(image_id));
    } else {
      ExpectVariableCamFromWorld(image, orig_reconstruction.Image(image_id));
    }
  }

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(AraelBundleAdjuster, ConstantRigFromWorldRotation) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.AddImage(3);

  BundleAdjustmentOptions options = FreeGaugeOptions();
  options.constant_rig_from_world_rotation = true;
  const auto summary = SolveArael(options, config, reconstruction);
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  // 100 points, 3 images, 2 residuals per point per image
  EXPECT_EQ(summary->num_residuals, 600);
  // 100 x 3 point parameters
  // + 3 x 3 translation parameters
  // + 3 x 2 camera parameters
  EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters, 315);

  // The rotations are constant and the translations variable in every image.
  for (const image_t image_id : reconstruction.RegImageIds()) {
    const auto& image = reconstruction.Image(image_id);
    const auto& orig_image = orig_reconstruction.Image(image_id);
    EXPECT_LE(image.CamFromWorld().rotation().angularDistance(
                  orig_image.CamFromWorld().rotation()),
              kConstantPoseVarEps);
    EXPECT_GT((image.CamFromWorld().translation() -
               orig_image.CamFromWorld().translation())
                  .norm(),
              kConstantPoseVarEps);
  }

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(AraelBundleAdjuster, PartiallyContainedTracksForceToOptimizePoint) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.num_points2D_without_point3D = 0;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);

  const point3D_t variable_point3D_id =
      reconstruction.Image(3).Point2D(0).point3D_id;
  const point3D_t add_variable_point3D_id =
      reconstruction.Image(3).Point2D(1).point3D_id;
  const point3D_t add_constant_point3D_id =
      reconstruction.Image(3).Point2D(2).point3D_id;
  reconstruction.DeleteObservation(3, 0);

  const auto orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.SetConstantRigFromWorldPose(1);
  config.SetConstantRigFromWorldPose(2);
  config.AddVariablePoint(add_variable_point3D_id);
  config.AddConstantPoint(add_constant_point3D_id);

  const auto summary =
      SolveArael(BundleAdjustmentOptions(), config, reconstruction);
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  // 100 points, 2 images, 2 residuals per point per image
  // + 2 residuals in 3rd image for added variable 3D point
  // (added constant point does not add residuals since the image/camera
  // is also constant).
  EXPECT_EQ(summary->num_residuals, 402);
  // 2 x 3 point parameters
  // 2 x 2 camera parameters
  EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters, 10);

  ExpectVariableCamera(reconstruction.Camera(1), orig_reconstruction.Camera(1));
  ExpectConstantCamFromWorld(reconstruction.Image(1),
                             orig_reconstruction.Image(1));

  ExpectVariableCamera(reconstruction.Camera(2), orig_reconstruction.Camera(2));
  ExpectConstantCamFromWorld(reconstruction.Image(2),
                             orig_reconstruction.Image(2));

  ExpectConstantCamera(reconstruction.Camera(3), orig_reconstruction.Camera(3));
  ExpectConstantCamFromWorld(reconstruction.Image(3),
                             orig_reconstruction.Image(3));

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    if (point3D_id == variable_point3D_id ||
        point3D_id == add_variable_point3D_id) {
      ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
    } else {
      ExpectConstantPoint(point3D, orig_reconstruction.Point3D(point3D_id));
    }
  }
}

TEST(AraelBundleAdjuster, ConstantFocalLength) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const auto orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  BundleAdjustmentOptions options = FreeGaugeOptions();
  options.refine_focal_length = false;
  const auto summary = SolveArael(options, config, reconstruction);
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  // 100 points, 2 images, 2 residuals per point per image
  EXPECT_EQ(summary->num_residuals, 400);
  // 100 x 3 point parameters
  // + 2 x 6 rig_from_world parameters
  // + 2 camera parameters
  EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters, 314);

  ExpectVariableCamFromWorld(reconstruction.Image(1),
                             orig_reconstruction.Image(1));
  ExpectVariableCamFromWorld(reconstruction.Image(2),
                             orig_reconstruction.Image(2));

  const size_t focal_length_idx = SimpleRadialCameraModel::focal_length_idxs[0];
  const size_t extra_param_idx = SimpleRadialCameraModel::extra_params_idxs[0];
  for (const camera_t camera_id : {1, 2}) {
    const auto& camera = reconstruction.Camera(camera_id);
    const auto& orig_camera = orig_reconstruction.Camera(camera_id);
    EXPECT_EQ(camera.params[focal_length_idx],
              orig_camera.params[focal_length_idx]);
    EXPECT_NE(camera.params[extra_param_idx],
              orig_camera.params[extra_param_idx]);
  }

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(AraelBundleAdjuster, ConstantExtraParam) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const auto orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  BundleAdjustmentOptions options = FreeGaugeOptions();
  options.refine_extra_params = false;
  const auto summary = SolveArael(options, config, reconstruction);
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_EQ(summary->num_residuals, 400);
  // 100 x 3 point parameters
  // + 2 x 6 rig_from_world parameters
  // + 2 camera parameters
  EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters, 314);

  ExpectVariableCamFromWorld(reconstruction.Image(1),
                             orig_reconstruction.Image(1));
  ExpectVariableCamFromWorld(reconstruction.Image(2),
                             orig_reconstruction.Image(2));

  const size_t focal_length_idx = SimpleRadialCameraModel::focal_length_idxs[0];
  const size_t extra_param_idx = SimpleRadialCameraModel::extra_params_idxs[0];
  for (const camera_t camera_id : {1, 2}) {
    const auto& camera = reconstruction.Camera(camera_id);
    const auto& orig_camera = orig_reconstruction.Camera(camera_id);
    EXPECT_NE(camera.params[focal_length_idx],
              orig_camera.params[focal_length_idx]);
    EXPECT_EQ(camera.params[extra_param_idx],
              orig_camera.params[extra_param_idx]);
  }

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(AraelBundleAdjuster, NoReferenceSensorConstantSensorFromRig) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  // Delete observations from the two reference images.
  THROW_CHECK(reconstruction.Image(1).IsRefInFrame());
  THROW_CHECK(reconstruction.Image(3).IsRefInFrame());
  for (const image_t ref_image_id : {1, 3}) {
    for (point2D_t i = 0; i < reconstruction.Image(ref_image_id).NumPoints2D();
         ++i) {
      if (reconstruction.Image(ref_image_id).Point2D(i).HasPoint3D()) {
        reconstruction.DeleteObservation(ref_image_id, i);
      }
    }
  }

  // Only add two non-reference images.
  BundleAdjustmentOptions options = FreeGaugeOptions();
  BundleAdjustmentConfig config;
  config.AddImage(2);
  config.AddImage(4);

  auto ExpectValidSolve =
      [&options, &config, &reconstruction](const int num_effective_parameters) {
        const auto summary = SolveArael(options, config, reconstruction);
        ASSERT_NE(summary->termination_type,
                  BundleAdjustmentTerminationType::FAILURE);
        EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters,
                  num_effective_parameters);
      };

  // Without reference sensors, sensor_from_rig is held constant even when
  // refine_sensor_from_rig is true: 100 x 3 points + 2 x 6 rig_from_world +
  // 2 x 2 camera params = 316.
  options.refine_rig_from_world = true;
  options.refine_sensor_from_rig = true;
  ExpectValidSolve(316);

  options.refine_rig_from_world = false;
  ExpectValidSolve(304);

  options.refine_rig_from_world = true;
  options.refine_sensor_from_rig = false;
  ExpectValidSolve(316);

  config.SetConstantRigFromWorldPose(1);
  ExpectValidSolve(310);

  config.SetConstantRigFromWorldPose(2);
  ExpectValidSolve(304);
}

TEST(AraelBundleAdjuster, GaugeThreePoints) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  BundleAdjustmentOptions options;
  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  auto ExpectValidSolve =
      [&options, &config, &reconstruction](const int num_effective_parameters) {
        const auto summary = SolveArael(options, config, reconstruction);
        ASSERT_NE(summary->termination_type,
                  BundleAdjustmentTerminationType::FAILURE);
        EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters,
                  num_effective_parameters);
      };

  options.arael->gauge = AraelGauge::FREE;
  ExpectValidSolve(316);

  options.arael->gauge = AraelGauge::THREE_POINTS;
  ExpectValidSolve(307);

  // Constant points count towards the three.
  config.AddConstantPoint(1);
  ExpectValidSolve(307);

  config.AddConstantPoint(2);
  config.AddConstantPoint(3);
  ExpectValidSolve(307);

  config.AddConstantPoint(4);
  ExpectValidSolve(304);
}

TEST(AraelBundleAdjuster, ConstantPosesParameterCount) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  BundleAdjustmentOptions options;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.AddImage(3);
  config.AddImage(4);

  auto ExpectValidSolve =
      [&options, &config, &reconstruction](const int num_effective_parameters) {
        const auto summary = SolveArael(options, config, reconstruction);
        ASSERT_NE(summary->termination_type,
                  BundleAdjustmentTerminationType::FAILURE);
        EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters,
                  num_effective_parameters);
      };

  options.arael->gauge = AraelGauge::FREE;
  options.refine_rig_from_world = false;
  ExpectValidSolve(320);

  options.refine_rig_from_world = true;
  ExpectValidSolve(332);

  config.SetConstantRigFromWorldPose(1);
  ExpectValidSolve(326);

  config.SetConstantRigFromWorldPose(2);
  ExpectValidSolve(320);
}

TEST(AraelBundleAdjuster, ConstantPosesParameterCountFixSensorFromRig) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  BundleAdjustmentOptions options;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.AddImage(3);
  config.AddImage(4);

  auto ExpectValidSolve =
      [&options, &config, &reconstruction](const int num_effective_parameters) {
        const auto summary = SolveArael(options, config, reconstruction);
        ASSERT_NE(summary->termination_type,
                  BundleAdjustmentTerminationType::FAILURE);
        EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters,
                  num_effective_parameters);
      };

  options.arael->gauge = AraelGauge::FREE;
  options.refine_rig_from_world = false;
  options.refine_sensor_from_rig = false;
  ExpectValidSolve(308);

  options.refine_rig_from_world = true;
  ExpectValidSolve(320);

  config.SetConstantRigFromWorldPose(1);
  ExpectValidSolve(314);

  config.SetConstantRigFromWorldPose(2);
  ExpectValidSolve(308);
}

TEST(AraelBundleAdjuster, ConstantPosesParameterCountNoReferenceSensor) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  // Delete observations from the two reference images.
  THROW_CHECK(reconstruction.Image(1).IsRefInFrame());
  THROW_CHECK(reconstruction.Image(3).IsRefInFrame());
  for (point2D_t i = 0; i < reconstruction.Image(1).NumPoints2D(); ++i) {
    if (reconstruction.Image(1).Point2D(i).HasPoint3D()) {
      reconstruction.DeleteObservation(1, i);
    }
  }
  for (point2D_t i = 0; i < reconstruction.Image(3).NumPoints2D(); ++i) {
    if (reconstruction.Image(3).Point2D(i).HasPoint3D()) {
      reconstruction.DeleteObservation(3, i);
    }
  }

  // Only add two non-reference images.
  BundleAdjustmentOptions options;
  BundleAdjustmentConfig config;
  config.AddImage(2);
  config.AddImage(4);

  auto ExpectValidSolve =
      [&options, &config, &reconstruction](const int num_effective_parameters) {
        const auto summary = SolveArael(options, config, reconstruction);
        THROW_CHECK_NE(summary->termination_type,
                       BundleAdjustmentTerminationType::FAILURE);
        THROW_CHECK_EQ(GetAraelSummary(summary.get()).num_effective_parameters,
                       num_effective_parameters);
      };

  // refine_sensor_from_rig has no effect without reference sensors.
  options.arael->gauge = AraelGauge::FREE;
  options.refine_rig_from_world = true;
  options.refine_sensor_from_rig = true;
  ExpectValidSolve(316);

  options.refine_rig_from_world = false;
  ExpectValidSolve(304);

  options.refine_sensor_from_rig = false;
  ExpectValidSolve(304);

  options.refine_rig_from_world = true;
  ExpectValidSolve(316);

  config.SetConstantRigFromWorldPose(1);
  ExpectValidSolve(310);
  options.refine_rig_from_world = false;
  ExpectValidSolve(304);

  config.SetConstantRigFromWorldPose(2);
  options.refine_rig_from_world = true;
  ExpectValidSolve(304);
  options.refine_rig_from_world = false;
  ExpectValidSolve(304);
}

// THREE_POINTS holds the gauge with three points that span three
// dimensions, constant ones first, and leaves the poses variable.
TEST(AraelBundleAdjuster, ConstantPointsHoldTheGauge) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  // Free: 316 parameters. Three points take out 9.
  {
    Reconstruction solved = orig_reconstruction;
    const auto summary = SolveArael(HeldGaugeOptions(), config, solved);
    ASSERT_TRUE(summary->IsSolutionUsable());
    EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters, 307);
    ExpectVariableCamFromWorld(solved.Image(1), orig_reconstruction.Image(1));
  }

  // One constant point counts towards the three.
  config.AddConstantPoint(1);
  {
    Reconstruction solved = orig_reconstruction;
    const auto summary = SolveArael(HeldGaugeOptions(), config, solved);
    ASSERT_TRUE(summary->IsSolutionUsable());
    EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters, 307);
  }

  // Three constant points are the three.
  config.AddConstantPoint(2);
  config.AddConstantPoint(3);
  {
    Reconstruction solved = orig_reconstruction;
    const auto summary = SolveArael(HeldGaugeOptions(), config, solved);
    ASSERT_TRUE(summary->IsSolutionUsable());
    EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters, 307);
    ExpectVariableCamFromWorld(solved.Image(1), orig_reconstruction.Image(1));
    ExpectVariableCamFromWorld(solved.Image(2), orig_reconstruction.Image(2));
    for (const point3D_t point3D_id : {1, 2, 3}) {
      ExpectConstantPoint(solved.Point3D(point3D_id),
                          orig_reconstruction.Point3D(point3D_id));
    }
  }
}

// The gauge does not change the optimum: a solve with the gauge free
// reaches the cost of one that holds a frame's pose, at another
// representative.
TEST(AraelBundleAdjuster, FreeGaugeMatchesHeldPose) {
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 10;
  synthetic_dataset_options.num_points3D = 200;
  SynthesizeDataset(synthetic_dataset_options, &gt_reconstruction);

  Reconstruction noisy_reconstruction = gt_reconstruction;
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.point3D_stddev = 0.1;
  synthetic_noise_options.rig_from_world_rotation_stddev = 0.5;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.1;
  SynthesizeNoise(synthetic_noise_options, &noisy_reconstruction);

  const auto solve = [](const bool hold_pose, Reconstruction& reconstruction) {
    BundleAdjustmentConfig config;
    if (hold_pose) {
      config.SetConstantRigFromWorldPose(1);
    }
    for (const image_t image_id : reconstruction.RegImageIds()) {
      config.AddImage(image_id);
    }
    const auto summary = SolveArael(FreeGaugeOptions(), config, reconstruction);
    EXPECT_EQ(summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);
    const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
    EXPECT_EQ(s.num_factorization_failures, 0);
    return s;
  };

  Reconstruction fixed_reconstruction = noisy_reconstruction;
  const AraelBundleAdjustmentSummary fixed =
      solve(/*hold_pose=*/true, fixed_reconstruction);
  Reconstruction free_reconstruction = noisy_reconstruction;
  const AraelBundleAdjustmentSummary free =
      solve(/*hold_pose=*/false, free_reconstruction);

  // The pose takes 6 of the similarity's 7 freedoms out, all but the scale.
  EXPECT_EQ(fixed.num_effective_parameters + 6, free.num_effective_parameters);
  EXPECT_NEAR(free.final_cost, fixed.final_cost, 1e-6 * fixed.final_cost);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(fixed_reconstruction,
                                 /*max_rotation_error_deg=*/0.1,
                                 /*max_proj_center_error=*/0.1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0));
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(free_reconstruction,
                                 /*max_rotation_error_deg=*/0.1,
                                 /*max_proj_center_error=*/0.1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0));
}

// A free gauge lets a solve move along the similarity freedom, and the
// smaller the damping the further rounding carries it: two solves whose
// starts differ by one rounding step end apart by about that step over
// the damping. With the gauge held they stay within the tolerance of
// COLMAP's reproducibility tests (1e-9, global_pipeline_test); with the
// gauge free on the Ceres backend's floor they do not.
TEST(AraelBundleAdjuster, HeldGaugeResultIsStableUnderRounding) {
  SetPRNGSeed(42);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &gt_reconstruction);
  Reconstruction noisy_reconstruction = gt_reconstruction;
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.point3D_stddev = 0.05;
  synthetic_noise_options.rig_from_world_rotation_stddev = 0.2;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.02;
  SynthesizeNoise(synthetic_noise_options, &noisy_reconstruction);

  // The largest pose difference, in degrees and in projection centers,
  // between solves from the start and from the start one rounding step
  // away in one point coordinate.
  struct PoseDifference {
    double rotation_deg = 0;
    double proj_center = 0;
  };
  const auto solve_twice = [&](const AraelGauge gauge,
                               const double lambda_floor) {
    PoseDifference difference;
    for (int trial = 0; trial < 5; ++trial) {
      Reconstruction results[2] = {noisy_reconstruction, noisy_reconstruction};
      Point3D& point3D = results[1].Point3D(1 + trial);
      point3D.xyz(trial % 3) = std::nextafter(
          point3D.xyz(trial % 3), std::numeric_limits<double>::max());
      for (Reconstruction& reconstruction : results) {
        BundleAdjustmentConfig config;
        for (const image_t image_id : reconstruction.RegImageIds()) {
          config.AddImage(image_id);
        }
        BundleAdjustmentOptions options;
        options.print_summary = false;
        options.ceres->loss_function_type = CeresLossFunctionType::HUBER;
        // One thread: the two solves round the same way.
        options.arael->num_threads = 1;
        options.arael->gauge = gauge;
        options.arael->lambda_floor = lambda_floor;
        const auto summary = SolveArael(options, config, reconstruction);
        EXPECT_TRUE(summary->IsSolutionUsable());
      }
      for (const frame_t frame_id : results[0].RegFrameIds()) {
        const Rigid3d& a = results[0].Frame(frame_id).RigFromWorld();
        const Rigid3d& b = results[1].Frame(frame_id).RigFromWorld();
        difference.rotation_deg =
            std::max(difference.rotation_deg,
                     RadToDeg(a.rotation().angularDistance(b.rotation())));
        difference.proj_center =
            std::max(difference.proj_center,
                     (a.TgtOriginInSrc() - b.TgtOriginInSrc()).norm());
      }
    }
    return difference;
  };

  const PoseDifference held =
      solve_twice(AraelGauge::THREE_POINTS, /*lambda_floor=*/-1.0);
  EXPECT_LT(held.rotation_deg, 1e-9);
  EXPECT_LT(held.proj_center, 1e-9);

  const PoseDifference free =
      solve_twice(AraelGauge::FREE, /*lambda_floor=*/1e-8);
  EXPECT_GT(free.rotation_deg, 1e-9);
}

// The Ceres backend's ill-conditioned free-gauge problem: cameras on a
// narrow baseline, rotations held, translations and points free. With
// the gauge held, and with it free on the Ceres backend's damping floor,
// every damped system factorizes and the solve is usable.
TEST(AraelBundleAdjuster, NarrowBaselineStepsStayValid) {
  SetPRNGSeed(42);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &gt_reconstruction);

  // Place cameras along a narrow baseline at distance 5 from the point cloud
  // (b / Z ~ 4e-4) and reproject exact 2D observations.
  constexpr double kBaseline = 2e-3;
  for (const frame_t frame_id : gt_reconstruction.RegFrameIds()) {
    const double x = kBaseline * (static_cast<int>(frame_id) - 2);
    const Eigen::Vector3d proj_center(x, 0.0, -5.0);
    gt_reconstruction.Frame(frame_id).SetRigFromWorld(
        Rigid3d(Eigen::Quaterniond::Identity(), -proj_center));
  }
  for (const image_t image_id : gt_reconstruction.RegImageIds()) {
    Image& image = gt_reconstruction.Image(image_id);
    const Camera& camera = *image.CameraPtr();
    for (Point2D& point2D : image.Points2D()) {
      if (point2D.HasPoint3D()) {
        point2D.xy = *camera.ImgFromCam(
            image.CamFromWorld() *
            gt_reconstruction.Point3D(point2D.point3D_id).xyz);
      }
    }
  }

  // Perturb camera orientations with a slight inward vergence bias and keep
  // rotations fixed to exercise an ill-conditioned free-gauge translation and
  // point update.
  Reconstruction noisy_reconstruction = gt_reconstruction;
  for (const frame_t frame_id : noisy_reconstruction.RegFrameIds()) {
    const double x = kBaseline * (static_cast<int>(frame_id) - 2);
    const double yaw = -0.195 * x;
    Rigid3d& rig_from_world =
        noisy_reconstruction.Frame(frame_id).RigFromWorld();
    rig_from_world.rotation() =
        Eigen::Quaterniond(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY())) *
        rig_from_world.rotation();
  }

  BundleAdjustmentConfig config;
  for (const image_t image_id : noisy_reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  for (const bool free_gauge : {false, true}) {
    SCOPED_TRACE(free_gauge ? "gauge free" : "gauge held");
    Reconstruction reconstruction = noisy_reconstruction;
    BundleAdjustmentOptions options =
        free_gauge ? FreeGaugeOptions() : HeldGaugeOptions();
    options.refine_focal_length = false;
    options.refine_extra_params = false;
    options.constant_rig_from_world_rotation = true;
    options.ceres->loss_function_type = CeresLossFunctionType::HUBER;
    options.arael->max_num_iterations = 50;
    const auto summary = SolveArael(options, config, reconstruction);
    EXPECT_TRUE(summary->IsSolutionUsable());
    EXPECT_EQ(GetAraelSummary(summary.get()).num_factorization_failures, 0);
  }
}

TEST(AraelBundleAdjuster, AllPointsConstant) {
  // The default route forces the reduction; with every point constant
  // there is nothing to eliminate and the solve must still run.
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  BundleAdjustmentOptions options;
  ASSERT_EQ(options.arael->schur_policy, AraelSchurPolicy::FORCE);
  options.refine_points3D = false;
  const auto summary = SolveArael(options, config, reconstruction);
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);
  EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters, 16);
}

// A constant parameter keeps the reconstruction's value exactly: the
// backend writes back only what the solve could have moved.
TEST(AraelBundleAdjuster, ConstantParametersKeepTheirValues) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.num_points2D_without_point3D = 0;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  reconstruction.DeleteObservation(3, 0);

  const auto orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.SetConstantRigFromWorldPose(1);
  config.SetConstantRigFromWorldPose(2);
  config.SetConstantCamIntrinsics(2);

  const auto summary =
      SolveArael(BundleAdjustmentOptions(), config, reconstruction);
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  ExpectVariableCamera(reconstruction.Camera(1), orig_reconstruction.Camera(1));
  ExpectConstantCamera(reconstruction.Camera(2), orig_reconstruction.Camera(2));
  ExpectConstantCamera(reconstruction.Camera(3), orig_reconstruction.Camera(3));
  for (const image_t image_id : {1, 2, 3}) {
    EXPECT_THAT(reconstruction.Image(image_id).CamFromWorld(),
                Rigid3dEq(orig_reconstruction.Image(image_id).CamFromWorld()));
  }
}

// So do the constant intrinsics of a camera with variable ones, also in the
// f32 model, which cannot hold their values.
TEST(AraelBundleAdjuster, ConstantIntrinsicsOfAVariableCameraKeepTheirValues) {
  Reconstruction orig_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.camera_model_id = OpenCVCameraModel::model_id;
  synthetic_dataset_options.camera_params = {
      1000.1, 1000.2, 512.3, 384.4, -0.1, 0.02, 0.001, -0.002};
  SynthesizeDataset(synthetic_dataset_options, &orig_reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &orig_reconstruction);

  BundleAdjustmentConfig config;
  for (const image_t image_id : orig_reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  for (const AraelPrecision precision :
       {AraelPrecision::F64, AraelPrecision::F32}) {
    if (precision == AraelPrecision::F32 && !AraelF32Available()) {
      continue;
    }
    SCOPED_TRACE(precision);
    BundleAdjustmentOptions options;
    options.arael->precision = precision;
    options.refine_extra_params = false;
    Reconstruction reconstruction = orig_reconstruction;
    const auto summary = SolveArael(options, config, reconstruction);
    ASSERT_TRUE(summary->IsSolutionUsable());

    for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
      const std::vector<double>& orig_params =
          orig_reconstruction.Camera(camera_id).params;
      for (const size_t idx : camera.FocalLengthIdxs()) {
        EXPECT_NE(camera.params[idx], orig_params[idx]);
      }
      for (const size_t idx : camera.PrincipalPointIdxs()) {
        EXPECT_EQ(camera.params[idx], orig_params[idx]);
      }
      for (const size_t idx : camera.ExtraParamsIdxs()) {
        EXPECT_EQ(camera.params[idx], orig_params[idx]);
      }
    }
  }
}

// Every COLMAP camera model builds an adjuster; a model added upstream
// later fails here until the backend has it.
TEST(AraelBundleAdjuster, SupportsEveryCameraModel) {
  int num_models = 0;
  for (int id = 0; ExistsCameraModelWithId(static_cast<CameraModelId>(id));
       ++id) {
    const CameraModelId model_id = static_cast<CameraModelId>(id);
    SCOPED_TRACE(CameraModelIdToName(model_id));
    ++num_models;
    Reconstruction reconstruction;
    SyntheticDatasetOptions synthetic_dataset_options;
    synthetic_dataset_options.num_rigs = 3;
    synthetic_dataset_options.num_cameras_per_rig = 1;
    synthetic_dataset_options.num_frames_per_rig = 1;
    synthetic_dataset_options.num_points3D = 100;
    synthetic_dataset_options.camera_model_id = model_id;
    synthetic_dataset_options.camera_params =
        CameraModelInitializeParams(model_id,
                                    /*focal_length=*/1000,
                                    synthetic_dataset_options.camera_width,
                                    synthetic_dataset_options.camera_height);
    SynthesizeDataset(synthetic_dataset_options, &reconstruction);

    BundleAdjustmentConfig config;
    config.AddImage(1);
    config.AddImage(2);
    config.AddImage(3);

    EXPECT_NO_THROW(CreateDefaultAraelBundleAdjuster(
        BundleAdjustmentOptions(), config, reconstruction));
  }
  EXPECT_EQ(num_models, 19);
}

TEST(AraelBundleAdjuster, SolveRecord) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 50;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  BundleAdjustmentOptions options;
  options.report_path = (CreateTestDir() / "ba_report.jsonl").string();
  // Two solves append two records; each gathers the timing.
  for (int i = 0; i < 2; ++i) {
    const auto summary = SolveArael(options, config, reconstruction);
    ASSERT_NE(summary->termination_type,
              BundleAdjustmentTerminationType::FAILURE);
    const AraelBundleAdjustmentSummary& arael_summary =
        GetAraelSummary(summary.get());
    EXPECT_TRUE(arael_summary.has_timing);
    EXPECT_GT(arael_summary.wall_time, 0.0);
    EXPECT_NE(arael_summary.BriefReport().find("Time :"), std::string::npos);
  }

  std::ifstream file(options.report_path);
  std::vector<std::string> lines;
  for (std::string line; std::getline(file, line);) {
    lines.push_back(line);
  }
  ASSERT_EQ(lines.size(), 2);
  EXPECT_NE(lines[0].find("\"backend\": \"arael\""), std::string::npos);
  EXPECT_NE(lines[0].find("\"iterations\": "), std::string::npos);
  EXPECT_NE(lines[0].find("\"timing\": {"), std::string::npos);
  EXPECT_NE(lines[0].find("\"setup\": {\"blocks\": "), std::string::npos);
  EXPECT_NE(lines[0].find("\"factorization_failures\": "), std::string::npos);
  EXPECT_NE(lines[0].find("\"thread_use\": {\"sweeps\": "), std::string::npos);
  EXPECT_NE(lines[0].find("\"rejected\": "), std::string::npos);
  EXPECT_NE(lines[0].find("\"gpu_layout\": "), std::string::npos);
  EXPECT_NE(lines[0].find("\"termination\": \"converged\""), std::string::npos);
}

// A non-finite value is written as null; JSON has no infinity or NaN.
TEST(AraelBundleAdjustmentSummary, JsonRecordWritesNonFiniteAsNull) {
  AraelBundleAdjustmentSummary summary;
  summary.initial_cost = std::numeric_limits<double>::infinity();
  summary.final_cost = 1.5;
  summary.wall_time = std::numeric_limits<double>::quiet_NaN();
  const std::string line = summary.JsonRecord();
  EXPECT_NE(line.find("\"initial_cost\": null"), std::string::npos);
  EXPECT_NE(line.find("\"final_cost\": 1.5"), std::string::npos);
  EXPECT_NE(line.find("\"time\": null"), std::string::npos);
  EXPECT_EQ(line.find("inf"), std::string::npos);
  EXPECT_EQ(line.find("nan"), std::string::npos);
}

// The gain-ratio driver is the default on the preset's settings, and
// the preset's own schedule stays selectable; both converge.
TEST(AraelBundleAdjuster, Drivers) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 50;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  EXPECT_EQ(BundleAdjustmentOptions().arael->driver, AraelDriver::NIELSEN);
  for (const AraelDriver driver : {AraelDriver::NIELSEN, AraelDriver::PRESET}) {
    std::ostringstream name;
    name << driver;
    SCOPED_TRACE(name.str());
    Reconstruction solved = reconstruction;
    BundleAdjustmentOptions options;
    options.arael->driver = driver;
    const auto summary = SolveArael(options, config, solved);
    EXPECT_EQ(summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);
  }
}

Reconstruction CancellationReconstruction(BundleAdjustmentConfig* config);

// Every damped attempt is accepted, not factorized, or rejected; the
// summary counts each.
TEST(AraelBundleAdjuster, AttemptsAddUp) {
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = CancellationReconstruction(&config);
  BundleAdjustmentOptions options;
  // a start far from Gauss-Newton: some steps are rejected
  options.arael->initial_lambda = 1e-12;
  const auto summary = SolveArael(options, config, reconstruction);
  const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
  EXPECT_GT(s.num_iterations, 0);
  EXPECT_EQ(s.num_iterations,
            s.num_accepted_iterations + s.num_factorization_failures +
                s.num_rejected_steps);
}

// A solve saves its case to save_dir: the model before the solve as JSON,
// and beside it the settings and the record. With save_min_failures 0
// every case is kept; with a bar no solve reaches, none is.
TEST(AraelBundleAdjuster, SavesCases) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = CancellationReconstruction(&config);
  const std::filesystem::path dir = CreateTestDir() / "kept";
  Reconstruction solved = reconstruction;
  BundleAdjustmentOptions options;
  options.arael->save_dir = dir.string();
  options.arael->save_min_failures = 0;
  options.report_site = "global";
  SolveArael(options, config, solved);
  std::vector<std::filesystem::path> models, settings;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    const std::string file = entry.path().filename().string();
    (file.find(".solve.json") != std::string::npos ? settings : models)
        .push_back(entry.path());
  }
  ASSERT_EQ(models.size(), 1);
  ASSERT_EQ(settings.size(), 1);
  EXPECT_EQ(models[0].filename().string().rfind("global-", 0), 0);
  std::ifstream model_file(models[0]);
  const std::string model((std::istreambuf_iterator<char>(model_file)),
                          std::istreambuf_iterator<char>());
  EXPECT_NE(model.find("\"points\""), std::string::npos);
  std::ifstream settings_file(settings[0]);
  const std::string text((std::istreambuf_iterator<char>(settings_file)),
                         std::istreambuf_iterator<char>());
  EXPECT_NE(text.find("\"lm\": {\"preset\": "), std::string::npos);
  EXPECT_NE(text.find("\"sparse\": {\"schur\": "), std::string::npos);
  EXPECT_NE(text.find("\"schur_grouping\": 1"), std::string::npos);
  EXPECT_NE(text.find("\"record\": {"), std::string::npos);

  // a bar no solve reaches keeps nothing
  const std::filesystem::path none = CreateTestDir() / "none";
  Reconstruction again = reconstruction;
  options.arael->save_dir = none.string();
  options.arael->save_min_failures = 1000000;
  SolveArael(options, config, again);
  EXPECT_TRUE(!std::filesystem::exists(none) ||
              std::filesystem::is_empty(none));
}

// The stop's patience reaches arael's solve, as its saved settings show;
// a non-positive value keeps the preset's (1 for WELL_CONDITIONED).
TEST(AraelBundleAdjuster, Patience) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = CancellationReconstruction(&config);
  for (const int patience : {-1, 3}) {
    SCOPED_TRACE(patience);
    const std::filesystem::path dir =
        CreateTestDir() / ("patience" + std::to_string(patience));
    Reconstruction solved = reconstruction;
    BundleAdjustmentOptions options;
    options.arael->patience = patience;
    options.arael->save_dir = dir.string();
    options.arael->save_min_failures = 0;
    const auto summary = SolveArael(options, config, solved);
    EXPECT_TRUE(summary->IsSolutionUsable());
    std::string text;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
      if (entry.path().filename().string().find(".solve.json") !=
          std::string::npos) {
        std::ifstream file(entry.path());
        text.assign(std::istreambuf_iterator<char>(file),
                    std::istreambuf_iterator<char>());
      }
    }
    const std::string expected =
        "\"patience\": " + std::to_string(patience > 0 ? patience : 1);
    EXPECT_NE(text.find(expected), std::string::npos) << text.substr(0, 200);
  }
}

// A free gauge without a floor of its own gets the Ceres backend's, 1e-8;
// a held gauge keeps the preset's, and a floor given is the one used.
TEST(AraelBundleAdjuster, FreeGaugeFloor) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = CancellationReconstruction(&config);
  struct Case {
    AraelGauge gauge;
    double lambda_floor;
    double expected;
  };
  int index = 0;
  for (const Case& c : {Case{AraelGauge::FREE, -1, 1e-8},
                        Case{AraelGauge::FREE, 1e-6, 1e-6},
                        Case{AraelGauge::THREE_POINTS, -1, 1e-12}}) {
    SCOPED_TRACE(c.gauge);
    const std::filesystem::path dir =
        CreateTestDir() / ("floor" + std::to_string(index++));
    Reconstruction solved = reconstruction;
    BundleAdjustmentOptions options;
    options.arael->gauge = c.gauge;
    options.arael->lambda_floor = c.lambda_floor;
    options.arael->save_dir = dir.string();
    options.arael->save_min_failures = 0;
    SolveArael(options, config, solved);
    std::string text;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
      if (entry.path().filename().string().find(".solve.json") !=
          std::string::npos) {
        std::ifstream file(entry.path());
        text.assign(std::istreambuf_iterator<char>(file),
                    std::istreambuf_iterator<char>());
      }
    }
    const std::string key = "\"lambda_floor\": ";
    const size_t at = text.find(key);
    ASSERT_NE(at, std::string::npos);
    EXPECT_DOUBLE_EQ(std::stod(text.substr(at + key.size())), c.expected);
  }
}

// The summary says what the threads did: the counts asked for, resolved,
// and whether the model's sweeps went over several stores.
TEST(AraelBundleAdjuster, ThreadUse) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = CancellationReconstruction(&config);
  Reconstruction solved = reconstruction;
  BundleAdjustmentOptions options;
  options.arael->num_threads = 3;
  const auto summary = SolveArael(options, config, solved);
  const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
  EXPECT_EQ(s.num_threads, 3);
  EXPECT_EQ(s.sweep_threads, 3);
  EXPECT_EQ(s.linear_threads, 3);
  // the model has a threaded sweep path
  EXPECT_NE(s.assembly_threaded, -1);
  EXPECT_NE(s.cost_threaded, -1);
}

// The warnings arael sent to COLMAP's log while the sink lives.
class AraelWarnings : public google::LogSink {
 public:
  AraelWarnings() { google::AddLogSink(this); }
  ~AraelWarnings() override { google::RemoveLogSink(this); }

  void send(google::LogSeverity severity,
            const char* /*full_filename*/,
            const char* /*base_filename*/,
            int /*line*/,
            const struct ::tm* /*tm_time*/,
            const char* message,
            size_t message_len) override {
    const std::string text(message, message_len);
    if (severity != google::GLOG_WARNING) {
      return;
    }
    if (text.rfind("arael: ", 0) == 0) {
      warnings_.push_back(text);
    } else {
      other_warnings_.push_back(text);
    }
  }

  bool Has(const std::string& part) const {
    for (const std::string& warning : warnings_) {
      if (warning.find(part) != std::string::npos) {
        return true;
      }
    }
    return false;
  }

  // The warnings of COLMAP's own code, the adjuster's among them.
  const std::vector<std::string>& Others() const { return other_warnings_; }

 private:
  std::vector<std::string> warnings_;
  std::vector<std::string> other_warnings_;
};

// One private camera per pose gives three disjoint pairs. The public
// options and the decision in the solve record must agree in both models.
TEST(AraelBundleAdjuster, SchurGrouping) {
  Reconstruction original;
  SyntheticDatasetOptions dataset;
  dataset.num_rigs = 3;
  dataset.num_cameras_per_rig = 1;
  dataset.num_frames_per_rig = 1;
  dataset.num_points3D = 50;
  SynthesizeDataset(dataset, &original);
  BundleAdjustmentConfig config;
  for (const image_t id : original.RegImageIds()) {
    config.AddImage(id);
  }
  for (const auto precision : {AraelPrecision::F64, AraelPrecision::F32}) {
    if (precision == AraelPrecision::F32 && !AraelF32Available()) {
      continue;
    }
    SCOPED_TRACE(precision);
    BundleAdjustmentOptions options;
    options.arael->precision = precision;
    ASSERT_EQ(options.arael->schur_grouping, AraelSchurGrouping::AUTO);
    for (const bool group : {true, false}) {
      if (!group) {
        options.arael->schur_grouping = AraelSchurGrouping::OFF;
      }
      Reconstruction solved = original;
      const auto summary = SolveArael(options, config, solved);
      ASSERT_NE(summary->termination_type,
                BundleAdjustmentTerminationType::FAILURE);
      const auto& result = GetAraelSummary(summary.get());
      EXPECT_EQ(result.grouping_status, group ? "Grouped" : "Off");
      EXPECT_EQ(result.grouped_pairs, group ? 3 : 0);
      EXPECT_EQ(result.grouping_candidates, group ? 3 : 0);
      EXPECT_EQ(result.grouping_width, group ? 8 : 0);
      EXPECT_EQ(result.gpu_reserved_bytes, 0);
      EXPECT_NE(result.BriefReport().find(group ? "Grouping : Grouped"
                                                : "Grouping : Off"),
                std::string::npos);
      EXPECT_NE(result.JsonRecord().find(group ? "\"grouped_pairs\": 3"
                                               : "\"grouped_pairs\": 0"),
                std::string::npos);
    }
  }
}

TEST(AraelBundleAdjuster, SharedCameraStaysSeparate) {
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = CancellationReconstruction(&config);
  const auto summary =
      SolveArael(BundleAdjustmentOptions(), config, reconstruction);
  const auto& result = GetAraelSummary(summary.get());
  EXPECT_EQ(result.grouping_status, "SharedBlock");
  EXPECT_EQ(result.grouping_candidates, 3);
  EXPECT_EQ(result.grouped_pairs, 0);
  EXPECT_NE(result.JsonRecord().find("\"grouping_status\": \"SharedBlock\""),
            std::string::npos);
}

// arael's messages go to COLMAP's log, so a setting a route ignores is a
// warning there: conjugate gradients on the host ignore mixed precision.
TEST(AraelBundleAdjuster, WarningsReachTheLog) {
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = CancellationReconstruction(&config);
  BundleAdjustmentOptions options;
  options.arael->schur_solve = AraelSchurSolve::ITERATIVE;
  options.arael->mixed_precision = true;
  AraelWarnings warnings;
  SolveArael(options, config, reconstruction);
  EXPECT_TRUE(warnings.Has("mixed precision is ignored"));
}

// schur_solve AUTO factorizes below the host's image count and solves by
// conjugate gradients from it; the GPU's count does not apply on the host.
TEST(AraelBundleAdjuster, AutoSchurSolveOnTheHost) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = CancellationReconstruction(&config);
  const int num_images = static_cast<int>(config.NumImages());
  for (const bool iterative : {false, true}) {
    SCOPED_TRACE(iterative);
    BundleAdjustmentOptions options;
    options.arael->schur_solve = AraelSchurSolve::AUTO;
    options.arael->min_num_images_iterative_cpu =
        iterative ? num_images : num_images + 1;
    options.arael->min_num_images_iterative_gpu = iterative ? 1000 : 0;
    Reconstruction solved = reconstruction;
    const auto summary = SolveArael(options, config, solved);
    EXPECT_EQ(summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);
    const std::string& route = GetAraelSummary(summary.get()).linear_solver;
    if (iterative) {
      EXPECT_EQ(GetAraelSummary(summary.get()).grouping_status, "Iterative");
    }
    EXPECT_EQ(route.find("conjugate gradients") != std::string::npos, iterative)
        << route;
  }
}

// On a GPU schur_solve AUTO picks by the GPU's image count, not the host's.
// Runs on arael's CPU device, which needs no GPU, where the build has it.
TEST(AraelBundleAdjuster, AutoSchurSolveOnAGpu) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = CancellationReconstruction(&config);
  const int num_images = static_cast<int>(config.NumImages());
  for (const bool iterative : {false, true}) {
    SCOPED_TRACE(iterative);
    BundleAdjustmentOptions options;
    options.arael->gpu = AraelGpu::CPU;
    options.arael->schur_solve = AraelSchurSolve::AUTO;
    options.arael->min_num_images_iterative_gpu =
        iterative ? num_images : num_images + 1;
    options.arael->min_num_images_iterative_cpu = iterative ? 1000 : 0;
    Reconstruction solved = reconstruction;
    std::shared_ptr<BundleAdjustmentSummary> summary;
    try {
      summary = SolveArael(options, config, solved);
    } catch (const std::invalid_argument& error) {
      GTEST_SKIP() << error.what();
    }
    EXPECT_EQ(summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);
    const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
    EXPECT_FALSE(s.gpu.empty());
    EXPECT_GT(s.gpu_reserved_bytes, 0);
    EXPECT_EQ(s.grouping_status, iterative ? "Iterative" : "SharedBlock");
    EXPECT_EQ(s.linear_solver.find("conjugate gradients") != std::string::npos,
              iterative)
        << s.linear_solver;
  }
}

// cg_tol reaches the solve: a looser tolerance takes fewer CG iterations.
TEST(AraelBundleAdjuster, CgTolerance) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = CancellationReconstruction(&config);
  const auto cg_iterations = [&](const double tol) {
    BundleAdjustmentOptions options;
    options.arael->schur_solve = AraelSchurSolve::ITERATIVE;
    options.arael->cg_tol = tol;
    options.arael->max_num_iterations = 1;
    Reconstruction solved = reconstruction;
    const auto summary = SolveArael(options, config, solved);
    const std::string& route = GetAraelSummary(summary.get()).linear_solver;
    const size_t at = route.find("conjugate gradients, ");
    EXPECT_NE(at, std::string::npos) << route;
    return std::stoi(route.substr(at + 21));
  };
  EXPECT_LT(cg_iterations(1e-1), cg_iterations(1e-12));
}

// A problem without observations has no gauge to hold: the adjuster of an
// empty config is built and solved without a warning.
TEST(AraelBundleAdjuster, EmptyProblemHasNoGaugeToHold) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  for (const AraelGauge gauge : {AraelGauge::FREE, AraelGauge::THREE_POINTS}) {
    SCOPED_TRACE(gauge);
    BundleAdjustmentOptions options;
    options.arael->gauge = gauge;
    AraelWarnings warnings;
    const auto summary =
        SolveArael(options, BundleAdjustmentConfig(), reconstruction);
    EXPECT_EQ(summary->num_residuals, 0);
    EXPECT_TRUE(warnings.Others().empty())
        << (warnings.Others().empty() ? "" : warnings.Others().front());
  }
}

// An f64 solve on `gpu`, or nothing when this build lacks that GPU's runtime
// (ARAEL_GPU): asking for it then throws, as for a backend not compiled in.
std::shared_ptr<BundleAdjustmentSummary> SolveAraelOnGpu(
    const AraelGpu gpu,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction) {
  BundleAdjustmentOptions options;
  options.arael->gpu = gpu;
  options.arael->precision = AraelPrecision::F64;
  try {
    return SolveArael(options, config, reconstruction);
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("not available"),
              std::string::npos)
        << error.what();
    return nullptr;
  }
}

// A solve on a GPU reaches the host's result, and the summary says what ran
// there: on arael's CPU device, which needs no GPU, and on the machine's
// preferred GPU (AUTO), each where the build has the runtime.
TEST(AraelBundleAdjuster, GpuSolveReachesTheHostsResult) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = CancellationReconstruction(&config);
  Reconstruction on_host = reconstruction;
  const auto host_summary =
      SolveArael(BundleAdjustmentOptions(), config, on_host);
  const AraelBundleAdjustmentSummary& host =
      GetAraelSummary(host_summary.get());
  EXPECT_TRUE(host.gpu.empty());

  int num_gpu_solves = 0;
  for (const AraelGpu gpu : {AraelGpu::CPU, AraelGpu::AUTO}) {
    std::ostringstream name;
    name << gpu;
    SCOPED_TRACE(name.str());
    Reconstruction on_gpu = reconstruction;
    const auto summary = SolveAraelOnGpu(gpu, config, on_gpu);
    if (summary == nullptr) {
      continue;
    }
    const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
    if (gpu == AraelGpu::AUTO && s.gpu.empty()) {
      // the machine has no GPU of the build's runtimes: solved on the host
      continue;
    }
    ++num_gpu_solves;
    EXPECT_EQ(summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);
    if (s.gpu.rfind("metal:", 0) == 0) {
      // No f64 on Metal: the host assembles, the GPU factorizes in f32.
      EXPECT_NE(s.gpu.find("solves, f32 factor"), std::string::npos) << s.gpu;
    } else {
      EXPECT_NE(s.gpu.find("assembly, solves and loop"), std::string::npos)
          << s.gpu;
    }
    EXPECT_NEAR(s.final_cost, host.final_cost, 1e-6 * host.final_cost);
    for (const auto& [point3D_id, point3D] : on_host.Points3D()) {
      EXPECT_LT((on_gpu.Point3D(point3D_id).xyz - point3D.xyz).norm(), 1e-4);
    }
  }
  if (num_gpu_solves == 0) {
    GTEST_SKIP() << "no solve ran on a GPU: the build has no GPU runtime "
                    "(ARAEL_GPU), or the machine no GPU of its runtimes";
  }
}

TEST(AraelBundleAdjuster, GpuCanAssemble) {
  const auto& gpus = AraelAvailableGpus();
  EXPECT_EQ(AraelHasAutoGpu(), !gpus.empty());
  for (const AraelPrecision precision :
       {AraelPrecision::F64, AraelPrecision::F32}) {
    SCOPED_TRACE(precision);
    EXPECT_FALSE(AraelGpuCanAssemble(AraelGpu::NONE, precision));
    for (const AraelGpu gpu : {AraelGpu::CUDA, AraelGpu::HIP, AraelGpu::CPU}) {
      EXPECT_TRUE(AraelGpuCanAssemble(gpu, precision)) << gpu;
    }
    const bool expected =
        !gpus.empty() && AraelGpuCanAssemble(gpus.front().gpu, precision);
    EXPECT_EQ(AraelGpuCanAssemble(AraelGpu::AUTO, precision), expected);
  }
  EXPECT_FALSE(AraelGpuCanAssemble(AraelGpu::METAL, AraelPrecision::F64));
  EXPECT_TRUE(AraelGpuCanAssemble(AraelGpu::METAL, AraelPrecision::F32));
  EXPECT_EQ(AraelGpuCanAssemble(AraelGpu::METAL, AraelPrecision::AUTO),
            AraelF32Available());
  EXPECT_TRUE(AraelGpuCanAssemble(AraelGpu::CUDA, AraelPrecision::AUTO));
  EXPECT_FALSE(AraelGpuCanAssemble(AraelGpu::NONE, AraelPrecision::AUTO));
}

// The machine's GPUs are listed as the options name them, and AUTO solves
// on the first of them.
TEST(AraelBundleAdjuster, AvailableGpus) {
  const std::vector<AraelGpuDevice>& gpus = AraelAvailableGpus();
  for (const AraelGpuDevice& gpu : gpus) {
    EXPECT_TRUE(gpu.gpu == AraelGpu::CUDA || gpu.gpu == AraelGpu::HIP ||
                gpu.gpu == AraelGpu::METAL)
        << gpu.gpu;
    EXPECT_GE(gpu.index, 0);
    EXPECT_FALSE(gpu.name.empty());
  }
  if (gpus.empty()) {
    GTEST_SKIP() << "the machine has no GPU of the build's runtimes";
  }
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = CancellationReconstruction(&config);
  BundleAdjustmentOptions options;
  options.arael->gpu = AraelGpu::AUTO;
  const auto summary = SolveArael(options, config, reconstruction);
  std::ostringstream label;
  label << gpus.front().gpu;
  std::string expected = label.str();
  StringToLower(&expected);
  expected +=
      ":" + std::to_string(gpus.front().index) + " " + gpus.front().name;
  EXPECT_EQ(GetAraelSummary(summary.get()).gpu.rfind(expected, 0), 0)
      << GetAraelSummary(summary.get()).gpu << " against " << expected;
}

// With the GPU's assembly off the host assembles and the GPU solves, to the
// same result.
TEST(AraelBundleAdjuster, GpuSolvesWithHostAssembly) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = CancellationReconstruction(&config);
  Reconstruction on_host = reconstruction;
  const auto host_summary =
      SolveArael(BundleAdjustmentOptions(), config, on_host);

  Reconstruction on_gpu = reconstruction;
  BundleAdjustmentOptions options;
  options.arael->gpu = AraelGpu::CPU;
  options.arael->gpu_assembly = false;
  options.arael->precision = AraelPrecision::F64;
  std::shared_ptr<BundleAdjustmentSummary> summary;
  try {
    summary = SolveArael(options, config, on_gpu);
  } catch (const std::invalid_argument&) {
    GTEST_SKIP() << "this build has no CPU device (ARAEL_GPU=cpu)";
  }
  const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
  EXPECT_EQ(summary->termination_type,
            BundleAdjustmentTerminationType::CONVERGENCE);
  EXPECT_NE(s.gpu.find("solves"), std::string::npos) << s.gpu;
  EXPECT_EQ(s.gpu.find("assembly, solves and loop"), std::string::npos)
      << s.gpu;
  EXPECT_NEAR(s.final_cost,
              GetAraelSummary(host_summary.get()).final_cost,
              1e-6 * s.final_cost);
}

// Metal's route, run on the CPU device: no f64 on the GPU, so the host
// assembles, the GPU computes in df32 and factorizes in f32, and mixed
// precision refines the steps. It reaches the host's result.
TEST(AraelBundleAdjuster, MetalRouteReachesTheHostsResult) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = CancellationReconstruction(&config);
  Reconstruction on_host = reconstruction;
  const auto host_summary =
      SolveArael(BundleAdjustmentOptions(), config, on_host);

  Reconstruction on_gpu = reconstruction;
  BundleAdjustmentOptions options;
  options.arael->gpu = AraelGpu::CPU;
  options.arael->gpu_assembly = false;
  options.arael->gpu_wide = AraelGpuWide::DF32;
  options.arael->mixed_precision = true;
  std::shared_ptr<BundleAdjustmentSummary> summary;
  try {
    summary = SolveArael(options, config, on_gpu);
  } catch (const std::invalid_argument&) {
    GTEST_SKIP() << "this build has no CPU device (ARAEL_GPU=cpu)";
  }
  const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
  EXPECT_EQ(summary->termination_type,
            BundleAdjustmentTerminationType::CONVERGENCE);
  EXPECT_NE(s.gpu.find("wide df32, solves, f32 factor"), std::string::npos)
      << s.gpu;
  EXPECT_NEAR(s.final_cost,
              GetAraelSummary(host_summary.get()).final_cost,
              1e-6 * s.final_cost);
  // The gauge is free: the two differ by a similarity, and by nothing else.
  std::vector<Eigen::Vector3d> host_points;
  std::vector<Eigen::Vector3d> gpu_points;
  for (const auto& [point3D_id, point3D] : on_host.Points3D()) {
    host_points.push_back(point3D.xyz);
    gpu_points.push_back(on_gpu.Point3D(point3D_id).xyz);
  }
  Sim3d host_from_gpu;
  ASSERT_TRUE(EstimateSim3d(gpu_points, host_points, host_from_gpu));
  for (size_t i = 0; i < host_points.size(); ++i) {
    EXPECT_LT((host_from_gpu * gpu_points[i] - host_points[i]).norm(), 1e-6);
  }
}

// With a GPU the envelope route is taken only when asked for by name; it
// runs on the host, so the GPU is then unused and the log says so.
TEST(AraelBundleAdjuster, EnvelopeRouteLeavesTheGpuUnused) {
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = CancellationReconstruction(&config);
  BundleAdjustmentOptions options;
  options.arael->gpu = AraelGpu::CPU;
  options.arael->envelope = AraelRouteMode::ALWAYS;
  AraelWarnings warnings;
  std::shared_ptr<BundleAdjustmentSummary> summary;
  try {
    summary = SolveArael(options, config, reconstruction);
  } catch (const std::invalid_argument&) {
    GTEST_SKIP() << "this build has no CPU device (ARAEL_GPU=cpu)";
  }
  const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
  EXPECT_EQ(summary->termination_type,
            BundleAdjustmentTerminationType::CONVERGENCE);
  EXPECT_NE(s.gpu.find("not used"), std::string::npos) << s.gpu;
  EXPECT_TRUE(warnings.Has("was given and is not used"));
}

// A mapper can ignore an unusable summary. A device failure before the
// first iteration must reach its caller as well as the solve record.
TEST(AraelBundleAdjuster, DeviceStartupFailureIsRecordedAndThrown) {
  BundleAdjustmentConfig config;
  const Reconstruction original = CancellationReconstruction(&config);
  Reconstruction reconstruction = original;
  BundleAdjustmentOptions options;
  options.arael->gpu = AraelGpu::CPU;
  options.arael->gpu_index = 7;  // The CPU test device only has index 0.
  options.report_path = (CreateTestDir() / "ba_report.jsonl").string();
  options.report_site = "global";
  std::string message;
  try {
    SolveArael(options, config, reconstruction);
  } catch (const std::invalid_argument& error) {
    ASSERT_NE(std::string(error.what()).find("ARAEL_GPU"), std::string::npos);
    GTEST_SKIP() << "this build has no CPU device (ARAEL_GPU=cpu)";
  } catch (const AraelDeviceError& error) {
    message = error.what();
  }
  EXPECT_NE(message.find("index 0 only, not 7"), std::string::npos) << message;
  std::ifstream file(options.report_path);
  std::string line;
  ASSERT_TRUE(std::getline(file, line));
  EXPECT_NE(line.find("\"site\": \"global\""), std::string::npos);
  EXPECT_NE(line.find("\"iterations\": 0"), std::string::npos);
  EXPECT_NE(line.find("index 0 only, not 7"), std::string::npos) << line;
  EXPECT_FALSE(std::getline(file, line));
  for (const auto& [id, point] : original.Points3D()) {
    EXPECT_EQ(reconstruction.Point3D(id).xyz, point.xyz);
  }
}

// A GPU whose runtime the build lacks is an error of the configuration: the
// solve throws, naming what is missing, and changes nothing. Metal's
// runtime is in no build outside macOS. Metal has no f64, so the adapter
// turns mixed precision on, and the missing runtime is the only reason
// left.
TEST(AraelBundleAdjuster, GpuWithoutItsRuntimeThrows) {
#ifdef __APPLE__
  GTEST_SKIP() << "a macOS build can have every runtime";
#else
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = CancellationReconstruction(&config);
  Reconstruction solved = reconstruction;
  BundleAdjustmentOptions options;
  options.arael->gpu = AraelGpu::METAL;
  std::string message;
  try {
    SolveArael(options, config, solved);
  } catch (const std::invalid_argument& error) {
    message = error.what();
  }
  EXPECT_NE(message.find("not available"), std::string::npos) << message;
  EXPECT_NE(message.find("ARAEL_GPU"), std::string::npos) << message;
  EXPECT_EQ(message.find("MixedPrecision"), std::string::npos) << message;
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    EXPECT_EQ(solved.Point3D(point3D_id).xyz, point3D.xyz);
  }
#endif
}

Reconstruction CancellationReconstruction(BundleAdjustmentConfig* config) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 20;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1.0;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config->AddImage(image_id);
  }
  return reconstruction;
}

// A stop requested through check_if_stopped ends the solve at the first
// damped attempt with a usable solution, USER_SUCCESS as in the Ceres
// backend.
TEST(AraelBundleAdjuster, Cancellation) {
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = CancellationReconstruction(&config);

  int num_checks = 0;
  BundleAdjustmentOptions options;
  options.check_if_stopped = [&num_checks]() {
    ++num_checks;
    return true;
  };
  const auto summary = SolveArael(options, config, reconstruction);

  EXPECT_EQ(num_checks, 1);
  EXPECT_EQ(summary->termination_type,
            BundleAdjustmentTerminationType::USER_SUCCESS);
  EXPECT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(GetAraelSummary(summary.get()).num_iterations, 1);
}

// A check_if_stopped that never stops is asked once per damped attempt
// and leaves the solve as it is without one.
TEST(AraelBundleAdjuster, CancellationNotRequested) {
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = CancellationReconstruction(&config);
  Reconstruction unchecked_reconstruction = reconstruction;
  const auto unchecked_summary =
      SolveArael(BundleAdjustmentOptions(), config, unchecked_reconstruction);

  int num_checks = 0;
  BundleAdjustmentOptions options;
  options.check_if_stopped = [&num_checks]() {
    ++num_checks;
    return false;
  };
  const auto summary = SolveArael(options, config, reconstruction);

  EXPECT_EQ(summary->termination_type,
            BundleAdjustmentTerminationType::CONVERGENCE);
  const AraelBundleAdjustmentSummary& arael_summary =
      GetAraelSummary(summary.get());
  EXPECT_EQ(num_checks, arael_summary.num_iterations);
  EXPECT_EQ(arael_summary.num_iterations,
            GetAraelSummary(unchecked_summary.get()).num_iterations);
  EXPECT_NEAR(arael_summary.final_cost,
              GetAraelSummary(unchecked_summary.get()).final_cost,
              1e-10 * arael_summary.final_cost);
}

TEST(AraelBundleAdjuster, BriefReport) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 50;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  BundleAdjustmentOptions options;
  options.print_summary = true;
  const auto summary =
      CreateDefaultAraelBundleAdjuster(options, config, reconstruction)
          ->Solve();
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);
  const std::string report = summary->BriefReport();
  EXPECT_NE(report.find("arael"), std::string::npos);
  EXPECT_NE(report.find("Parameters"), std::string::npos);
  EXPECT_NE(report.find("CONVERGENCE"), std::string::npos);
  EXPECT_NE(report.find("Loss : TRIVIAL"), std::string::npos);

  options.ceres->loss_function_type = CeresLossFunctionType::CAUCHY;
  options.ceres->loss_function_scale = 2.0;
  const std::string robust_report =
      CreateDefaultAraelBundleAdjuster(options, config, reconstruction)
          ->Solve()
          ->BriefReport();
  EXPECT_NE(robust_report.find("Loss : CAUCHY (scale 2 px)"),
            std::string::npos);
}

// The Ceres backend's cost of the reconstruction under the options.
double CeresCost(const BundleAdjustmentOptions& options,
                 const BundleAdjustmentConfig& config,
                 const Reconstruction& reconstruction) {
  Reconstruction copy = reconstruction;
  auto bundle_adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, copy);
  double cost = 0.0;
  bundle_adjuster->Problem()->Evaluate(
      ceres::Problem::EvaluateOptions(), &cost, nullptr, nullptr, nullptr);
  return cost;
}

struct OptimumCase {
  std::string name;
  int num_rigs = 1;
  int num_cameras_per_rig = 1;
  int num_frames_per_rig = 1;
  CameraModelId camera_model_id = SimpleRadialCameraModel::model_id;
  std::vector<double> camera_params;
  // Whether three points are held constant.
  bool three_constant_points = false;
  CeresLossFunctionType loss = CeresLossFunctionType::TRIVIAL;
  // Scales the pose and point noise. A robust loss makes the cost
  // non-convex, so those cases start closer to the optimum for both
  // backends to reach the same one.
  double noise = 1.0;
  // Local bundle adjustment shape: only the first images are in the
  // config, with every point they observe variable, so the points'
  // other observations enter through images outside the config.
  int num_config_images = 0;
  // Whether the camera's extra parameters are variable.
  bool refine_extra_params = true;
};

// Both backends minimize the same cost from the same start; their optima
// must agree to solver tolerance, so arael is held to Ceres' tolerances.
TEST(AraelBundleAdjuster, MatchesCeresOptimum) {
  std::vector<OptimumCase> cases;
  cases.push_back({"simple_radial/4frames", 1, 1, 4});
  cases.push_back({"simple_radial/rig", 2, 3, 5});
  cases.push_back({"simple_radial/3points/soft_l1",
                   1,
                   1,
                   4,
                   SimpleRadialCameraModel::model_id,
                   {},
                   /*three_constant_points=*/true,
                   CeresLossFunctionType::SOFT_L1,
                   0.1});
  cases.push_back({"pinhole/rig/cauchy",
                   1,
                   2,
                   4,
                   PinholeCameraModel::model_id,
                   {1000, 1000, 512, 384},
                   /*three_constant_points=*/false,
                   CeresLossFunctionType::CAUCHY,
                   0.1});
  cases.push_back({"simple_radial/huber",
                   1,
                   1,
                   4,
                   SimpleRadialCameraModel::model_id,
                   {},
                   /*three_constant_points=*/false,
                   CeresLossFunctionType::HUBER,
                   0.1});
  cases.push_back({"simple_radial/local",
                   1,
                   1,
                   6,
                   SimpleRadialCameraModel::model_id,
                   {},
                   /*three_constant_points=*/false,
                   CeresLossFunctionType::TRIVIAL,
                   1.0,
                   2});
  cases.push_back({"simple_radial/rig/local",
                   1,
                   3,
                   4,
                   SimpleRadialCameraModel::model_id,
                   {},
                   /*three_constant_points=*/false,
                   CeresLossFunctionType::TRIVIAL,
                   1.0,
                   4});

  // Every other camera model of the backend, with distortion; the
  // fisheye models at a shorter focal length for a wide field of view.
  cases.push_back({"simple_pinhole",
                   1,
                   1,
                   4,
                   SimplePinholeCameraModel::model_id,
                   {1000, 512, 384}});
  cases.push_back({"radial",
                   1,
                   1,
                   4,
                   RadialCameraModel::model_id,
                   {1000, 512, 384, -0.1, 0.02}});
  cases.push_back({"opencv",
                   1,
                   1,
                   4,
                   OpenCVCameraModel::model_id,
                   {1000, 1000, 512, 384, -0.1, 0.02, 0.001, -0.002}});
  cases.push_back({"opencv/rig",
                   1,
                   3,
                   4,
                   OpenCVCameraModel::model_id,
                   {1000, 1000, 512, 384, -0.1, 0.02, 0.001, -0.002}});
  cases.push_back({"opencv/rig/local",
                   1,
                   3,
                   4,
                   OpenCVCameraModel::model_id,
                   {1000, 1000, 512, 384, -0.1, 0.02, 0.001, -0.002},
                   /*three_constant_points=*/false,
                   CeresLossFunctionType::TRIVIAL,
                   1.0,
                   4});
  // The rational model's numerator and denominator radial terms are
  // nearly interchangeable at small radius, a flat valley where each
  // backend stops at a point of its own; the distortion stays constant
  // and the projection is checked through the other parameters.
  cases.push_back({"full_opencv",
                   1,
                   1,
                   4,
                   FullOpenCVCameraModel::model_id,
                   {1000,
                    1000,
                    512,
                    384,
                    -0.1,
                    0.02,
                    0.001,
                    -0.002,
                    0.005,
                    -0.05,
                    0.01,
                    0.002},
                   /*three_constant_points=*/false,
                   CeresLossFunctionType::TRIVIAL,
                   1.0,
                   0,
                   /*refine_extra_params=*/false});
  cases.push_back({"opencv_fisheye",
                   1,
                   1,
                   4,
                   OpenCVFisheyeCameraModel::model_id,
                   {600, 600, 512, 384, -0.02, 0.005, -0.001, 0.0005}});
  cases.push_back({"opencv_fisheye/rig",
                   1,
                   2,
                   4,
                   OpenCVFisheyeCameraModel::model_id,
                   {600, 600, 512, 384, -0.02, 0.005, -0.001, 0.0005}});
  cases.push_back({"thin_prism_fisheye",
                   1,
                   1,
                   4,
                   ThinPrismFisheyeCameraModel::model_id,
                   {600,
                    600,
                    512,
                    384,
                    -0.02,
                    0.005,
                    0.001,
                    -0.001,
                    -0.001,
                    0.0005,
                    0.0005,
                    -0.0005}});
  cases.push_back({"rad_tan_thin_prism_fisheye",
                   1,
                   1,
                   4,
                   RadTanThinPrismFisheyeModel::model_id,
                   {600,
                    600,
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
                    -0.0003}});
  cases.push_back({"simple_radial_fisheye",
                   1,
                   1,
                   4,
                   SimpleRadialFisheyeCameraModel::model_id,
                   {600, 512, 384, -0.02}});
  cases.push_back({"radial_fisheye",
                   1,
                   1,
                   4,
                   RadialFisheyeCameraModel::model_id,
                   {600, 512, 384, -0.02, 0.005}});
  cases.push_back({"radial_fisheye/rig",
                   1,
                   2,
                   4,
                   RadialFisheyeCameraModel::model_id,
                   {600, 512, 384, -0.02, 0.005}});
  cases.push_back(
      {"fov", 1, 1, 4, FOVCameraModel::model_id, {600, 610, 512, 384, 0.8}});
  // Below omega^2 = 1e-4 the model takes its series in omega; omega is
  // held so the solve stays there.
  cases.push_back({"fov/small_omega",
                   1,
                   1,
                   4,
                   FOVCameraModel::model_id,
                   {1000, 1010, 512, 384, 0.005},
                   /*three_constant_points=*/false,
                   CeresLossFunctionType::TRIVIAL,
                   1.0,
                   0,
                   /*refine_extra_params=*/false});
  cases.push_back({"simple_fisheye",
                   1,
                   1,
                   4,
                   SimpleFisheyeCameraModel::model_id,
                   {600, 512, 384}});
  cases.push_back(
      {"fisheye", 1, 1, 4, FisheyeCameraModel::model_id, {600, 610, 512, 384}});
  cases.push_back({"skewed_pinhole",
                   1,
                   1,
                   4,
                   SkewedPinholeCameraModel::model_id,
                   {1000, 1010, 512, 384, 2.0}});
  cases.push_back({"simple_division",
                   1,
                   1,
                   4,
                   SimpleDivisionCameraModel::model_id,
                   {1000, 512, 384, -0.1}});
  cases.push_back({"division",
                   1,
                   1,
                   4,
                   DivisionCameraModel::model_id,
                   {1000, 1010, 512, 384, 0.05}});
  // EUCM's alpha and beta, with the focal length, leave a nearly flat
  // valley: Ceres is still descending it at 500 iterations. They stay
  // constant, as the rational model's terms do above.
  cases.push_back({"eucm",
                   1,
                   1,
                   4,
                   EUCMCameraModel::model_id,
                   {600, 610, 512, 384, 0.6, 1.1},
                   /*three_constant_points=*/false,
                   CeresLossFunctionType::TRIVIAL,
                   1.0,
                   0,
                   /*refine_extra_params=*/false});
  // No intrinsics to refine: the image width and height are fixed.
  cases.push_back({"equirectangular",
                   1,
                   1,
                   4,
                   EquirectangularCameraModel::model_id,
                   {1024, 768}});

  for (const OptimumCase& c : cases) {
    SCOPED_TRACE(c.name);
    // Each case starts from the same seed, so its problem is the same on
    // every machine, whatever the earlier cases drew.
    SetPRNGSeed();

    Reconstruction reconstruction;
    SyntheticDatasetOptions synthetic_dataset_options;
    synthetic_dataset_options.num_rigs = c.num_rigs;
    synthetic_dataset_options.num_cameras_per_rig = c.num_cameras_per_rig;
    synthetic_dataset_options.num_frames_per_rig = c.num_frames_per_rig;
    synthetic_dataset_options.num_points3D = 200;
    synthetic_dataset_options.camera_model_id = c.camera_model_id;
    if (!c.camera_params.empty()) {
      synthetic_dataset_options.camera_width = 1024;
      synthetic_dataset_options.camera_height = 768;
      synthetic_dataset_options.camera_params = c.camera_params;
    }
    SynthesizeDataset(synthetic_dataset_options, &reconstruction);
    SyntheticNoiseOptions synthetic_noise_options;
    synthetic_noise_options.point2D_stddev = 1.0;
    synthetic_noise_options.point3D_stddev = 0.1 * c.noise;
    synthetic_noise_options.rig_from_world_rotation_stddev = 0.5 * c.noise;
    synthetic_noise_options.rig_from_world_translation_stddev = 0.1 * c.noise;
    SynthesizeNoise(synthetic_noise_options, &reconstruction);

    BundleAdjustmentConfig config;
    const std::vector<image_t> reg_image_ids = reconstruction.RegImageIds();
    const size_t num_config_images =
        c.num_config_images > 0 ? static_cast<size_t>(c.num_config_images)
                                : reg_image_ids.size();
    ASSERT_LE(num_config_images, reg_image_ids.size());
    for (size_t i = 0; i < num_config_images; ++i) {
      config.AddImage(reg_image_ids[i]);
    }
    // A free gauge has no single optimum to compare. Constant parameters
    // hold it, the same for both backends (arael's own fix is off below):
    // three points, or the first frame's pose and one of its points.
    if (c.three_constant_points) {
      for (const point3D_t point3D_id : {1, 2, 3}) {
        config.AddConstantPoint(point3D_id);
      }
    } else {
      const Image& first_image = reconstruction.Image(reg_image_ids[0]);
      config.SetConstantRigFromWorldPose(first_image.FrameId());
      for (const Point2D& point2D : first_image.Points2D()) {
        if (point2D.HasPoint3D()) {
          config.AddConstantPoint(point2D.point3D_id);
          break;
        }
      }
    }
    if (c.num_config_images > 0) {
      for (const image_t image_id : config.Images()) {
        for (const Point2D& point2D :
             reconstruction.Image(image_id).Points2D()) {
          if (point2D.HasPoint3D() && !config.HasPoint(point2D.point3D_id)) {
            config.AddVariablePoint(point2D.point3D_id);
          }
        }
      }
    }

    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.ceres->loss_function_type = c.loss;
    options.ceres->loss_function_scale = 2.0;
    options.ceres->solver_options.max_num_iterations = 500;
    options.ceres->solver_options.function_tolerance = 1e-12;
    options.ceres->solver_options.gradient_tolerance = 1e-12;
    options.ceres->solver_options.parameter_tolerance = 1e-12;
    options.arael->max_num_iterations = 500;
    options.arael->rel_precision = 1e-12;
    // With the gauge held by the config neither backend needs its own
    // hold, nor the damping floor a free gauge gets, which slows the last
    // digits of a flat valley.
    options.ceres->solver_options.max_trust_region_radius = 1e16;
    options.arael->gauge = AraelGauge::FREE;
    options.arael->lambda_floor = 1e-12;
    options.refine_extra_params = c.refine_extra_params;

    Reconstruction ceres_reconstruction = reconstruction;
    const auto ceres_summary =
        CreateDefaultCeresBundleAdjuster(options, config, ceres_reconstruction)
            ->Solve();
    ASSERT_EQ(ceres_summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);

    // Both backends report the cost of the problem they solved, with the
    // poses of images outside the config baked in at construction.
    const double ceres_final =
        dynamic_cast<const CeresBundleAdjustmentSummary&>(*ceres_summary)
            .ceres_summary.final_cost;

    // With every image in the config nothing is baked in, so a fresh
    // evaluation of each written-back solution is its final cost.
    if (c.num_config_images == 0) {
      EXPECT_NEAR(CeresCost(options, config, ceres_reconstruction),
                  ceres_final,
                  1e-9 * ceres_final);
    }

    Reconstruction arael_reconstruction = reconstruction;
    const auto arael_summary =
        SolveArael(options, config, arael_reconstruction);
    ASSERT_EQ(arael_summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);
    const double arael_final = GetAraelSummary(arael_summary.get()).final_cost;
    EXPECT_NEAR(arael_final, ceres_final, 1e-5 * ceres_final);

    if (c.num_config_images == 0) {
      EXPECT_NEAR(CeresCost(options, config, arael_reconstruction),
                  arael_final,
                  1e-9 * arael_final);
    }

    EXPECT_THAT(ceres_reconstruction,
                ReconstructionNear(arael_reconstruction,
                                   /*max_rotation_error_deg=*/1e-2,
                                   /*max_proj_center_error=*/1e-2,
                                   /*max_scale_error=*/std::nullopt,
                                   /*num_obs_tolerance=*/0.0));
  }
}

// arael's cost equals the Ceres backend's under every loss function
// COLMAP has, at a scale where the loss bends the noisy problem's
// residuals, with and without a weight.
TEST(AraelBundleAdjuster, LossesMatchCeres) {
  SetPRNGSeed();
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 2.0;
  synthetic_noise_options.point3D_stddev = 0.01;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  BundleAdjustmentOptions trivial;
  trivial.print_summary = false;
  const double trivial_cost = CeresCost(trivial, config, reconstruction);

  for (const CeresLossFunctionType loss : CeresLossFunctionTypeValues()) {
    for (const double weight : {1.0, 0.25}) {
      std::ostringstream name;
      name << loss << ", weight " << weight;
      SCOPED_TRACE(name.str());
      BundleAdjustmentOptions options;
      options.print_summary = false;
      options.ceres->loss_function_type = loss;
      options.ceres->loss_function_scale = 1.5;
      options.ceres->loss_function_weight = weight;
      options.arael->max_num_iterations = 1;
      const double ceres_cost = CeresCost(options, config, reconstruction);
      ASSERT_TRUE(std::isfinite(ceres_cost));
      if (loss != CeresLossFunctionType::TRIVIAL) {
        // the loss is at work on this problem
        EXPECT_LT(ceres_cost, 0.9 * weight * trivial_cost);
      }

      Reconstruction arael_reconstruction = reconstruction;
      const auto summary = SolveArael(options, config, arael_reconstruction);
      EXPECT_NEAR(GetAraelSummary(summary.get()).initial_cost,
                  ceres_cost,
                  1e-9 * ceres_cost);
    }
  }
}

// A point moved to `in_cam` in the camera frame of the first image of
// its track; with `observed_x` set, that image's observation of it moves
// to that column.
struct PlacedPoint {
  Eigen::Vector3d in_cam;
  std::optional<double> observed_x;
};

struct ResidualCase {
  std::string name;
  CameraModelId camera_model_id;
  std::vector<double> camera_params;
  std::vector<PlacedPoint> placed;
};

// arael's cost equals the Ceres backend's on the same noisy problem, for
// every camera model, with points where the model's projection fails
// (a zero residual in both) or behaves at its edges: behind the camera,
// a negative division discriminant, EUCM's checks, FOV's series near
// omega = 0 and near the optical axis, the equirectangular seam.
TEST(AraelBundleAdjuster, ResidualsMatchCeres) {
  const std::vector<PlacedPoint> behind = {{{0.1, 0.1, -1.0}}};
  const std::vector<ResidualCase> cases = {
      {"pinhole", PinholeCameraModel::model_id, {1000, 1010, 512, 384}, behind},
      {"simple_pinhole",
       SimplePinholeCameraModel::model_id,
       {1000, 512, 384},
       behind},
      {"simple_radial",
       SimpleRadialCameraModel::model_id,
       {1000, 512, 384, -0.1},
       behind},
      {"radial",
       RadialCameraModel::model_id,
       {1000, 512, 384, -0.1, 0.02},
       behind},
      {"opencv",
       OpenCVCameraModel::model_id,
       {1000, 1010, 512, 384, -0.1, 0.02, 0.001, -0.002},
       behind},
      {"full_opencv",
       FullOpenCVCameraModel::model_id,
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
        0.002},
       behind},
      {"opencv_fisheye",
       OpenCVFisheyeCameraModel::model_id,
       {600, 610, 512, 384, -0.02, 0.005, -0.001, 0.0005},
       behind},
      {"thin_prism_fisheye",
       ThinPrismFisheyeCameraModel::model_id,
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
        -0.0005},
       behind},
      {"rad_tan_thin_prism_fisheye",
       RadTanThinPrismFisheyeModel::model_id,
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
        -0.0003},
       behind},
      {"simple_radial_fisheye",
       SimpleRadialFisheyeCameraModel::model_id,
       {600, 512, 384, -0.02},
       behind},
      {"radial_fisheye",
       RadialFisheyeCameraModel::model_id,
       {600, 512, 384, -0.02, 0.005},
       behind},
      {"fov", FOVCameraModel::model_id, {600, 610, 512, 384, 0.8}, behind},
      // Within 1e-2 of the optical axis: the series in the radius.
      {"fov/near_axis",
       FOVCameraModel::model_id,
       {600, 610, 512, 384, 0.8},
       {{{1e-3, 1e-3, 2.0}}}},
      // omega^2 below 1e-4: the series in omega.
      {"fov/small_omega",
       FOVCameraModel::model_id,
       {1000, 1010, 512, 384, 0.005},
       behind},
      {"simple_fisheye",
       SimpleFisheyeCameraModel::model_id,
       {600, 512, 384},
       behind},
      {"fisheye", FisheyeCameraModel::model_id, {600, 610, 512, 384}, behind},
      {"skewed_pinhole",
       SkewedPinholeCameraModel::model_id,
       {1000, 1010, 512, 384, 2.0},
       behind},
      {"simple_division",
       SimpleDivisionCameraModel::model_id,
       {1000, 512, 384, 0.1},
       {}},
      // Far off the axis: w^2 - 4 k (u^2 + v^2) < 0.
      {"simple_division/negative_discriminant",
       SimpleDivisionCameraModel::model_id,
       {1000, 512, 384, 0.1},
       {{{2.0, 1.0, 1.0}}}},
      // The division models check no depth: a point behind the camera
      // projects, far outside the image.
      {"division/behind",
       DivisionCameraModel::model_id,
       {1000, 1010, 512, 384, -0.1},
       {{{0.3, 0.2, -2.0}}}},
      {"eucm",
       EUCMCameraModel::model_id,
       {600, 610, 512, 384, 0.6, 1.1},
       behind},
      // A negative beta, far off the axis: beta (u^2 + v^2) + w^2 < 0.
      {"eucm/negative_radicand",
       EUCMCameraModel::model_id,
       {600, 610, 512, 384, 0.6, -0.5},
       {{{2.0, 1.0, 1.0}}}},
      // Behind the camera, near the seam at longitude pi: the projection
      // lands at the right edge and the observation at the left, so the
      // residual wraps across the seam.
      {"equirectangular",
       EquirectangularCameraModel::model_id,
       {1024, 768},
       {{{0.5, 0.1, -2.0}}, {{1e-3, 0.1, -2.0}, 0.5}}},
  };

  for (const ResidualCase& c : cases) {
    SCOPED_TRACE(c.name);
    SetPRNGSeed();

    Reconstruction reconstruction;
    SyntheticDatasetOptions synthetic_dataset_options;
    synthetic_dataset_options.num_rigs = 1;
    synthetic_dataset_options.num_cameras_per_rig = 1;
    synthetic_dataset_options.num_frames_per_rig = 4;
    synthetic_dataset_options.num_points3D = 100;
    synthetic_dataset_options.camera_model_id = c.camera_model_id;
    synthetic_dataset_options.camera_width = 1024;
    synthetic_dataset_options.camera_height = 768;
    synthetic_dataset_options.camera_params = c.camera_params;
    SynthesizeDataset(synthetic_dataset_options, &reconstruction);
    SyntheticNoiseOptions synthetic_noise_options;
    synthetic_noise_options.point2D_stddev = 1.0;
    synthetic_noise_options.point3D_stddev = 0.1;
    synthetic_noise_options.rig_from_world_rotation_stddev = 0.5;
    synthetic_noise_options.rig_from_world_translation_stddev = 0.1;
    SynthesizeNoise(synthetic_noise_options, &reconstruction);

    std::vector<point3D_t> point3D_ids;
    for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
      point3D_ids.push_back(point3D_id);
    }
    std::sort(point3D_ids.begin(), point3D_ids.end());
    ASSERT_LE(c.placed.size(), point3D_ids.size());
    for (size_t i = 0; i < c.placed.size(); ++i) {
      Point3D& point3D = reconstruction.Point3D(point3D_ids[i]);
      const TrackElement& element = point3D.track.Elements().front();
      Image& image = reconstruction.Image(element.image_id);
      point3D.xyz = Inverse(image.CamFromWorld()) * c.placed[i].in_cam;
      if (c.placed[i].observed_x) {
        image.Point2D(element.point2D_idx).xy.x() = *c.placed[i].observed_x;
      }
    }

    BundleAdjustmentConfig config;
    for (const image_t image_id : reconstruction.RegImageIds()) {
      config.AddImage(image_id);
    }

    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.arael->max_num_iterations = 1;
    const double ceres_cost = CeresCost(options, config, reconstruction);
    ASSERT_TRUE(std::isfinite(ceres_cost));

    Reconstruction arael_reconstruction = reconstruction;
    const auto summary = SolveArael(options, config, arael_reconstruction);
    EXPECT_NEAR(GetAraelSummary(summary.get()).initial_cost,
                ceres_cost,
                1e-9 * ceres_cost);
  }
}

// A pose-prior problem: a synthetic scene whose images carry position
// priors, changed as the fields say before both backends build their
// pose-prior adjusters from it.
struct PriorCase {
  std::string name;
  int num_cameras_per_rig = 1;
  // Noise on the prior positions, their covariance set to match; 0 keeps
  // them exact and without a covariance (the fallback standard deviation).
  double prior_position_stddev = 0.1;
  // Every n-th prior moved by 10 (0: none), under the robust prior loss.
  int outlier_every = 0;
  // Keep every n-th prior only.
  int keep_every = 1;
  // Hold every n-th frame's rig_from_world constant (0: none).
  int constant_frame_every = 0;
};

struct PriorProblem {
  Reconstruction reconstruction;
  BundleAdjustmentConfig config;
  BundleAdjustmentPriors priors;
  BundleAdjustmentOptions options;
};

PriorProblem MakePriorProblem(const PriorCase& c) {
  SetPRNGSeed();
  PriorProblem problem;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = c.num_cameras_per_rig;
  synthetic_dataset_options.num_frames_per_rig = 6;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.prior_position = true;
  // One database per case: the test's directory is shared by its cases.
  std::string database_name = c.name + ".db";
  std::replace(database_name.begin(), database_name.end(), '/', '_');
  auto database = Database::Open(CreateTestDir() / database_name);
  SynthesizeDataset(
      synthetic_dataset_options, &problem.reconstruction, database.get());
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.point3D_stddev = 0.1;
  synthetic_noise_options.rig_from_world_rotation_stddev = 0.5;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.1;
  synthetic_noise_options.prior_position_stddev = c.prior_position_stddev;
  SynthesizeNoise(
      synthetic_noise_options, &problem.reconstruction, database.get());

  std::vector<PosePrior> pose_priors = database->ReadAllPosePriors();
  for (size_t i = 0; i < pose_priors.size(); ++i) {
    if (i % c.keep_every != 0) {
      continue;
    }
    PosePrior pose_prior = pose_priors[i];
    if (c.outlier_every > 0 && i % c.outlier_every == 0) {
      pose_prior.position += Eigen::Vector3d(10, 0, 0);
    }
    problem.priors.pose_priors.push_back(pose_prior);
  }

  for (const image_t image_id : problem.reconstruction.RegImageIds()) {
    problem.config.AddImage(image_id);
  }
  if (c.constant_frame_every > 0) {
    for (const frame_t frame_id : problem.reconstruction.RegFrameIds()) {
      if (frame_id % c.constant_frame_every == 0) {
        problem.config.SetConstantRigFromWorldPose(frame_id);
      }
    }
  }

  problem.options.print_summary = false;
  problem.options.ceres->solver_options.max_num_iterations = 500;
  problem.options.ceres->solver_options.function_tolerance = 1e-12;
  problem.options.ceres->solver_options.gradient_tolerance = 1e-12;
  problem.options.ceres->solver_options.parameter_tolerance = 1e-12;
  problem.options.arael->max_num_iterations = 500;
  problem.options.arael->rel_precision = 1e-12;
  problem.options.pose_prior.use_position = true;
  problem.options.pose_prior.position_alignment_ransac.random_seed = 0;
  if (c.outlier_every > 0) {
    problem.options.ceres->prior_position_loss_function_type =
        CeresLossFunctionType::CAUCHY;
  }
  return problem;
}

std::vector<PriorCase> PriorCases() {
  std::vector<PriorCase> cases;
  cases.push_back({"covariance"});
  cases.push_back({"fallback_stddev", 1, 0.0});
  cases.push_back({"rig", 3});
  cases.push_back({"outliers/robust_loss", 1, 0.1, 4});
  cases.push_back({"some_images", 1, 0.1, 0, 2});
  // Constant frame poses: the rig cameras' priors move only their rig
  // poses.
  cases.push_back({"rig/constant_frames", 3, 0.1, 0, 1, 2});
  // Fewer than three priors: no alignment and no prior residuals.
  cases.push_back({"two_priors", 1, 0.1, 0, 4});
  return cases;
}

// arael's adjuster starts a solve with position priors from the Ceres
// one's cost: the same alignment, normalization, prior residuals and
// weights.
TEST(AraelBundleAdjuster, PosePriorResidualsMatchCeres) {
  for (const PriorCase& c : PriorCases()) {
    SCOPED_TRACE(c.name);
    PriorProblem problem = MakePriorProblem(c);

    // The Ceres backend's cost at the start: its problem is in the
    // normalized frame only during a solve, so a solve of no iterations
    // reports it.
    Reconstruction ceres_reconstruction = problem.reconstruction;
    BundleAdjustmentOptions ceres_options = problem.options;
    ceres_options.ceres->solver_options.max_num_iterations = 0;
    const auto ceres_summary =
        CreateDefaultCeresBundleAdjuster(
            ceres_options, problem.config, ceres_reconstruction, problem.priors)
            ->Solve();
    const double ceres_cost =
        dynamic_cast<const CeresBundleAdjustmentSummary&>(*ceres_summary)
            .ceres_summary.initial_cost;

    BundleAdjustmentOptions options = problem.options;
    options.backend = BundleAdjustmentBackend::ARAEL;
    options.arael->max_num_iterations = 1;
    Reconstruction arael_reconstruction = problem.reconstruction;
    const auto summary =
        CreateDefaultAraelBundleAdjuster(
            options, problem.config, arael_reconstruction, problem.priors)
            ->Solve();
    EXPECT_NEAR(GetAraelSummary(summary.get()).initial_cost,
                ceres_cost,
                1e-9 * ceres_cost);
    // The solve is a pose-prior one when its priors took part, and the
    // alignment to them gives the reconstruction their metric scale. The
    // mapper rescales a reconstruction that is not marked so.
    const bool uses_priors = problem.priors.pose_priors.size() >= 3;
    EXPECT_EQ(
        GetAraelSummary(summary.get()).kind,
        uses_priors ? "pose prior bundle adjustment" : "bundle adjustment");
    EXPECT_EQ(ceres_reconstruction.HasMetricScale(), uses_priors);
    EXPECT_EQ(arael_reconstruction.HasMetricScale(), uses_priors);
  }
}

// A prior on a camera without observations keeps that camera in the
// problem, as in the Ceres backend: the priors are on the non-reference
// camera alone, whose images have lost their observations.
TEST(AraelBundleAdjuster, PosePriorOnRigCameraWithoutVisualObservations) {
  SetPRNGSeed();
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 60;
  synthetic_dataset_options.prior_position = true;
  auto database = Database::Open(CreateTestDir() / "database.db");
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());
  BundleAdjustmentConfig config;
  for (const image_t image_id : gt_reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  FlatHashSet<image_t> non_ref_image_ids;
  for (const image_t image_id : gt_reconstruction.RegImageIds()) {
    Image& image = gt_reconstruction.Image(image_id);
    if (!image.IsRefInFrame()) {
      non_ref_image_ids.insert(image_id);
      for (point2D_t j = 0; j < image.NumPoints2D(); ++j) {
        if (image.Point2D(j).HasPoint3D()) {
          gt_reconstruction.DeleteObservation(image_id, j);
        }
      }
    }
  }
  ASSERT_EQ(non_ref_image_ids.size(), 5);
  Reconstruction reconstruction = gt_reconstruction;
  SyntheticNoiseOptions noise_options;
  noise_options.point3D_stddev = 0.01;
  noise_options.rig_from_world_rotation_stddev = 0.1;
  noise_options.rig_from_world_translation_stddev = 0.005;
  SynthesizeNoise(noise_options, &reconstruction);

  BundleAdjustmentPriors priors;
  for (PosePrior& prior : database->ReadAllPosePriors()) {
    if (non_ref_image_ids.count(prior.corr_data_id.id) > 0) {
      prior.position_covariance = 1e-4 * Eigen::Matrix3d::Identity();
      priors.pose_priors.push_back(prior);
    }
  }
  ASSERT_EQ(priors.pose_priors.size(), 5);

  reconstruction.Transform(Sim3d(
      2.5,
      Eigen::Quaterniond(Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ())),
      Eigen::Vector3d(10.0, -5.0, 2.0)));

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.refine_sensor_from_rig = false;
  options.pose_prior.use_position = true;
  options.pose_prior.position_alignment_ransac.random_seed = 0;

  // The Ceres backend's cost at the start, from a solve of no iterations.
  Reconstruction ceres_reconstruction = reconstruction;
  BundleAdjustmentOptions ceres_options = options;
  ceres_options.ceres->solver_options.max_num_iterations = 0;
  const auto ceres_summary =
      CreateDefaultCeresBundleAdjuster(
          ceres_options, config, ceres_reconstruction, priors)
          ->Solve();
  const double ceres_cost =
      dynamic_cast<const CeresBundleAdjustmentSummary&>(*ceres_summary)
          .ceres_summary.initial_cost;

  options.backend = BundleAdjustmentBackend::ARAEL;
  const auto summary =
      CreateDefaultAraelBundleAdjuster(options, config, reconstruction, priors)
          ->Solve();
  const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(s.kind, "pose prior bundle adjustment");
  EXPECT_NEAR(s.initial_cost, ceres_cost, 1e-9 * ceres_cost);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.05,
                                 /*max_proj_center_error=*/0.05,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.02,
                                 /*align=*/false));
}

// Both backends' pose-prior adjusters reach the same optimum.
TEST(AraelBundleAdjuster, PosePriorMatchesCeresOptimum) {
  for (const PriorCase& c : PriorCases()) {
    SCOPED_TRACE(c.name);
    PriorProblem problem = MakePriorProblem(c);

    Reconstruction ceres_reconstruction = problem.reconstruction;
    const auto ceres_summary =
        CreateDefaultCeresBundleAdjuster(problem.options,
                                         problem.config,
                                         ceres_reconstruction,
                                         problem.priors)
            ->Solve();
    ASSERT_EQ(ceres_summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);
    const double ceres_final =
        dynamic_cast<const CeresBundleAdjustmentSummary&>(*ceres_summary)
            .ceres_summary.final_cost;

    BundleAdjustmentOptions options = problem.options;
    options.backend = BundleAdjustmentBackend::ARAEL;
    Reconstruction arael_reconstruction = problem.reconstruction;
    const auto arael_summary =
        CreateDefaultAraelBundleAdjuster(
            options, problem.config, arael_reconstruction, problem.priors)
            ->Solve();
    ASSERT_EQ(arael_summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);
    EXPECT_NEAR(GetAraelSummary(arael_summary.get()).final_cost,
                ceres_final,
                1e-5 * ceres_final);
    EXPECT_THAT(ceres_reconstruction,
                ReconstructionNear(arael_reconstruction,
                                   /*max_rotation_error_deg=*/1e-2,
                                   /*max_proj_center_error=*/1e-2,
                                   /*max_scale_error=*/std::nullopt,
                                   /*num_obs_tolerance=*/0.0));
  }
}

// Smallest depth of any observation of a registered image.
double MinObservationDepth(const Reconstruction& reconstruction) {
  double min_depth = std::numeric_limits<double>::infinity();
  for (const image_t image_id : reconstruction.RegImageIds()) {
    const Image& image = reconstruction.Image(image_id);
    const Rigid3d cam_from_world = image.CamFromWorld();
    for (const Point2D& point2D : image.Points2D()) {
      if (point2D.HasPoint3D()) {
        const Eigen::Vector3d point_in_cam =
            cam_from_world * reconstruction.Point3D(point2D.point3D_id).xyz;
        min_depth = std::min(min_depth, point_in_cam.z());
      }
    }
  }
  return min_depth;
}

// Points moved behind one of their cameras: that view's observation is
// zeroed, as in the Ceres backend, the solve stays finite and
// converges, and the points' other views bring them back in front.
// The optimum of the clean scene is out of reach from this start for
// either backend, so the cost is not checked.
TEST(AraelBundleAdjuster, PointBehindCamera) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 10;
  synthetic_dataset_options.num_points3D = 200;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.point3D_stddev = 0.1;
  synthetic_noise_options.rig_from_world_rotation_stddev = 0.5;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  // Move five points behind the first camera of their track, at two
  // percent of their depth.
  std::vector<point3D_t> point3D_ids;
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    point3D_ids.push_back(point3D_id);
  }
  std::sort(point3D_ids.begin(), point3D_ids.end());
  for (size_t i = 0; i < 5; ++i) {
    Point3D& point3D = reconstruction.Point3D(point3D_ids[i]);
    const image_t image_id = point3D.track.Elements().front().image_id;
    const Eigen::Vector3d proj_center =
        Inverse(reconstruction.Image(image_id).CamFromWorld()).translation();
    point3D.xyz = proj_center - 0.02 * (point3D.xyz - proj_center);
  }
  ASSERT_LT(MinObservationDepth(reconstruction), 0.0);

  const auto summary =
      SolveArael(BundleAdjustmentOptions(), config, reconstruction);
  ASSERT_EQ(summary->termination_type,
            BundleAdjustmentTerminationType::CONVERGENCE);
  EXPECT_TRUE(std::isfinite(GetAraelSummary(summary.get()).final_cost));
  EXPECT_GT(MinObservationDepth(reconstruction), 0.0);
}

// A point behind every camera that observes it has all its observations
// zeroed and so no curvature. Without the damping floor the solve ends
// in failure, which the record reports; with it the solve converges and
// the point stays where it was.
TEST(AraelBundleAdjuster, PointWithoutActiveObservations) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 10;
  synthetic_dataset_options.num_points3D = 200;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  // Keep two observations of one point and move it behind both cameras,
  // far out along the opposite of their viewing directions.
  std::vector<point3D_t> point3D_ids;
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    point3D_ids.push_back(point3D_id);
  }
  std::sort(point3D_ids.begin(), point3D_ids.end());
  const point3D_t point3D_id = point3D_ids.front();
  const std::vector<TrackElement> elements =
      reconstruction.Point3D(point3D_id).track.Elements();
  ASSERT_GE(elements.size(), 3);
  for (size_t i = 2; i < elements.size(); ++i) {
    reconstruction.DeleteObservation(elements[i].image_id,
                                     elements[i].point2D_idx);
  }
  Eigen::Vector3d viewing_sum = Eigen::Vector3d::Zero();
  for (size_t i = 0; i < 2; ++i) {
    const Rigid3d world_from_cam =
        Inverse(reconstruction.Image(elements[i].image_id).CamFromWorld());
    viewing_sum += world_from_cam.rotation() * Eigen::Vector3d::UnitZ();
  }
  const Eigen::Vector3d xyz_behind = -1e3 * viewing_sum;
  reconstruction.Point3D(point3D_id).xyz = xyz_behind;
  for (size_t i = 0; i < 2; ++i) {
    const Rigid3d cam_from_world =
        reconstruction.Image(elements[i].image_id).CamFromWorld();
    ASSERT_LT((cam_from_world * xyz_behind).z(), 0.0);
  }

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  {
    Reconstruction copy = reconstruction;
    BundleAdjustmentOptions options;
    options.arael->min_diagonal = 0;
    options.report_path = (CreateTestDir() / "ba_report.jsonl").string();
    const auto summary = SolveArael(options, config, copy);
    EXPECT_EQ(summary->termination_type,
              BundleAdjustmentTerminationType::FAILURE);
    std::ifstream file(options.report_path);
    std::string line;
    ASSERT_TRUE(std::getline(file, line));
    EXPECT_NE(line.find("\"termination\": \"failed: "), std::string::npos);
    EXPECT_NE(line.find("Hessian diagonal"), std::string::npos);
  }

  const auto summary =
      SolveArael(BundleAdjustmentOptions(), config, reconstruction);
  EXPECT_EQ(summary->termination_type,
            BundleAdjustmentTerminationType::CONVERGENCE);
  EXPECT_TRUE(std::isfinite(GetAraelSummary(summary.get()).final_cost));
  EXPECT_EQ(reconstruction.Point3D(point3D_id).xyz, xyz_behind);
}

// The f32 tests need the single-precision model in the build.
#define COLMAP_SKIP_WITHOUT_ARAEL_F32()                                     \
  if (!AraelF32Available()) {                                               \
    GTEST_SKIP() << "this build has no single-precision model (ARAEL_F32)"; \
  }

// Without the single-precision model in the build, asking for it is an
// error of the configuration, as a GPU runtime that is not compiled in.
TEST(AraelBundleAdjuster, F32ModelNeedsItsBuildOption) {
  if (AraelF32Available()) {
    GTEST_SKIP() << "this build has the single-precision model";
  }
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = CancellationReconstruction(&config);
  BundleAdjustmentOptions options;
  options.arael->precision = AraelPrecision::F32;
  try {
    SolveArael(options, config, reconstruction);
    ADD_FAILURE() << "the solve did not throw";
  } catch (const std::invalid_argument& error) {
    const std::string what = error.what();
    EXPECT_NE(what.find("not available"), std::string::npos) << what;
    EXPECT_NE(what.find("ARAEL_F32"), std::string::npos) << what;
  }
}

// A solve of the f32 model with the given options, or nothing when this
// build lacks the GPU's runtime (ARAEL_GPU).
std::shared_ptr<BundleAdjustmentSummary> SolveAraelF32(
    BundleAdjustmentOptions options,
    const AraelGpu gpu,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction) {
  options.arael->precision = AraelPrecision::F32;
  options.arael->gpu = gpu;
  try {
    return SolveArael(options, config, reconstruction);
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("not available"),
              std::string::npos)
        << error.what();
    return nullptr;
  }
}

// The f32 model (AraelPrecision::F32) reaches the f64 model's result: on the
// host, on arael's CPU device and on the machine's preferred GPU, each where
// the build has the runtime. With the gauge free the two results differ by a
// similarity and are compared after alignment; with the gauge held the points
// are compared as they are.
TEST(AraelBundleAdjuster, F32ModelReachesTheF64Result) {
  COLMAP_SKIP_WITHOUT_ARAEL_F32();
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = CancellationReconstruction(&config);
  for (const bool held_gauge : {false, true}) {
    SCOPED_TRACE(held_gauge ? "gauge held" : "gauge free");
    const BundleAdjustmentOptions options =
        held_gauge ? HeldGaugeOptions() : BundleAdjustmentOptions();
    Reconstruction in_f64 = reconstruction;
    const auto f64_summary = SolveArael(options, config, in_f64);
    const AraelBundleAdjustmentSummary& f64 =
        GetAraelSummary(f64_summary.get());
    ASSERT_EQ(f64_summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);

    bool solved_on_host = false;
    for (const AraelGpu gpu : {AraelGpu::NONE, AraelGpu::CPU, AraelGpu::AUTO}) {
      std::ostringstream name;
      name << gpu;
      SCOPED_TRACE(name.str());
      Reconstruction in_f32 = reconstruction;
      const auto summary = SolveAraelF32(options, gpu, config, in_f32);
      if (summary == nullptr) {
        continue;
      }
      solved_on_host = solved_on_host || gpu == AraelGpu::NONE;
      const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
      EXPECT_TRUE(summary->IsSolutionUsable());
      EXPECT_EQ(s.num_iterations,
                s.num_accepted_iterations + s.num_factorization_failures +
                    s.num_rejected_steps);
      EXPECT_LT(s.final_cost, s.initial_cost);
      EXPECT_NEAR(s.initial_cost, f64.initial_cost, 1e-5 * f64.initial_cost);
      EXPECT_NEAR(s.final_cost, f64.final_cost, 1e-4 * f64.final_cost);
      EXPECT_THAT(in_f64,
                  ReconstructionNear(in_f32,
                                     /*max_rotation_error_deg=*/1e-2,
                                     /*max_proj_center_error=*/1e-3,
                                     /*max_scale_error=*/std::nullopt,
                                     /*num_obs_tolerance=*/0.0));
      if (held_gauge) {
        for (const auto& [point3D_id, point3D] : in_f64.Points3D()) {
          EXPECT_LT((in_f32.Point3D(point3D_id).xyz - point3D.xyz).norm(),
                    1e-3);
        }
      }
    }
    EXPECT_TRUE(solved_on_host);
  }
}

// The f32 model keeps its poses and points in f64: a scene ten thousand
// times its size from the origin, where f32 coordinates are off by many
// pixels, starts and ends at the f64 model's costs.
TEST(AraelBundleAdjuster, F32ModelFarFromTheOrigin) {
  COLMAP_SKIP_WITHOUT_ARAEL_F32();
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = CancellationReconstruction(&config);
  reconstruction.Normalize();
  const double extent =
      reconstruction.ComputeBoundingBox(0.1, 0.9, /*use_images=*/true)
          .diagonal()
          .norm();
  reconstruction.Transform(Sim3d(1.0,
                                 Eigen::Quaterniond::Identity(),
                                 Eigen::Vector3d(1e4 * extent, 0, 0)));
  Reconstruction in_f64 = reconstruction;
  const auto f64_summary =
      SolveArael(BundleAdjustmentOptions(), config, in_f64);
  const AraelBundleAdjustmentSummary& f64 = GetAraelSummary(f64_summary.get());
  for (const AraelGpu gpu : {AraelGpu::NONE, AraelGpu::CPU, AraelGpu::AUTO}) {
    std::ostringstream name;
    name << gpu;
    SCOPED_TRACE(name.str());
    Reconstruction in_f32 = reconstruction;
    const auto summary =
        SolveAraelF32(BundleAdjustmentOptions(), gpu, config, in_f32);
    if (summary == nullptr) {
      continue;
    }
    const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
    EXPECT_TRUE(summary->IsSolutionUsable());
    EXPECT_EQ(s.precision, AraelPrecision::F32);
    EXPECT_NEAR(s.initial_cost, f64.initial_cost, 1e-5 * f64.initial_cost);
    EXPECT_NEAR(s.final_cost, f64.final_cost, 1e-4 * f64.final_cost);
  }
}

// precision AUTO, the default: f32 on a GPU, f64 on the host and where the
// options ask for an f64 solve or a route that leaves the GPU unused.
TEST(AraelBundleAdjuster, AutoPrecisionFollowsTheOptions) {
  AraelBundleAdjustmentOptions options;
  ASSERT_EQ(options.precision, AraelPrecision::AUTO);
  ASSERT_EQ(options.gpu, AraelGpu::NONE);
  EXPECT_EQ(ResolveAraelPrecision(options), AraelPrecision::F64);

  const AraelPrecision on_gpu =
      AraelF32Available() ? AraelPrecision::F32 : AraelPrecision::F64;
  for (const AraelGpu gpu :
       {AraelGpu::CUDA, AraelGpu::HIP, AraelGpu::METAL, AraelGpu::CPU}) {
    SCOPED_TRACE(gpu);
    options.gpu = gpu;
    EXPECT_EQ(ResolveAraelPrecision(options), on_gpu);
  }
  options.gpu = AraelGpu::AUTO;
  EXPECT_EQ(ResolveAraelPrecision(options),
            AraelHasAutoGpu() ? on_gpu : AraelPrecision::F64);

  options.gpu = AraelGpu::CUDA;
  AraelBundleAdjustmentOptions f64 = options;
  f64.mixed_precision = true;
  EXPECT_EQ(ResolveAraelPrecision(f64), AraelPrecision::F64);
  f64 = options;
  f64.envelope = AraelRouteMode::ALWAYS;
  EXPECT_EQ(ResolveAraelPrecision(f64), AraelPrecision::F64);
  f64 = options;
  f64.block_supernodal = AraelRouteMode::NEVER;
  EXPECT_EQ(ResolveAraelPrecision(f64), AraelPrecision::F64);
  f64 = options;
  f64.schur_solve = AraelSchurSolve::ITERATIVE_IMPLICIT;
  EXPECT_EQ(ResolveAraelPrecision(f64), AraelPrecision::F64);

  // A precision by name is kept, on the host and on a GPU.
  for (const AraelPrecision precision :
       {AraelPrecision::F64, AraelPrecision::F32}) {
    options.precision = precision;
    for (const AraelGpu gpu : {AraelGpu::NONE, AraelGpu::CUDA}) {
      options.gpu = gpu;
      EXPECT_EQ(ResolveAraelPrecision(options), precision);
    }
  }
}

// AUTO solves a scene far from the origin in f64 on a GPU too, and reaches
// the host's result there. The scene's place is judged by its own size.
TEST(AraelBundleAdjuster, AutoPrecisionFarFromTheOrigin) {
  COLMAP_SKIP_WITHOUT_ARAEL_F32();
  BundleAdjustmentConfig config;
  Reconstruction centred = CancellationReconstruction(&config);
  centred.Normalize();
  const double extent =
      centred.ComputeBoundingBox(0.1, 0.9, /*use_images=*/true)
          .diagonal()
          .norm();
  BundleAdjustmentOptions options;
  options.arael->gpu = AraelGpu::CPU;

  const auto placed = [&](const double scale, const double extents) {
    Reconstruction reconstruction = centred;
    reconstruction.Transform(
        Sim3d(scale,
              Eigen::Quaterniond::Identity(),
              Eigen::Vector3d(scale * extents * extent, 0, 0)));
    return reconstruction;
  };
  for (const double scale : {1e-3, 1.0, 1e3}) {
    SCOPED_TRACE(scale);
    EXPECT_EQ(ResolveAraelPrecision(*options.arael, placed(scale, 0)),
              AraelPrecision::F32);
    EXPECT_EQ(ResolveAraelPrecision(*options.arael, placed(scale, 5)),
              AraelPrecision::F32);
    EXPECT_EQ(ResolveAraelPrecision(*options.arael, placed(scale, 20)),
              AraelPrecision::F64);
  }
  BundleAdjustmentOptions f32 = options;
  f32.arael->precision = AraelPrecision::F32;
  EXPECT_EQ(ResolveAraelPrecision(*f32.arael, placed(1.0, 1e4)),
            AraelPrecision::F32);

  for (const double extents : {0.0, 1e4}) {
    SCOPED_TRACE(extents);
    Reconstruction on_host = placed(1.0, extents);
    Reconstruction on_gpu = on_host;
    const auto host_summary =
        SolveArael(BundleAdjustmentOptions(), config, on_host);
    const auto& host = GetAraelSummary(host_summary.get());
    EXPECT_EQ(host.precision, AraelPrecision::F64);
    std::shared_ptr<BundleAdjustmentSummary> summary;
    try {
      summary = SolveArael(options, config, on_gpu);
    } catch (const std::invalid_argument&) {
      GTEST_SKIP() << "this build has no CPU device (ARAEL_GPU=cpu)";
    }
    const auto& gpu = GetAraelSummary(summary.get());
    const bool far = extents > 0;
    EXPECT_TRUE(summary->IsSolutionUsable());
    EXPECT_EQ(gpu.precision, far ? AraelPrecision::F64 : AraelPrecision::F32);
    EXPECT_NE(gpu.JsonRecord().find(far ? "\"precision\": \"f64\""
                                        : "\"precision\": \"f32\""),
              std::string::npos);
    EXPECT_NE(
        gpu.BriefReport().find(far ? "Precision : f64" : "Precision : f32"),
        std::string::npos);
    EXPECT_NEAR(gpu.final_cost, host.final_cost, 1e-4 * host.final_cost);
  }
}

// A setting a solve ran with, from its saved case.
double SavedSetting(BundleAdjustmentOptions options,
                    const std::string& name,
                    const std::string& setting) {
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = CancellationReconstruction(&config);
  const std::filesystem::path dir = CreateTestDir() / name;
  options.arael->save_dir = dir.string();
  options.arael->save_min_failures = 0;
  SolveArael(options, config, reconstruction);
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.path().filename().string().find(".solve.json") ==
        std::string::npos) {
      continue;
    }
    std::ifstream file(entry.path());
    const std::string text((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
    const std::string key = "\"" + setting + "\": ";
    const size_t at = text.find(key);
    if (at != std::string::npos) {
      return std::stod(text.substr(at + key.size()));
    }
  }
  ADD_FAILURE() << "no saved settings with a " << setting << " in " << dir;
  return -1.0;
}

// With a free gauge the f64 model runs on the Ceres backend's damping
// floor and the f32 model on its preset's, the f32 epsilon, or on a higher
// one with conjugate gradients. A floor given by option is kept, and with a
// held gauge the f32 model keeps its preset's floor.
TEST(AraelBundleAdjuster, F32ModelFreeGaugeFloor) {
  COLMAP_SKIP_WITHOUT_ARAEL_F32();
  BundleAdjustmentOptions options;
  ASSERT_EQ(options.arael->gauge, AraelGauge::FREE);
  EXPECT_NEAR(SavedSetting(options, "f64", "lambda_floor"), 1e-8, 1e-12);
  options.arael->precision = AraelPrecision::F32;
  EXPECT_NEAR(SavedSetting(options, "f32", "lambda_floor"),
              std::numeric_limits<float>::epsilon(),
              1e-12);
  options.arael->schur_solve = AraelSchurSolve::ITERATIVE;
  EXPECT_NEAR(
      SavedSetting(options, "f32_iterative", "lambda_floor"), 1e-5, 1e-9);
  options.arael->schur_solve = AraelSchurSolve::FACTORIZE;
  options.arael->lambda_floor = 1e-6;
  EXPECT_NEAR(SavedSetting(options, "f32_given", "lambda_floor"), 1e-6, 1e-10);
  BundleAdjustmentOptions held = HeldGaugeOptions();
  held.arael->precision = AraelPrecision::F32;
  EXPECT_NEAR(SavedSetting(held, "f32_held", "lambda_floor"),
              std::numeric_limits<float>::epsilon(),
              1e-12);
}

// On a GPU the f32 model has the same damping start and floors as on the
// host.
TEST(AraelBundleAdjuster, F32ModelFreeGaugeFloorOnAGpu) {
  COLMAP_SKIP_WITHOUT_ARAEL_F32();
  BundleAdjustmentOptions options;
  ASSERT_EQ(options.arael->gauge, AraelGauge::FREE);
  options.arael->gpu = AraelGpu::CPU;
  options.arael->precision = AraelPrecision::F64;
  try {
    EXPECT_NEAR(SavedSetting(options, "gpu_f64", "lambda_floor"), 1e-8, 1e-12);
  } catch (const std::invalid_argument&) {
    GTEST_SKIP() << "this build has no CPU device (ARAEL_GPU=cpu)";
  }
  options.arael->precision = AraelPrecision::F32;
  EXPECT_NEAR(SavedSetting(options, "gpu_f32", "lambda_floor"),
              std::numeric_limits<float>::epsilon(),
              1e-12);
  EXPECT_NEAR(
      SavedSetting(options, "gpu_f32_start", "initial_lambda"), 1e-5, 1e-9);
  options.arael->schur_solve = AraelSchurSolve::ITERATIVE;
  EXPECT_NEAR(
      SavedSetting(options, "gpu_f32_iterative", "lambda_floor"), 1e-5, 1e-9);
  options.arael->schur_solve = AraelSchurSolve::FACTORIZE;
  options.arael->lambda_floor = 1e-6;
  EXPECT_NEAR(
      SavedSetting(options, "gpu_f32_given", "lambda_floor"), 1e-6, 1e-10);
}

// With a free gauge the f32 model starts from a damping of 1e-5 where its
// preset's is lower. A higher preset's start and one given by option are
// kept, as are the starts of the f64 model and of a held gauge.
TEST(AraelBundleAdjuster, F32ModelInitialDamping) {
  COLMAP_SKIP_WITHOUT_ARAEL_F32();
  BundleAdjustmentOptions options;
  ASSERT_EQ(options.arael->gauge, AraelGauge::FREE);
  EXPECT_NEAR(SavedSetting(options, "f64", "initial_lambda"), 1e-8, 1e-12);
  options.arael->precision = AraelPrecision::F32;
  EXPECT_NEAR(SavedSetting(options, "f32", "initial_lambda"), 1e-5, 1e-9);
  options.arael->preset = AraelBundleAdjustmentPreset::DEFAULTS;
  EXPECT_NEAR(
      SavedSetting(options, "f32_preset", "initial_lambda"), 1e-4, 1e-8);
  options.arael->initial_lambda = 1e-6;
  EXPECT_NEAR(
      SavedSetting(options, "f32_given", "initial_lambda"), 1e-6, 1e-10);
  BundleAdjustmentOptions held = HeldGaugeOptions();
  held.arael->precision = AraelPrecision::F32;
  EXPECT_NEAR(SavedSetting(held, "f32_held", "initial_lambda"), 1e-8, 1e-12);
}

// The f32 model projects through the camera models as the f64 model does:
// the two start from the same cost and end at the same cost.
TEST(AraelBundleAdjuster, F32ModelCameraModels) {
  COLMAP_SKIP_WITHOUT_ARAEL_F32();
  for (const CameraModelId model_id : {CameraModelId::kSimplePinhole,
                                       CameraModelId::kPinhole,
                                       CameraModelId::kSimpleRadial,
                                       CameraModelId::kRadial,
                                       CameraModelId::kOpenCV,
                                       CameraModelId::kOpenCVFisheye}) {
    SCOPED_TRACE(CameraModelIdToName(model_id));
    SetPRNGSeed(0);
    Reconstruction reconstruction;
    SyntheticDatasetOptions synthetic_dataset_options;
    synthetic_dataset_options.num_rigs = 3;
    synthetic_dataset_options.num_cameras_per_rig = 1;
    synthetic_dataset_options.num_frames_per_rig = 2;
    synthetic_dataset_options.num_points3D = 100;
    synthetic_dataset_options.camera_model_id = model_id;
    synthetic_dataset_options.camera_params =
        CameraModelInitializeParams(model_id,
                                    /*focal_length=*/1000,
                                    synthetic_dataset_options.camera_width,
                                    synthetic_dataset_options.camera_height);
    SynthesizeDataset(synthetic_dataset_options, &reconstruction);
    SyntheticNoiseOptions synthetic_noise_options;
    synthetic_noise_options.point2D_stddev = 1.0;
    SynthesizeNoise(synthetic_noise_options, &reconstruction);

    BundleAdjustmentConfig config;
    for (const image_t image_id : reconstruction.RegImageIds()) {
      config.AddImage(image_id);
    }

    Reconstruction in_f64 = reconstruction;
    const auto f64_summary = SolveArael(HeldGaugeOptions(), config, in_f64);
    const AraelBundleAdjustmentSummary& f64 =
        GetAraelSummary(f64_summary.get());
    ASSERT_TRUE(f64_summary->IsSolutionUsable());

    BundleAdjustmentOptions options = HeldGaugeOptions();
    options.arael->precision = AraelPrecision::F32;
    Reconstruction in_f32 = reconstruction;
    const auto f32_summary = SolveArael(options, config, in_f32);
    const AraelBundleAdjustmentSummary& f32 =
        GetAraelSummary(f32_summary.get());
    EXPECT_TRUE(f32_summary->IsSolutionUsable());
    EXPECT_NEAR(f32.initial_cost, f64.initial_cost, 1e-5 * f64.initial_cost);
    EXPECT_NEAR(f32.final_cost, f64.final_cost, 1e-4 * f64.final_cost);
  }
}

// The f32 model with position priors, single cameras and rigs: it reaches
// the f64 model's result.
TEST(AraelBundleAdjuster, F32ModelPosePriors) {
  COLMAP_SKIP_WITHOUT_ARAEL_F32();
  for (const PriorCase& c : PriorCases()) {
    SCOPED_TRACE(c.name);
    PriorProblem problem = MakePriorProblem(c);
    BundleAdjustmentOptions options = problem.options;
    options.backend = BundleAdjustmentBackend::ARAEL;

    const auto solve = [&](const AraelPrecision precision,
                           Reconstruction* reconstruction) {
      options.arael->precision = precision;
      return CreateDefaultAraelBundleAdjuster(
                 options, problem.config, *reconstruction, problem.priors)
          ->Solve();
    };
    Reconstruction in_f64 = problem.reconstruction;
    const auto f64_summary = solve(AraelPrecision::F64, &in_f64);
    ASSERT_TRUE(f64_summary->IsSolutionUsable());
    Reconstruction in_f32 = problem.reconstruction;
    const auto f32_summary = solve(AraelPrecision::F32, &in_f32);
    EXPECT_TRUE(f32_summary->IsSolutionUsable());
    const double f64_final = GetAraelSummary(f64_summary.get()).final_cost;
    EXPECT_NEAR(GetAraelSummary(f32_summary.get()).final_cost,
                f64_final,
                1e-3 * f64_final);
    EXPECT_THAT(in_f64,
                ReconstructionNear(in_f32,
                                   /*max_rotation_error_deg=*/5e-2,
                                   /*max_proj_center_error=*/5e-2,
                                   /*max_scale_error=*/std::nullopt,
                                   /*num_obs_tolerance=*/0.0));
  }
}

}  // namespace
}  // namespace colmap
