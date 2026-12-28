// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/incremental_pipeline.h"

#include "colmap/estimators/bundle_adjustment_arael.h"
#include "colmap/estimators/bundle_adjustment_caspar.h"
#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/geometry/rigid3_matchers.h"
#include "colmap/scene/database.h"
#include "colmap/scene/database_sqlite.h"
#include "colmap/scene/reconstruction_matchers.h"
#include "colmap/scene/synthetic.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/file.h"
#include "colmap/util/logging.h"
#include "colmap/util/testing.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(IncrementalPipeline, WithoutNoise) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.camera_has_prior_focal_length = false;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  IncrementalPipeline mapper(std::make_shared<IncrementalPipelineOptions>(),
                             database,
                             reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 1);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction_manager->Get(0),
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-4));
}

// The images of the initial pair's frames have no files, so that the images
// registered after them color every 3D point.
TEST(IncrementalPipeline, ExtractColors) {
  const auto test_dir = CreateTestDir();
  auto database = Database::Open(test_dir / "database.db");
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 6;
  synthetic_dataset_options.num_points3D = 50;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  const auto image_path = test_dir / "images";
  std::vector<image_t> init_image_ids;
  std::map<image_t, Eigen::Vector3ub> image_colors;
  for (const frame_t frame_id : gt_reconstruction.RegFrameIds()) {
    const Frame& frame = gt_reconstruction.Frame(frame_id);
    if (init_image_ids.size() < 2) {
      init_image_ids.push_back((*frame.ImageIds().begin()).id);
      continue;
    }
    for (const data_t& data_id : frame.ImageIds()) {
      const Image& image = gt_reconstruction.Image(data_id.id);
      const Camera& camera = *image.CameraPtr();
      const BitmapColor<uint8_t> color(10 * (image_colors.size() + 1), 7, 9);
      Bitmap bitmap(camera.width, camera.height, /*as_rgb=*/true);
      bitmap.Fill(color);
      const auto path = image_path / image.Name();
      CreateDirIfNotExists(path.parent_path(), /*recursive=*/true);
      ASSERT_TRUE(bitmap.Write(path));
      image_colors.emplace(data_id.id,
                           Eigen::Vector3ub(color.r, color.g, color.b));
    }
  }

  // With a single thread the images are not read in the background.
  for (const int num_threads : {1, 4}) {
    SCOPED_TRACE(num_threads);
    auto options = std::make_shared<IncrementalPipelineOptions>();
    options->image_path = image_path;
    options->num_threads = num_threads;
    options->init_image_id1 = init_image_ids[0];
    options->init_image_id2 = init_image_ids[1];
    auto reconstruction_manager = std::make_shared<ReconstructionManager>();
    IncrementalPipeline mapper(options, database, reconstruction_manager);
    mapper.Run();

    ASSERT_EQ(reconstruction_manager->Size(), 1);
    const Reconstruction& reconstruction = *reconstruction_manager->Get(0);
    EXPECT_EQ(reconstruction.NumRegImages(), gt_reconstruction.NumRegImages());
    EXPECT_GT(reconstruction.NumPoints3D(), 0);
    for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
      bool from_track = false;
      for (const TrackElement& track_el : point3D.track.Elements()) {
        const auto it = image_colors.find(track_el.image_id);
        from_track |= it != image_colors.end() && it->second == point3D.color;
      }
      EXPECT_TRUE(from_track) << point3D.color.cast<int>().transpose();
    }
  }
}

TEST(IncrementalPipeline, WithoutNoiseSphericalCameras) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 5;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.camera_model_id =
      EquirectangularCameraModel::model_id;
  synthetic_dataset_options.camera_width = 1000;
  synthetic_dataset_options.camera_height = 500;
  synthetic_dataset_options.camera_params = {1000, 500};
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  IncrementalPipeline mapper(std::make_shared<IncrementalPipelineOptions>(),
                             database,
                             reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 1);
  const Reconstruction& reconstruction = *reconstruction_manager->Get(0);
  EXPECT_EQ(reconstruction.NumRegImages(), gt_reconstruction.NumImages());
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-4));
}

TEST(IncrementalPipeline, WithoutNoiseAndWithNonTrivialFrames) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.camera_has_prior_focal_length = false;
  synthetic_dataset_options.sensor_from_rig_translation_stddev = 0.05;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 30;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  for (const bool refine_sensor_from_rig : {true, false}) {
    auto reconstruction_manager = std::make_shared<ReconstructionManager>();
    auto options = std::make_shared<IncrementalPipelineOptions>();
    options->ba_refine_sensor_from_rig = refine_sensor_from_rig;
    IncrementalPipeline mapper(options, database, reconstruction_manager);
    mapper.Run();

    ASSERT_EQ(reconstruction_manager->Size(), 1);
    EXPECT_THAT(gt_reconstruction,
                ReconstructionNear(
                    *reconstruction_manager->Get(0),
                    /*max_rotation_error_deg=*/1e-2,
                    /*max_proj_center_error=*/1e-3,
                    /*max_scale_error=*/refine_sensor_from_rig ? 1e-2 : 1e-4));
  }
}

TEST(IncrementalPipeline, UnknownSensorFromRigExitsGracefully) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 3;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.camera_has_prior_focal_length = false;
  synthetic_dataset_options.sensor_from_rig_translation_stddev = 0.05;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 30;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  // Set one of the sensor from rig to unknown.
  auto rig = database->ReadAllRigs()[0];
  rig.NonRefSensors().begin()->second.reset();
  database->UpdateRig(rig);

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  auto options = std::make_shared<IncrementalPipelineOptions>();
  IncrementalPipeline mapper(options, database, reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 0);
}

TEST(IncrementalPipeline, WithNonTrivialFramesAndConstantRigsAndCameras) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.camera_has_prior_focal_length = false;
  synthetic_dataset_options.sensor_from_rig_translation_stddev = 0.05;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 30;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  constexpr int kConstantRigId = 1;
  constexpr int kConstantCameraId = 1;

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  auto options = std::make_shared<IncrementalPipelineOptions>();
  options->constant_rigs.insert(kConstantRigId);
  options->constant_cameras.insert(kConstantCameraId);
  IncrementalPipeline mapper(options, database, reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 1);
  auto& reconstruction = *reconstruction_manager->Get(0);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-3));

  for (const auto& [sensor_id, sensor_from_rig] :
       reconstruction.Rig(kConstantRigId).NonRefSensors()) {
    EXPECT_THAT(
        sensor_from_rig.value(),
        Rigid3dNear(
            gt_reconstruction.Rig(kConstantRigId).SensorFromRig(sensor_id),
            /*rtol=*/1e-4,
            /*ttol=*/1e-4));
  }
  EXPECT_EQ(reconstruction.Camera(kConstantCameraId).params,
            gt_reconstruction.Camera(kConstantCameraId).params);
}

TEST(IncrementalPipeline, WithoutNoiseAndWithPanoramicNonTrivialFrames) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 3;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.camera_has_prior_focal_length = false;
  synthetic_dataset_options.sensor_from_rig_translation_stddev = 0;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 30;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  for (const bool refine_sensor_from_rig : {true, false}) {
    auto reconstruction_manager = std::make_shared<ReconstructionManager>();
    auto options = std::make_shared<IncrementalPipelineOptions>();
    options->ba_refine_sensor_from_rig = refine_sensor_from_rig;
    IncrementalPipeline mapper(options, database, reconstruction_manager);
    mapper.Run();

    ASSERT_EQ(reconstruction_manager->Size(), 1);
    EXPECT_THAT(gt_reconstruction,
                ReconstructionNear(*reconstruction_manager->Get(0),
                                   /*max_rotation_error_deg=*/1e-2,
                                   /*max_proj_center_error=*/1e-3));
  }
}

TEST(IncrementalPipeline, WithPriorFocalLength) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.camera_has_prior_focal_length = true;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  IncrementalPipeline mapper(std::make_shared<IncrementalPipelineOptions>(),
                             database,
                             reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 1);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction_manager->Get(0),
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-4));
}

TEST(IncrementalPipeline, WithNoise) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  SynthesizeNoise(synthetic_noise_options, &gt_reconstruction, database.get());

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  IncrementalPipeline mapper(std::make_shared<IncrementalPipelineOptions>(),
                             database,
                             reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 1);
  auto reconstruction = reconstruction_manager->Get(0);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction,
                                 /*max_rotation_error_deg=*/1e-1,
                                 /*max_proj_center_error=*/1e-1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.02));

  // After the pipeline runs, point3D.error must be in pixel units, i.e.
  // equal to what UpdatePoint3DErrors would recompute.
  ASSERT_GT(reconstruction->NumPoints3D(), 0u);
  const double mean_after_run = reconstruction->ComputeMeanReprojectionError();
  reconstruction->UpdatePoint3DErrors();
  EXPECT_DOUBLE_EQ(mean_after_run,
                   reconstruction->ComputeMeanReprojectionError());
}

TEST(IncrementalPipeline, IgnoreRedundantPoints3D) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 50;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  auto options = std::make_shared<IncrementalPipelineOptions>();
  options->mapper.ba_global_ignore_redundant_points3D = true;
  options->mapper.ba_global_ignore_redundant_points3D_min_coverage_gain = 0.5;
  IncrementalPipeline mapper(options, database, reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 1);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction_manager->Get(0),
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-4));
}

TEST(IncrementalPipeline, StructureLessRegistrationOnly) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 50;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  auto options = std::make_shared<IncrementalPipelineOptions>();
  options->structure_less_registration_only = true;
  IncrementalPipeline mapper(options, database, reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 1);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction_manager->Get(0),
                                 /*max_rotation_error_deg=*/1e-3,
                                 /*max_proj_center_error=*/1e-4));
}

TEST(IncrementalPipeline, MultiReconstruction) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction1;
  Reconstruction gt_reconstruction2;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 50;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction1, database.get());
  synthetic_dataset_options.num_frames_per_rig = 4;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction2, database.get());

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  auto mapper_options = std::make_shared<IncrementalPipelineOptions>();
  mapper_options->min_model_size = 4;
  IncrementalPipeline mapper(mapper_options, database, reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 2);
  Reconstruction* computed_reconstruction1 = nullptr;
  Reconstruction* computed_reconstruction2 = nullptr;
  if (reconstruction_manager->Get(0)->NumRegImages() == 5) {
    computed_reconstruction1 = reconstruction_manager->Get(0).get();
    computed_reconstruction2 = reconstruction_manager->Get(1).get();
  } else {
    computed_reconstruction1 = reconstruction_manager->Get(1).get();
    computed_reconstruction2 = reconstruction_manager->Get(0).get();
  }
  EXPECT_THAT(gt_reconstruction1,
              ReconstructionNear(*computed_reconstruction1,
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-4));
  EXPECT_THAT(gt_reconstruction2,
              ReconstructionNear(*computed_reconstruction2,
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-4));
}

TEST(IncrementalPipeline, FixExistingFrames) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.camera_has_prior_focal_length = false;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  auto options = std::make_shared<IncrementalPipelineOptions>();
  for (const bool fix_existing_frames : {false, true}) {
    if (fix_existing_frames) {
      ASSERT_EQ(reconstruction_manager->Size(), 1);
      Reconstruction& reconstruction = *reconstruction_manager->Get(0);
      // De-register a frame that expect to be re-registered in the second run.
      reconstruction.DeRegisterFrame(1);
      // Clear all the observations of one image but keep it registered. We do
      // not expect fixed images to be filtered (due to insufficient
      // observations).
      Image& image2 = reconstruction.Image(2);
      for (point2D_t point2D_idx = 0; point2D_idx < image2.NumPoints2D();
           ++point2D_idx) {
        if (image2.Point2D(point2D_idx).HasPoint3D()) {
          reconstruction.DeleteObservation(image2.ImageId(), point2D_idx);
        }
      }
    }
    options->fix_existing_frames = fix_existing_frames;
    IncrementalPipeline mapper(options, database, reconstruction_manager);
    mapper.Run();

    ASSERT_EQ(reconstruction_manager->Size(), 1);
    EXPECT_THAT(gt_reconstruction,
                ReconstructionNear(*reconstruction_manager->Get(0),
                                   /*max_rotation_error_deg=*/1e-2,
                                   /*max_proj_center_error=*/1e-4));
  }
}

TEST(IncrementalPipeline, ChainedMatches) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.match_config =
      SyntheticDatasetOptions::MatchConfig::CHAINED;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  auto options = std::make_shared<IncrementalPipelineOptions>();
  options->num_threads = 1;
  IncrementalPipeline mapper(options, database, reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 1);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction_manager->Get(0),
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-4));
}

TEST(IncrementalPipeline, PriorBasedSfMWithoutNoise) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 10;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.prior_position = true;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.prior_position_stddev = 0.0;
  SynthesizeNoise(synthetic_noise_options, &gt_reconstruction, database.get());

  std::shared_ptr<IncrementalPipelineOptions> mapper_options =
      std::make_shared<IncrementalPipelineOptions>();
  mapper_options->use_prior_position = true;

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  IncrementalPipeline mapper(mapper_options, database, reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 1);

  // No noise on prior so do not align gt & computed (expected to be aligned
  // from PositionPriorBundleAdjustment)
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction_manager->Get(0),
                                 /*max_rotation_error_deg=*/1e-1,
                                 /*max_proj_center_error=*/1e-1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.02,
                                 /*align=*/false));
}

TEST(IncrementalPipeline, PriorBasedSfMWithoutNoiseAndWithNonTrivialFrames) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.camera_has_prior_focal_length = false;

  synthetic_dataset_options.prior_position = true;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  // Match the common rig setup where only the reference sensor has absolute
  // positions. Registering two frames then yields many images but only two
  // usable pose priors.
  FlatHashSet<sensor_t> ref_sensor_ids;
  for (const auto& [_, rig] : gt_reconstruction.Rigs()) {
    ref_sensor_ids.insert(rig.RefSensorId());
  }
  const std::vector<PosePrior> pose_priors = database->ReadAllPosePriors();
  database->ClearPosePriors();
  for (const PosePrior& pose_prior : pose_priors) {
    if (ref_sensor_ids.count(pose_prior.corr_data_id.sensor_id)) {
      database->WritePosePrior(pose_prior);
    }
  }

  std::shared_ptr<IncrementalPipelineOptions> mapper_options =
      std::make_shared<IncrementalPipelineOptions>();

  mapper_options->use_prior_position = true;
  mapper_options->use_robust_loss_on_prior_position = true;

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  IncrementalPipeline mapper(mapper_options, database, reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 1);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction_manager->Get(0),
                                 /*max_rotation_error_deg=*/1e-1,
                                 /*max_proj_center_error=*/1e-1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.02,
                                 /*align=*/false));
}

TEST(IncrementalPipeline, PriorBasedSfMPreservesWeightedOptimumAndRigFallback) {
  const auto database_path = CreateTestDir() / "database.db";
  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 6;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.prior_position = true;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  const rig_t rig_id = gt_reconstruction.Rigs().begin()->first;
  const sensor_t non_ref_sensor_id =
      gt_reconstruction.Rig(rig_id).NonRefSensors().begin()->first;
  const double db_rig_baseline = gt_reconstruction.Rig(rig_id)
                                     .SensorFromRig(non_ref_sensor_id)
                                     .translation()
                                     .norm();
  ASSERT_GT(db_rig_baseline, 0.0);

  // Scale the priors by 3x relative to the database rig baseline, and give
  // one prior a 5 cm shift with 1e-12 covariance vs. 1e-4 elsewhere, so that
  // the weighted optimum shifts the whole model. Post-BA unweighted RANSAC or
  // AlignReconstructionToOrigRigScales would either undo the tight prior or
  // rescale the model back by 1/3.
  const Sim3d metric_from_synth(
      3.0, Eigen::Quaterniond::Identity(), Eigen::Vector3d(5.0, -3.0, 1.0));
  const image_t anchor_image_id =
      gt_reconstruction.Frame(gt_reconstruction.RegFrameIds().back())
          .ImageIds()
          .begin()
          ->id;
  Eigen::Vector3d anchor_prior_position = Eigen::Vector3d::Zero();
  std::vector<PosePrior> pose_priors = database->ReadAllPosePriors();
  database->ClearPosePriors();
  for (PosePrior& prior : pose_priors) {
    prior.position = metric_from_synth * prior.position;
    if (prior.corr_data_id.id == anchor_image_id) {
      prior.position += Eigen::Vector3d(0.05, 0.0, 0.0);
      prior.position_covariance = 1e-12 * Eigen::Matrix3d::Identity();
      anchor_prior_position = prior.position;
    } else {
      prior.position_covariance = 1e-4 * Eigen::Matrix3d::Identity();
    }
    database->WritePosePrior(prior);
  }

  auto mapper_options = std::make_shared<IncrementalPipelineOptions>();
  mapper_options->use_prior_position = true;
  mapper_options->random_seed = 0;

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  IncrementalPipeline(mapper_options, database, reconstruction_manager).Run();

  ASSERT_EQ(reconstruction_manager->Size(), 1);
  const Reconstruction& metric_rec = *reconstruction_manager->Get(0);
  EXPECT_LT((metric_rec.Image(anchor_image_id).ProjectionCenter() -
             anchor_prior_position)
                .norm(),
            1e-3);
  EXPECT_NEAR(metric_rec.Rig(rig_id)
                  .SensorFromRig(non_ref_sensor_id)
                  .translation()
                  .norm(),
              3.0 * db_rig_baseline,
              2e-2);

  // When fewer than 3 priors exist, BA does not constrain metric scale, so
  // AlignReconstructionToOrigRigScales must still restore the database rig
  // baseline.
  database->ClearPosePriors();
  database->WritePosePrior(pose_priors.front());
  auto fallback_manager = std::make_shared<ReconstructionManager>();
  IncrementalPipeline(mapper_options, database, fallback_manager).Run();

  ASSERT_EQ(fallback_manager->Size(), 1);
  EXPECT_NEAR(fallback_manager->Get(0)
                  ->Rig(rig_id)
                  .SensorFromRig(non_ref_sensor_id)
                  .translation()
                  .norm(),
              db_rig_baseline,
              1e-4);
}

TEST(IncrementalPipeline, PriorBasedSfMWithNoise) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.prior_position = true;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.prior_position_stddev = 1.5;
  SynthesizeNoise(synthetic_noise_options, &gt_reconstruction, database.get());

  std::shared_ptr<IncrementalPipelineOptions> mapper_options =
      std::make_shared<IncrementalPipelineOptions>();

  mapper_options->use_prior_position = true;
  mapper_options->use_robust_loss_on_prior_position = true;

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  IncrementalPipeline mapper(mapper_options, database, reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 1);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction_manager->Get(0),
                                 /*max_rotation_error_deg=*/1e-1,
                                 /*max_proj_center_error=*/1e-1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.02));
}

TEST(IncrementalPipeline, GPSPriorBasedSfMWithNoise) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 10;
  synthetic_dataset_options.num_points3D = 100;

  synthetic_dataset_options.prior_position = true;
  synthetic_dataset_options.prior_position_coordinate_system =
      PosePrior::CoordinateSystem::WGS84;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.prior_position_stddev = 1.5;
  SynthesizeNoise(synthetic_noise_options, &gt_reconstruction, database.get());

  std::shared_ptr<IncrementalPipelineOptions> mapper_options =
      std::make_shared<IncrementalPipelineOptions>();

  mapper_options->use_prior_position = true;
  mapper_options->use_robust_loss_on_prior_position = true;

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  IncrementalPipeline mapper(mapper_options, database, reconstruction_manager);
  mapper.Run();

  ASSERT_EQ(reconstruction_manager->Size(), 1);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction_manager->Get(0),
                                 /*max_rotation_error_deg=*/1e-1,
                                 /*max_proj_center_error=*/1e-1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.02));
}

TEST(IncrementalPipeline, SfMWithRandomSeedStability) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.prior_position = false;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.1;
  SynthesizeNoise(synthetic_noise_options, &gt_reconstruction, database.get());

  auto run_mapper = [&](int num_threads, int random_seed) {
    auto mapper_options = std::make_shared<IncrementalPipelineOptions>();
    mapper_options->use_prior_position = false;
    mapper_options->num_threads = num_threads;
    mapper_options->random_seed = random_seed;
    auto reconstruction_manager = std::make_shared<ReconstructionManager>();
    IncrementalPipeline mapper(
        mapper_options, database, reconstruction_manager);
    mapper.Run();
    EXPECT_EQ(reconstruction_manager->Size(), 1);
    return reconstruction_manager;
  };

  constexpr int kRandomSeed = 42;

  auto reconstruction_manager0 =
      run_mapper(/*num_threads=*/1, /*random_seed=*/kRandomSeed);
  auto reconstruction_manager1 =
      run_mapper(/*num_threads=*/1, /*random_seed=*/kRandomSeed);
  EXPECT_THAT(*reconstruction_manager0->Get(0),
              ReconstructionEq(*reconstruction_manager1->Get(0)));
}

TEST(IncrementalPipeline, PriorBasedSfMWithRandomSeedStability) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.prior_position = true;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.1;
  synthetic_noise_options.prior_position_stddev = 0.1;
  SynthesizeNoise(synthetic_noise_options, &gt_reconstruction, database.get());

  auto run_mapper = [&](int num_threads, int random_seed) {
    auto mapper_options = std::make_shared<IncrementalPipelineOptions>();
    mapper_options->use_prior_position = true;
    mapper_options->num_threads = num_threads;
    mapper_options->random_seed = random_seed;
    auto reconstruction_manager = std::make_shared<ReconstructionManager>();
    IncrementalPipeline mapper(
        mapper_options, database, reconstruction_manager);
    mapper.Run();
    EXPECT_EQ(reconstruction_manager->Size(), 1);
    return reconstruction_manager;
  };

  constexpr int kRandomSeed = 42;

  auto reconstruction_manager0 =
      run_mapper(/*num_threads=*/1, /*random_seed=*/kRandomSeed);
  auto reconstruction_manager1 =
      run_mapper(/*num_threads=*/1, /*random_seed=*/kRandomSeed);
  EXPECT_THAT(*reconstruction_manager0->Get(0),
              ReconstructionEq(*reconstruction_manager1->Get(0)));
}

TEST(IncrementalPipelineOptions, DefaultPriorPositionLossScale) {
  const IncrementalPipelineOptions options;
  EXPECT_DOUBLE_EQ(options.prior_position_loss_scale,
                   std::sqrt(kChiSquare95ThreeDof));
  EXPECT_DOUBLE_EQ(
      options.GlobalBundleAdjustment().ceres->prior_position_loss_scale,
      std::sqrt(kChiSquare95ThreeDof));
  EXPECT_DOUBLE_EQ(CeresBundleAdjustmentOptions().prior_position_loss_scale,
                   std::sqrt(kChiSquare95ThreeDof));
}

TEST(IncrementalPipelineOptions, PriorOptionsForwardedToGlobalBA) {
  IncrementalPipelineOptions options;
  options.use_prior_position = true;
  options.prior_position_stddev = Eigen::Vector3d(0.5, 1.5, 2.5);
  options.overwrite_prior_position_covariance = true;
  options.use_robust_loss_on_prior_position = true;
  options.prior_position_loss_scale = 3.5;
  options.random_seed = 17;
  EXPECT_TRUE(options.Check());

  const BundleAdjustmentOptions global_ba = options.GlobalBundleAdjustment();
  EXPECT_TRUE(global_ba.pose_prior.use_position);
  EXPECT_EQ(global_ba.pose_prior.position_stddev,
            Eigen::Vector3d(0.5, 1.5, 2.5));
  EXPECT_TRUE(global_ba.pose_prior.overwrite_position_covariance);
  EXPECT_EQ(global_ba.pose_prior.position_alignment_ransac.random_seed, 17);
  EXPECT_EQ(global_ba.ceres->prior_position_loss_function_type,
            CeresLossFunctionType::CAUCHY);
  EXPECT_DOUBLE_EQ(global_ba.ceres->prior_position_loss_scale, 3.5);

  const BundleAdjustmentOptions local_ba = options.LocalBundleAdjustment();
  EXPECT_FALSE(local_ba.pose_prior.use_position);

  // The prior options are validated by the global bundle adjustment options.
  IncrementalPipelineOptions invalid_stddev = options;
  invalid_stddev.prior_position_stddev.x() = 0.0;
  EXPECT_FALSE(invalid_stddev.Check());
  IncrementalPipelineOptions invalid_loss_scale = options;
  invalid_loss_scale.prior_position_loss_scale = 0.0;
  EXPECT_FALSE(invalid_loss_scale.Check());
#ifdef CASPAR_ENABLED
  options.ba_global_backend = BundleAdjustmentBackend::CASPAR;
  EXPECT_FALSE(options.Check());
#endif
}

TEST(IncrementalPipelineOptions, DefaultSolverThresholds) {
  const IncrementalPipelineOptions options;
  const CeresBundleAdjustmentOptions defaults;
  for (const auto& ba_options :
       {options.LocalBundleAdjustment(), options.GlobalBundleAdjustment()}) {
    ASSERT_TRUE(ba_options.ceres);
    EXPECT_EQ(ba_options.ceres->min_num_images_gpu_solver,
              defaults.min_num_images_gpu_solver);
    EXPECT_EQ(ba_options.ceres->max_num_images_direct_dense_cpu_solver,
              defaults.max_num_images_direct_dense_cpu_solver);
    EXPECT_EQ(ba_options.ceres->max_num_images_direct_sparse_cpu_solver,
              defaults.max_num_images_direct_sparse_cpu_solver);
    EXPECT_EQ(ba_options.ceres->max_num_images_direct_dense_gpu_solver,
              defaults.max_num_images_direct_dense_gpu_solver);
    EXPECT_EQ(ba_options.ceres->max_num_images_direct_sparse_gpu_solver,
              defaults.max_num_images_direct_sparse_gpu_solver);
  }
}

TEST(IncrementalPipelineOptions, PropagatesSolverThresholds) {
  IncrementalPipelineOptions options;
  options.ba_min_num_images_gpu_solver = 7;
  options.ba_max_num_images_direct_dense_cpu_solver = 11;
  options.ba_max_num_images_direct_sparse_cpu_solver = 101;
  options.ba_max_num_images_direct_dense_gpu_solver = 23;
  options.ba_max_num_images_direct_sparse_gpu_solver = 1001;
  EXPECT_TRUE(options.Check());
  for (const auto& ba_options :
       {options.LocalBundleAdjustment(), options.GlobalBundleAdjustment()}) {
    ASSERT_TRUE(ba_options.ceres);
    EXPECT_EQ(ba_options.ceres->min_num_images_gpu_solver, 7);
    EXPECT_EQ(ba_options.ceres->max_num_images_direct_dense_cpu_solver, 11);
    EXPECT_EQ(ba_options.ceres->max_num_images_direct_sparse_cpu_solver, 101);
    EXPECT_EQ(ba_options.ceres->max_num_images_direct_dense_gpu_solver, 23);
    EXPECT_EQ(ba_options.ceres->max_num_images_direct_sparse_gpu_solver, 1001);
    ASSERT_TRUE(ba_options.caspar);
    EXPECT_EQ(ba_options.caspar->solver_iter_max,
              CasparBundleAdjustmentOptions().solver_iter_max);
  }
}

TEST(IncrementalPipelineOptions, CheckSolverThresholds) {
  IncrementalPipelineOptions options;
  options.ba_max_num_images_direct_dense_cpu_solver =
      options.ba_max_num_images_direct_sparse_cpu_solver;
  EXPECT_FALSE(options.Check());
  options.ba_max_num_images_direct_dense_cpu_solver = 50;
  EXPECT_TRUE(options.Check());
  options.ba_max_num_images_direct_dense_gpu_solver =
      options.ba_max_num_images_direct_sparse_gpu_solver;
  EXPECT_FALSE(options.Check());
}

TEST(IncrementalPipelineOptions, PropagatesExplicitMaxNumIterations) {
  // Explicitly set iteration bounds must be forwarded to both backends,
  // including values that coincide with the previous compiled-in defaults.
  IncrementalPipelineOptions options;
  options.ba_local_max_num_iterations = 25;
  options.ba_global_max_num_iterations = 50;

  const BundleAdjustmentOptions local_options = options.LocalBundleAdjustment();
  ASSERT_TRUE(local_options.ceres);
  EXPECT_EQ(local_options.ceres->solver_options.max_num_iterations, 25);
  ASSERT_TRUE(local_options.caspar);
  EXPECT_EQ(local_options.caspar->solver_iter_max, 25);
  ASSERT_TRUE(local_options.arael);
  EXPECT_EQ(local_options.arael->max_num_iterations, 25);

  const BundleAdjustmentOptions global_options =
      options.GlobalBundleAdjustment();
  ASSERT_TRUE(global_options.ceres);
  EXPECT_EQ(global_options.ceres->solver_options.max_num_iterations, 50);
  ASSERT_TRUE(global_options.caspar);
  EXPECT_EQ(global_options.caspar->solver_iter_max, 50);
  ASSERT_TRUE(global_options.arael);
  EXPECT_EQ(global_options.arael->max_num_iterations, 50);
}

TEST(IncrementalPipelineOptions, DefaultMaxNumIterationsUsesBackendDefaults) {
  // With the -1 sentinel default, each backend must keep its own default:
  // Ceres the previous 25/50 mapper defaults, Caspar its own tuned
  // solver_iter_max (see review discussion on #4382/PR #4527).
  const IncrementalPipelineOptions options;
  ASSERT_EQ(options.ba_local_max_num_iterations, -1);
  ASSERT_EQ(options.ba_global_max_num_iterations, -1);
  const int caspar_default = CasparBundleAdjustmentOptions().solver_iter_max;
  const int arael_default = AraelBundleAdjustmentOptions().max_num_iterations;

  const BundleAdjustmentOptions local_options = options.LocalBundleAdjustment();
  ASSERT_TRUE(local_options.ceres);
  EXPECT_EQ(local_options.ceres->solver_options.max_num_iterations, 25);
  ASSERT_TRUE(local_options.caspar);
  EXPECT_EQ(local_options.caspar->solver_iter_max, caspar_default);
  ASSERT_TRUE(local_options.arael);
  EXPECT_EQ(local_options.arael->max_num_iterations, arael_default);

  const BundleAdjustmentOptions global_options =
      options.GlobalBundleAdjustment();
  ASSERT_TRUE(global_options.ceres);
  EXPECT_EQ(global_options.ceres->solver_options.max_num_iterations, 50);
  ASSERT_TRUE(global_options.caspar);
  EXPECT_EQ(global_options.caspar->solver_iter_max, caspar_default);
  ASSERT_TRUE(global_options.arael);
  EXPECT_EQ(global_options.arael->max_num_iterations, arael_default);
}

TEST(IncrementalPipelineOptions, EffBaMaxNumIterations) {
  IncrementalPipelineOptions options;
  const int caspar_default = CasparBundleAdjustmentOptions().solver_iter_max;
  const int arael_default = AraelBundleAdjustmentOptions().max_num_iterations;

  // Sentinel resolves to the configured backend's default.
  options.ba_local_backend = BundleAdjustmentBackend::CERES;
  options.ba_global_backend = BundleAdjustmentBackend::CERES;
  EXPECT_EQ(options.EffBaLocalMaxNumIterations(), 25);
  EXPECT_EQ(options.EffBaGlobalMaxNumIterations(), 50);
  options.ba_local_backend = BundleAdjustmentBackend::CASPAR;
  options.ba_global_backend = BundleAdjustmentBackend::CASPAR;
  EXPECT_EQ(options.EffBaLocalMaxNumIterations(), caspar_default);
  EXPECT_EQ(options.EffBaGlobalMaxNumIterations(), caspar_default);
  options.ba_local_backend = BundleAdjustmentBackend::ARAEL;
  options.ba_global_backend = BundleAdjustmentBackend::ARAEL;
  EXPECT_EQ(options.EffBaLocalMaxNumIterations(), arael_default);
  EXPECT_EQ(options.EffBaGlobalMaxNumIterations(), arael_default);

  // Explicit values win regardless of backend.
  options.ba_local_max_num_iterations = 7;
  options.ba_global_max_num_iterations = 13;
  EXPECT_EQ(options.EffBaLocalMaxNumIterations(), 7);
  EXPECT_EQ(options.EffBaGlobalMaxNumIterations(), 13);
}

TEST(IncrementalPipelineOptions, AraelBlockReachesEverySolve) {
  IncrementalPipelineOptions options;
  options.num_threads = 3;
  options.ba_global_max_num_iterations = 12;
  options.ba_arael = std::make_shared<AraelBundleAdjustmentOptions>();
  options.ba_arael->schur_solve = AraelSchurSolve::ITERATIVE;
  options.ba_arael->max_num_iterations = 99;
  options.ba_arael->num_threads = 1;
  for (const BundleAdjustmentOptions& ba_options :
       {options.LocalBundleAdjustment(), options.GlobalBundleAdjustment()}) {
    ASSERT_NE(ba_options.arael, nullptr);
    EXPECT_EQ(ba_options.arael->schur_solve, AraelSchurSolve::ITERATIVE);
    // The mapper's own limits win over the block's.
    EXPECT_EQ(ba_options.arael->num_threads, 3);
  }
  EXPECT_EQ(options.GlobalBundleAdjustment().arael->max_num_iterations, 12);
  // The block is copied, not shared, into a solve's options.
  EXPECT_NE(options.GlobalBundleAdjustment().arael.get(),
            options.ba_arael.get());
}

TEST(IncrementalPipelineOptions, CopiesHaveTheirOwnAraelOptions) {
  IncrementalPipelineOptions options;
  EXPECT_EQ(IncrementalPipelineOptions(options).ba_arael, nullptr);

  options.ba_arael = std::make_shared<AraelBundleAdjustmentOptions>();
  options.ba_arael->max_num_iterations = 7;
  const IncrementalPipelineOptions copy(options);
  IncrementalPipelineOptions assigned;
  assigned = options;
  options.ba_arael->max_num_iterations = 8;
  EXPECT_EQ(copy.ba_arael->max_num_iterations, 7);
  EXPECT_EQ(assigned.ba_arael->max_num_iterations, 7);
}

// The local device depends on assembly support for the model precision.
TEST(IncrementalPipelineOptions, AraelLocalSolvesUseTheSelectedGpuByDefault) {
  IncrementalPipelineOptions options;
  options.ba_arael = std::make_shared<AraelBundleAdjustmentOptions>();
  EXPECT_TRUE(options.ba_local_gpu);
  for (const AraelPrecision precision :
       {AraelPrecision::AUTO, AraelPrecision::F64, AraelPrecision::F32}) {
    options.ba_arael->precision = precision;
    for (const AraelGpu gpu : {AraelGpu::NONE,
                               AraelGpu::AUTO,
                               AraelGpu::CUDA,
                               AraelGpu::HIP,
                               AraelGpu::METAL,
                               AraelGpu::CPU}) {
      SCOPED_TRACE(gpu);
      options.ba_arael->gpu = gpu;
#ifdef ARAEL_ENABLED
      const AraelGpu local =
          AraelGpuCanAssemble(gpu, precision) ? gpu : AraelGpu::NONE;
#else
      const AraelGpu local = gpu;
#endif
      EXPECT_EQ(options.GlobalBundleAdjustment().arael->gpu, gpu);
      EXPECT_EQ(options.LocalBundleAdjustment().arael->gpu, local);
      EXPECT_EQ(options.Mapper().abs_pose_arael->gpu, local);
    }
  }
}

// The pose refinement of a registration uses the local backend.
TEST(IncrementalPipelineOptions, PoseRefinementBackend) {
  IncrementalPipelineOptions options;
  for (const auto local :
       {BundleAdjustmentBackend::CERES, BundleAdjustmentBackend::ARAEL}) {
    for (const auto global :
         {BundleAdjustmentBackend::CERES, BundleAdjustmentBackend::ARAEL}) {
      options.ba_local_backend = local;
      options.ba_global_backend = global;
      EXPECT_EQ(options.Mapper().abs_pose_backend, local);
    }
  }
}

#ifdef ARAEL_ENABLED
std::string AraelPipelineLog(const AraelGpu gpu,
                             const bool gpu_assembly = true) {
  auto options = std::make_shared<IncrementalPipelineOptions>();
  options->ba_arael = std::make_shared<AraelBundleAdjustmentOptions>();
  options->ba_arael->gpu = gpu;
  options->ba_arael->gpu_assembly = gpu_assembly;
  options->ba_arael->precision = AraelPrecision::F64;
  options->ba_global_backend = BundleAdjustmentBackend::ARAEL;
  options->ba_local_backend = BundleAdjustmentBackend::ARAEL;

  class Sink : public google::LogSink {
   public:
    Sink() { google::AddLogSink(this); }
    ~Sink() override { google::RemoveLogSink(this); }
    void send(google::LogSeverity,
              const char*,
              const char*,
              int,
              const struct ::tm*,
              const char* message,
              size_t length) override {
      text.append(message, length);
    }
    std::string text;
  } log;

  IncrementalPipeline pipeline(options,
                               Database::Open(kInMemorySqliteDatabasePath),
                               std::make_shared<ReconstructionManager>());
  return log.text;
}

TEST(IncrementalPipelineOptions, AraelAutoReportsDeviceSelection) {
  const auto log = AraelPipelineLog(AraelGpu::AUTO);
  if (AraelAvailableGpus().empty()) {
    EXPECT_THAT(log, testing::HasSubstr("AUTO found no GPU"));
    EXPECT_THAT(log, testing::HasSubstr("on the host"));
    EXPECT_THAT(log, testing::Not(testing::HasSubstr("configured for")));
    EXPECT_THAT(log, testing::Not(testing::HasSubstr("cannot assemble")));
  } else {
    EXPECT_THAT(log, testing::HasSubstr("configured for AUTO"));
    EXPECT_THAT(log, testing::Not(testing::HasSubstr("AUTO found no GPU")));
  }
}

TEST(IncrementalPipelineOptions, AraelReportsHostAssemblyAndHostSolves) {
  const auto metal = AraelPipelineLog(AraelGpu::METAL);
  EXPECT_THAT(metal, testing::HasSubstr("METAL with host assembly"));
  EXPECT_THAT(metal, testing::HasSubstr("pose refinement run on the host"));
  EXPECT_THAT(metal, testing::HasSubstr("cannot assemble the f64 model"));

  const auto cuda = AraelPipelineLog(AraelGpu::CUDA, /*gpu_assembly=*/false);
  EXPECT_THAT(cuda, testing::HasSubstr("CUDA with host assembly"));
  EXPECT_THAT(cuda, testing::Not(testing::HasSubstr("run on the host")));
}

TEST(IncrementalPipelineOptions, AraelHostAssemblyKeepsLocalGpuSolves) {
  IncrementalPipelineOptions options;
  options.ba_arael = std::make_shared<AraelBundleAdjustmentOptions>();
  options.ba_arael->gpu = AraelGpu::CUDA;
  options.ba_arael->gpu_index = 2;
  options.ba_arael->gpu_assembly = false;
  EXPECT_TRUE(options.AraelLocalSolvesOnGpu());
  const auto local = options.LocalBundleAdjustment().arael;
  const auto pose = options.Mapper().abs_pose_arael;
  for (const auto& solve : {local, pose}) {
    ASSERT_NE(solve, nullptr);
    EXPECT_EQ(solve->gpu, AraelGpu::CUDA);
    EXPECT_EQ(solve->gpu_index, 2);
    EXPECT_FALSE(solve->gpu_assembly);
  }
}

// Metal has no f64: the f64 model's local solves would assemble on the
// host and refine an f32 factor, slower than solving on the host, so they
// stay there while global bundle adjustment uses Metal. Metal assembles
// the f32 model, whose local solves run there; AUTO is f32 on it.
TEST(IncrementalPipelineOptions, AraelF64LocalSolvesStayOnTheHostOnMetal) {
  IncrementalPipelineOptions options;
  options.ba_arael = std::make_shared<AraelBundleAdjustmentOptions>();
  options.ba_arael->gpu = AraelGpu::METAL;
  options.ba_arael->precision = AraelPrecision::F64;
  EXPECT_FALSE(options.AraelLocalSolvesOnGpu());
  EXPECT_EQ(options.LocalBundleAdjustment().arael->gpu, AraelGpu::NONE);
  EXPECT_EQ(options.Mapper().abs_pose_arael->gpu, AraelGpu::NONE);
  EXPECT_EQ(options.GlobalBundleAdjustment().arael->gpu, AraelGpu::METAL);
  options.ba_arael->precision = AraelPrecision::F32;
  EXPECT_TRUE(options.AraelLocalSolvesOnGpu());
  EXPECT_EQ(options.LocalBundleAdjustment().arael->gpu, AraelGpu::METAL);
  EXPECT_EQ(options.Mapper().abs_pose_arael->gpu, AraelGpu::METAL);
  options.ba_arael->precision = AraelPrecision::AUTO;
  EXPECT_EQ(options.AraelLocalSolvesOnGpu(), AraelF32Available());
  // The f64 model with an f32 factor.
  options.ba_arael->mixed_precision = true;
  EXPECT_FALSE(options.AraelLocalSolvesOnGpu());
  options.ba_arael->mixed_precision = false;
  options.ba_arael->precision = AraelPrecision::F64;
  options.ba_arael->gpu = AraelGpu::CUDA;
  EXPECT_TRUE(options.AraelLocalSolvesOnGpu());
  EXPECT_EQ(options.LocalBundleAdjustment().arael->gpu, AraelGpu::CUDA);
}
#endif

TEST(IncrementalPipelineOptions, AraelLocalHostOverrideKeepsGlobalGpu) {
  IncrementalPipelineOptions options;
  options.ba_arael = std::make_shared<AraelBundleAdjustmentOptions>();
  options.ba_arael->gpu = AraelGpu::CUDA;
  options.ba_local_gpu = false;
  EXPECT_EQ(options.LocalBundleAdjustment().arael->gpu, AraelGpu::NONE);
  EXPECT_EQ(options.Mapper().abs_pose_arael->gpu, AraelGpu::NONE);
  EXPECT_EQ(options.GlobalBundleAdjustment().arael->gpu, AraelGpu::CUDA);
  EXPECT_EQ(options.ba_arael->gpu, AraelGpu::CUDA);
}

// Global bundle adjustment holds the gauge as ba_arael says (free by
// default), local bundle adjustment as ba_local_gauge says (three points
// by default), each on its own.
TEST(IncrementalPipelineOptions, AraelGaugePerBundleAdjustment) {
  IncrementalPipelineOptions options;
  EXPECT_EQ(options.GlobalBundleAdjustment().arael->gauge, AraelGauge::FREE);
  EXPECT_EQ(options.LocalBundleAdjustment().arael->gauge,
            AraelGauge::THREE_POINTS);

  options.ba_arael = std::make_shared<AraelBundleAdjustmentOptions>();
  options.ba_arael->gauge = AraelGauge::FREE;
  EXPECT_EQ(options.GlobalBundleAdjustment().arael->gauge, AraelGauge::FREE);
  EXPECT_EQ(options.LocalBundleAdjustment().arael->gauge,
            AraelGauge::THREE_POINTS);

  options.ba_local_gauge = AraelGauge::FREE;
  options.ba_arael->gauge = AraelGauge::THREE_POINTS;
  EXPECT_EQ(options.GlobalBundleAdjustment().arael->gauge,
            AraelGauge::THREE_POINTS);
  EXPECT_EQ(options.LocalBundleAdjustment().arael->gauge, AraelGauge::FREE);
}

TEST(IncrementalPipelineOptions, ThreadCountReachesEveryBackend) {
  IncrementalPipelineOptions options;
  options.num_threads = 3;
  for (const BundleAdjustmentOptions& ba_options :
       {options.LocalBundleAdjustment(), options.GlobalBundleAdjustment()}) {
    if (ba_options.ceres) {
      EXPECT_EQ(ba_options.ceres->solver_options.num_threads, 3);
    }
    if (ba_options.arael) {
      EXPECT_EQ(ba_options.arael->num_threads, 3);
    }
  }
}

}  // namespace
}  // namespace colmap
