// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment.h"

#include "colmap/estimators/bundle_adjustment_arael.h"
#include "colmap/estimators/bundle_adjustment_caspar.h"
#include "colmap/estimators/bundle_adjustment_ceres.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace colmap {

BundleAdjustmentBackend DefaultBundleAdjustmentBackend() {
#ifdef ARAEL_ENABLED
  return BundleAdjustmentBackend::ARAEL;
#else
  return BundleAdjustmentBackend::CERES;
#endif
}

bool BundleAdjustmentSummary::IsSolutionUsable() const {
  return termination_type == BundleAdjustmentTerminationType::CONVERGENCE ||
         termination_type == BundleAdjustmentTerminationType::NO_CONVERGENCE ||
         termination_type == BundleAdjustmentTerminationType::USER_SUCCESS;
}

std::string BundleAdjustmentSummary::BriefReport() const {
  return "Bundle adjustment report: termination=" +
         std::string(
             BundleAdjustmentTerminationTypeToString(termination_type)) +
         ", num_residuals=" + std::to_string(num_residuals);
}

std::string JsonQuoted(const std::string& text) {
  std::string quoted = "\"";
  for (const char c : text) {
    switch (c) {
      case '"':
        quoted += "\\\"";
        break;
      case '\\':
        quoted += "\\\\";
        break;
      case '\n':
        quoted += "\\n";
        break;
      case '\r':
        quoted += "\\r";
        break;
      case '\t':
        quoted += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          // the other control characters, which a JSON string may not
          // hold as they are
          char escaped[7];
          std::snprintf(escaped,
                        sizeof(escaped),
                        "\\u%04x",
                        static_cast<unsigned>(static_cast<unsigned char>(c)));
          quoted += escaped;
        } else {
          quoted += c;
        }
    }
  }
  quoted += '"';
  return quoted;
}

std::string JsonNumber(const double value) {
  if (!std::isfinite(value)) {
    return "null";
  }
  std::ostringstream text;
  text << std::setprecision(17) << value;
  return text.str();
}

void AppendBundleAdjustmentRecord(const std::string& path,
                                  const std::string& json_line) {
  std::ofstream file(path, std::ios::app);
  if (!file) {
    LOG(WARNING) << "Cannot append the bundle adjustment record to " << path;
    return;
  }
  file << json_line << "\n";
}

std::string DescribeLossFunction(const BundleAdjustmentOptions& options) {
  const CeresBundleAdjustmentOptions& ceres =
      *THROW_CHECK_NOTNULL(options.ceres);
  std::ostringstream description;
  description << CeresLossFunctionTypeToString(ceres.loss_function_type);
  if (ceres.loss_function_type != CeresLossFunctionType::TRIVIAL) {
    description << " (scale " << ceres.loss_function_scale << " px";
    if (ceres.loss_function_weight != 1.0) {
      description << ", weight " << ceres.loss_function_weight;
    }
    description << ")";
  }
  return description.str();
}

////////////////////////////////////////////////////////////////////////////////
// BundleAdjustmentConfig
////////////////////////////////////////////////////////////////////////////////

size_t BundleAdjustmentConfig::NumImages() const { return image_ids_.size(); }

size_t BundleAdjustmentConfig::NumPoints() const {
  return variable_point3D_ids_.size() + constant_point3D_ids_.size();
}

size_t BundleAdjustmentConfig::NumConstantCamIntrinsics() const {
  return constant_cam_intrinsics_.size();
}

size_t BundleAdjustmentConfig::NumConstantSensorFromRigPoses() const {
  return constant_sensor_from_rig_poses_.size();
}

size_t BundleAdjustmentConfig::NumConstantRigFromWorldPoses() const {
  return constant_rig_from_world_poses_.size();
}

size_t BundleAdjustmentConfig::NumVariablePoints() const {
  return variable_point3D_ids_.size();
}

size_t BundleAdjustmentConfig::NumConstantPoints() const {
  return constant_point3D_ids_.size();
}

size_t BundleAdjustmentConfig::NumResiduals(
    const Reconstruction& reconstruction) const {
  // Count the number of observations for all added images.
  size_t num_observations = 0;
  for (const image_t image_id : image_ids_) {
    const auto& image = reconstruction.Image(image_id);
    for (const auto& point2D : image.Points2D()) {
      if (point2D.HasPoint3D() && !IsIgnoredPoint(point2D.point3D_id)) {
        ++num_observations;
      }
    }
  }

  // Count the number of observations for all added 3D points that are not
  // already added as part of the images above.

  auto NumObservationsForPoint = [this,
                                  &reconstruction](const point3D_t point3D_id) {
    size_t num_observations_for_point = 0;
    const auto& point3D = reconstruction.Point3D(point3D_id);
    for (const auto& track_el : point3D.track.Elements()) {
      if (image_ids_.count(track_el.image_id) == 0) {
        ++num_observations_for_point;
      }
    }
    return num_observations_for_point;
  };

  for (const auto point3D_id : variable_point3D_ids_) {
    num_observations += NumObservationsForPoint(point3D_id);
  }
  for (const auto point3D_id : constant_point3D_ids_) {
    num_observations += NumObservationsForPoint(point3D_id);
  }

  CHECK_GE(num_observations, 0);

  return 2 * num_observations;
}

void BundleAdjustmentConfig::AddImage(const image_t image_id) {
  image_ids_.insert(image_id);
}

bool BundleAdjustmentConfig::HasImage(const image_t image_id) const {
  return image_ids_.find(image_id) != image_ids_.end();
}

void BundleAdjustmentConfig::RemoveImage(const image_t image_id) {
  image_ids_.erase(image_id);
}

void BundleAdjustmentConfig::SetConstantCamIntrinsics(
    const camera_t camera_id) {
  constant_cam_intrinsics_.insert(camera_id);
}

void BundleAdjustmentConfig::SetVariableCamIntrinsics(
    const camera_t camera_id) {
  constant_cam_intrinsics_.erase(camera_id);
}

bool BundleAdjustmentConfig::HasConstantCamIntrinsics(
    const camera_t camera_id) const {
  return constant_cam_intrinsics_.find(camera_id) !=
         constant_cam_intrinsics_.end();
}

void BundleAdjustmentConfig::SetConstantSensorFromRigPose(
    const sensor_t sensor_id) {
  constant_sensor_from_rig_poses_.insert(sensor_id);
}

void BundleAdjustmentConfig::SetVariableSensorFromRigPose(
    const sensor_t sensor_id) {
  constant_sensor_from_rig_poses_.erase(sensor_id);
}

bool BundleAdjustmentConfig::HasConstantSensorFromRigPose(
    const sensor_t sensor_id) const {
  return constant_sensor_from_rig_poses_.find(sensor_id) !=
         constant_sensor_from_rig_poses_.end();
}

void BundleAdjustmentConfig::SetConstantRigFromWorldPose(
    const frame_t frame_id) {
  constant_rig_from_world_poses_.insert(frame_id);
}

void BundleAdjustmentConfig::SetVariableRigFromWorldPose(
    const frame_t frame_id) {
  constant_rig_from_world_poses_.erase(frame_id);
}

bool BundleAdjustmentConfig::HasConstantRigFromWorldPose(
    const frame_t frame_id) const {
  return constant_rig_from_world_poses_.find(frame_id) !=
         constant_rig_from_world_poses_.end();
}

const FlatHashSet<image_t>& BundleAdjustmentConfig::Images() const {
  return image_ids_;
}

const FlatHashSet<point3D_t>& BundleAdjustmentConfig::VariablePoints() const {
  return variable_point3D_ids_;
}

const FlatHashSet<point3D_t>& BundleAdjustmentConfig::ConstantPoints() const {
  return constant_point3D_ids_;
}

const FlatHashSet<camera_t>& BundleAdjustmentConfig::ConstantCamIntrinsics()
    const {
  return constant_cam_intrinsics_;
}

const FlatHashSet<sensor_t>&
BundleAdjustmentConfig::ConstantSensorFromRigPoses() const {
  return constant_sensor_from_rig_poses_;
}

const FlatHashSet<frame_t>& BundleAdjustmentConfig::ConstantRigFromWorldPoses()
    const {
  return constant_rig_from_world_poses_;
}

void BundleAdjustmentConfig::AddVariablePoint(const point3D_t point3D_id) {
  THROW_CHECK(!HasConstantPoint(point3D_id));
  variable_point3D_ids_.insert(point3D_id);
}

void BundleAdjustmentConfig::AddConstantPoint(const point3D_t point3D_id) {
  THROW_CHECK(!HasVariablePoint(point3D_id));
  constant_point3D_ids_.insert(point3D_id);
}

void BundleAdjustmentConfig::IgnorePoint(const point3D_t point3D_id) {
  CHECK(!HasVariablePoint(point3D_id));
  CHECK(!HasConstantPoint(point3D_id));
  ignored_point3D_ids_.insert(point3D_id);
}

bool BundleAdjustmentConfig::HasPoint(const point3D_t point3D_id) const {
  return HasVariablePoint(point3D_id) || HasConstantPoint(point3D_id);
}

bool BundleAdjustmentConfig::HasVariablePoint(
    const point3D_t point3D_id) const {
  return variable_point3D_ids_.count(point3D_id);
}

bool BundleAdjustmentConfig::HasConstantPoint(
    const point3D_t point3D_id) const {
  return constant_point3D_ids_.count(point3D_id);
}

bool BundleAdjustmentConfig::IsIgnoredPoint(const point3D_t point3D_id) const {
  return ignored_point3D_ids_.count(point3D_id);
}

void BundleAdjustmentConfig::RemoveVariablePoint(const point3D_t point3D_id) {
  variable_point3D_ids_.erase(point3D_id);
}

void BundleAdjustmentConfig::RemoveConstantPoint(const point3D_t point3D_id) {
  constant_point3D_ids_.erase(point3D_id);
}

////////////////////////////////////////////////////////////////////////////////
// BundleAdjuster
////////////////////////////////////////////////////////////////////////////////

BundleAdjuster::BundleAdjuster(const BundleAdjustmentOptions& options,
                               const BundleAdjustmentConfig& config)
    : options_(options), config_(config) {
  THROW_CHECK(options_.Check());
}

const BundleAdjustmentOptions& BundleAdjuster::Options() const {
  return options_;
}

const BundleAdjustmentConfig& BundleAdjuster::Config() const { return config_; }

////////////////////////////////////////////////////////////////////////////////
// BundleAdjustmentOptions
////////////////////////////////////////////////////////////////////////////////

BundleAdjustmentBackendOptions::BundleAdjustmentBackendOptions()
    : ceres(std::make_shared<CeresBundleAdjustmentOptions>()),
      caspar(std::make_shared<CasparBundleAdjustmentOptions>()),
      arael(std::make_shared<AraelBundleAdjustmentOptions>()) {}

BundleAdjustmentBackendOptions::BundleAdjustmentBackendOptions(
    const BundleAdjustmentBackendOptions& other) {
  if (other.ceres) {
    ceres = std::make_shared<CeresBundleAdjustmentOptions>(*other.ceres);
  }
  if (other.caspar) {
    caspar = std::make_shared<CasparBundleAdjustmentOptions>(*other.caspar);
  }
  if (other.arael) {
    arael = std::make_shared<AraelBundleAdjustmentOptions>(*other.arael);
  }
}

BundleAdjustmentBackendOptions& BundleAdjustmentBackendOptions::operator=(
    const BundleAdjustmentBackendOptions& other) {
  if (this == &other) {
    return *this;
  }
  if (other.ceres) {
    ceres = std::make_shared<CeresBundleAdjustmentOptions>(*other.ceres);
  } else {
    ceres.reset();
  }
  if (other.caspar) {
    caspar = std::make_shared<CasparBundleAdjustmentOptions>(*other.caspar);
  } else {
    caspar.reset();
  }
  if (other.arael) {
    arael = std::make_shared<AraelBundleAdjustmentOptions>(*other.arael);
  } else {
    arael.reset();
  }
  return *this;
}

bool BundleAdjustmentPosePriorOptions::Check() const {
  CHECK_OPTION(position_stddev.allFinite() &&
               (position_stddev.array() > 0).all());
  return true;
}

bool BundleAdjustmentOptions::Check() const {
  CHECK_OPTION(pose_prior.Check());
  CHECK_OPTION(!pose_prior.use_position ||
               backend != BundleAdjustmentBackend::CASPAR);
  return THROW_CHECK_NOTNULL(ceres)->Check();
}

std::unique_ptr<BundleAdjuster> CreateDefaultBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction,
    const BundleAdjustmentPriors& priors) {
  switch (options.backend) {
    case BundleAdjustmentBackend::CERES:
      return CreateDefaultCeresBundleAdjuster(
          options, config, reconstruction, priors);
    case BundleAdjustmentBackend::CASPAR:
      return CreateDefaultCasparBundleAdjuster(options, config, reconstruction);
    case BundleAdjustmentBackend::ARAEL:
#ifdef ARAEL_ENABLED
      return CreateDefaultAraelBundleAdjuster(
          options, config, reconstruction, priors);
#else
      LOG(FATAL_THROW)
          << "arael BA backend selected but COLMAP was built without "
             "ARAEL_ENABLED; rebuild with -DARAEL_ENABLED=ON to use it";
      return nullptr;
#endif
  }
  LOG(FATAL_THROW) << "Unknown bundle adjustment backend: "
                   << static_cast<int>(options.backend);
  return nullptr;
}

////////////////////////////////////////////////////////////////////////////////
// PosePriorBundleAdjustmentOptions
////////////////////////////////////////////////////////////////////////////////

PosePriorBundleAdjustmentBackendOptions::
    PosePriorBundleAdjustmentBackendOptions()
    : ceres(std::make_shared<CeresPosePriorBundleAdjustmentOptions>()) {}

PosePriorBundleAdjustmentBackendOptions::
    PosePriorBundleAdjustmentBackendOptions(
        const PosePriorBundleAdjustmentBackendOptions& other) {
  if (other.ceres) {
    ceres =
        std::make_shared<CeresPosePriorBundleAdjustmentOptions>(*other.ceres);
  }
}

PosePriorBundleAdjustmentBackendOptions&
PosePriorBundleAdjustmentBackendOptions::operator=(
    const PosePriorBundleAdjustmentBackendOptions& other) {
  if (this == &other) {
    return *this;
  }
  if (other.ceres) {
    ceres =
        std::make_shared<CeresPosePriorBundleAdjustmentOptions>(*other.ceres);
  } else {
    ceres.reset();
  }
  return *this;
}

bool PosePriorBundleAdjustmentOptions::Check() const {
  CHECK_OPTION_GT(prior_position_fallback_stddev, 0);
  return THROW_CHECK_NOTNULL(ceres)->Check();
}

std::unique_ptr<BundleAdjuster> CreatePosePriorBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const PosePriorBundleAdjustmentOptions& prior_options,
    const BundleAdjustmentConfig& config,
    std::vector<PosePrior> pose_priors,
    Reconstruction& reconstruction) {
  switch (options.backend) {
    case BundleAdjustmentBackend::CERES:
      return CreatePosePriorCeresBundleAdjuster(options,
                                                prior_options,
                                                config,
                                                std::move(pose_priors),
                                                reconstruction);
    case BundleAdjustmentBackend::CASPAR:
#ifdef CASPAR_ENABLED
      LOG(FATAL_THROW) << "Caspar BA backend does not support pose priors";
#else
      LOG(FATAL_THROW)
          << "Caspar BA backend selected but COLMAP was built without "
             "CASPAR_ENABLED; rebuild with -DCASPAR_ENABLED=ON to use it";
#endif
      return nullptr;
    case BundleAdjustmentBackend::ARAEL:
#ifdef ARAEL_ENABLED
      return CreatePosePriorAraelBundleAdjuster(options,
                                                prior_options,
                                                config,
                                                std::move(pose_priors),
                                                reconstruction);
#else
      LOG(FATAL_THROW)
          << "arael BA backend selected but COLMAP was built without "
             "ARAEL_ENABLED; rebuild with -DARAEL_ENABLED=ON to use it";
      return nullptr;
#endif
  }
  LOG(FATAL_THROW) << "Unknown bundle adjustment backend: "
                   << static_cast<int>(options.backend);
  return nullptr;
}

}  // namespace colmap
