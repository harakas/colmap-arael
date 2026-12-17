// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment_arael.h"

#include "colmap/estimators/alignment.h"
#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/estimators/ceres_loss_function.h"
#include "colmap/sensor/models.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/logging.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <arael/eigen.hpp>
#include <ba_problem.hpp>
#ifdef ARAEL_F32_ENABLED
#include <ba_problem_f32.hpp>
#endif

namespace colmap {
namespace {

// The generated interface of one of the model's roots: the problem in f64
// (BaProblem) or in f32 (BaProblemF32, AraelPrecision::F32; in a build
// with ARAEL_F32). The two have the same classes.
#define COLMAP_ARAEL_MODEL(NAME, NS, SCALAR, PROBLEM)            \
  struct NAME {                                                  \
    using Scalar = SCALAR;                                       \
    using Problem = colmap_arael::NS::PROBLEM;                   \
    using Pose = colmap_arael::NS::Pose;                         \
    using Point = colmap_arael::NS::Point;                       \
    using PointRef = colmap_arael::NS::PointRef;                 \
    using PositionPrior = colmap_arael::NS::PositionPrior;       \
    using RigPositionPrior = colmap_arael::NS::RigPositionPrior; \
    using LmConfig = colmap_arael::NS::LmConfig;                 \
    using LmIter = colmap_arael::NS::LmIter;                     \
    using SparseOptions = colmap_arael::NS::SparseOptions;       \
    using SolveResult = colmap_arael::NS::SolveResult;           \
    using SolveError = colmap_arael::NS::SolveError;             \
    using LmResult = colmap_arael::NS::LmResult;                 \
  };
COLMAP_ARAEL_MODEL(ModelF64, ba_problem, double, BaProblem)
#ifdef ARAEL_F32_ENABLED
COLMAP_ARAEL_MODEL(ModelF32, ba_problem_f32, float, BaProblemF32)
#endif
#undef COLMAP_ARAEL_MODEL

// A rotation counts as its three tangent parameters.
constexpr int kRotationDof = 3;

// The supported COLMAP camera models, in the order of the model
// crate's projection: a camera entity's `model` is the index here.
const std::vector<CameraModelId>& SupportedModels() {
  static const std::vector<CameraModelId> models = {
      PinholeCameraModel::model_id,
      SimplePinholeCameraModel::model_id,
      SimpleRadialCameraModel::model_id,
      RadialCameraModel::model_id,
      OpenCVCameraModel::model_id,
      FullOpenCVCameraModel::model_id,
      OpenCVFisheyeCameraModel::model_id,
      ThinPrismFisheyeCameraModel::model_id,
      RadTanThinPrismFisheyeModel::model_id,
      SimpleRadialFisheyeCameraModel::model_id,
      RadialFisheyeCameraModel::model_id,
      FOVCameraModel::model_id,
      SimpleFisheyeCameraModel::model_id,
      FisheyeCameraModel::model_id,
      SkewedPinholeCameraModel::model_id,
      SimpleDivisionCameraModel::model_id,
      DivisionCameraModel::model_id,
      EUCMCameraModel::model_id,
      EquirectangularCameraModel::model_id,
  };
  return models;
}

// The camera entity's `check`, the test of whether its model projects a
// point, by the `model` index.
uint32_t ProjectionCheck(const uint32_t model) {
  switch (SupportedModels()[model]) {
    case SimpleDivisionCameraModel::model_id:
    case DivisionCameraModel::model_id:
      return 1;
    case EUCMCameraModel::model_id:
      return 2;
    case EquirectangularCameraModel::model_id:
      return 3;
    default:
      return 0;
  }
}

std::string SupportedCameraModels() {
  std::string names;
  for (const CameraModelId model_id : SupportedModels()) {
    names += (names.empty() ? "" : ", ") + CameraModelIdToName(model_id);
  }
  return names;
}

// The camera's `model` index; throws for a model the backend lacks.
uint32_t CheckSupportedCameraModel(const Camera& camera) {
  const std::vector<CameraModelId>& models = SupportedModels();
  const auto it = std::find(models.begin(), models.end(), camera.model_id);
  if (it == models.end()) {
    LOG(FATAL_THROW) << "arael BA backend supports the camera models "
                     << SupportedCameraModels() << "; camera "
                     << camera.camera_id << " is " << camera.ModelName();
  }
  return static_cast<uint32_t>(it - models.begin());
}

// Three fixed points pin the gauge when they span three dimensions.
struct FixedGaugeWithThreePoints {
  Eigen::Index num_fixed_points = 0;
  Eigen::Matrix3d fixed_points = Eigen::Matrix3d::Zero();
  bool MaybeAddFixedPoint(const Eigen::Vector3d& point) {
    if (num_fixed_points >= 3) {
      return false;
    }
    fixed_points.col(num_fixed_points) = point;
    if (fixed_points.colPivHouseholderQr().rank() > num_fixed_points) {
      ++num_fixed_points;
      return true;
    } else {
      fixed_points.col(num_fixed_points).setZero();
      return false;
    }
  }
};

// The extra parameters of a camera handle (`Cam` or `RigCam`), by
// index in COLMAP's order.
template <typename Cam>
struct Extras {
  // The model's scalar, double or float.
  using Scalar = std::decay_t<decltype(std::declval<Cam>().fx())>;
  static constexpr size_t kNum = 12;
#define COLMAP_ARAEL_EXTRAS(M) \
  M(e0) M(e1) M(e2) M(e3) M(e4) M(e5) M(e6) M(e7) M(e8) M(e9) M(e10) M(e11)
#define COLMAP_ARAEL_SET(e) &Cam::set_##e,
#define COLMAP_ARAEL_GET(e) &Cam::e,
#define COLMAP_ARAEL_SET_OPTIMIZE(e) &Cam::set_##e##_optimize,
#define COLMAP_ARAEL_OPTIMIZE(e) &Cam::e##_optimize,
  static constexpr void (Cam::* kSet[kNum])(Scalar) = {
      COLMAP_ARAEL_EXTRAS(COLMAP_ARAEL_SET)};
  static constexpr Scalar (Cam::* kGet[kNum])() const = {
      COLMAP_ARAEL_EXTRAS(COLMAP_ARAEL_GET)};
  static constexpr void (Cam::* kSetOptimize[kNum])(bool) = {
      COLMAP_ARAEL_EXTRAS(COLMAP_ARAEL_SET_OPTIMIZE)};
  static constexpr bool (Cam::* kOptimize[kNum])() const = {
      COLMAP_ARAEL_EXTRAS(COLMAP_ARAEL_OPTIMIZE)};
#undef COLMAP_ARAEL_EXTRAS
#undef COLMAP_ARAEL_SET
#undef COLMAP_ARAEL_GET
#undef COLMAP_ARAEL_SET_OPTIMIZE
#undef COLMAP_ARAEL_OPTIMIZE
};

// Which intrinsics of a camera handle are optimized, by COLMAP's
// refinement groups (focal length, principal point, extra parameters).
// `fy` of a model with one focal length, the extra parameters past the
// model's own and the metadata parameters stay constant, as do the
// focal lengths and principal point of a model without them.
template <typename Cam>
void SetIntrinsicsOptimize(Cam cam,
                           const Camera& camera,
                           const bool focal,
                           const bool pp,
                           const bool extra) {
  const size_t num_focal = camera.FocalLengthIdxs().size();
  cam.set_fx_optimize(focal && num_focal > 0);
  cam.set_fy_optimize(focal && num_focal == 2);
  cam.set_pp_optimize(pp && !camera.PrincipalPointIdxs().empty());
  const size_t num_extra = camera.ExtraParamsIdxs().size();
  for (size_t i = 0; i < Extras<Cam>::kNum; ++i) {
    (cam.*Extras<Cam>::kSetOptimize[i])(extra && i < num_extra);
  }
}

// A COLMAP camera's model and intrinsics into a camera handle, every
// intrinsic constant. A model with one focal length has it in `fx`
// and, unused, in `fy`. The extra parameters, then the metadata
// parameters (EQUIRECTANGULAR's image width and height), fill `e0`
// onwards. A model without a focal length or principal point leaves
// them at 1 and 0, unused.
template <typename Cam>
void SetIntrinsics(Cam cam, const Camera& camera) {
  using Scalar = typename Extras<Cam>::Scalar;
  const std::vector<double>& p = camera.params;
  const span<const size_t> focal = camera.FocalLengthIdxs();
  const span<const size_t> pp = camera.PrincipalPointIdxs();
  const span<const size_t> extra = camera.ExtraParamsIdxs();
  const span<const size_t> metadata = camera.MetaDataParamsIdxs();
  THROW_CHECK_LE(extra.size() + metadata.size(), Extras<Cam>::kNum);
  const uint32_t model = CheckSupportedCameraModel(camera);
  cam.set_model(model);
  cam.set_check(ProjectionCheck(model));
  cam.set_fx(static_cast<Scalar>(focal.empty() ? 1.0 : p[focal[0]]));
  cam.set_fy(
      static_cast<Scalar>(focal.empty() ? 1.0 : p[focal[focal.size() - 1]]));
  if (pp.empty()) {
    cam.set_pp({Scalar(0), Scalar(0)});
  } else {
    cam.set_pp({static_cast<Scalar>(p[pp[0]]), static_cast<Scalar>(p[pp[1]])});
  }
  for (size_t i = 0; i < extra.size(); ++i) {
    (cam.*Extras<Cam>::kSet[i])(static_cast<Scalar>(p[extra[i]]));
  }
  for (size_t i = 0; i < metadata.size(); ++i) {
    (cam.*
     Extras<Cam>::kSet[extra.size() + i])(static_cast<Scalar>(p[metadata[i]]));
  }
  SetIntrinsicsOptimize(cam, camera, false, false, false);
}

// The camera handle's intrinsics into the COLMAP camera's parameters;
// the metadata parameters are never optimized and stay as they are.
template <typename Cam>
void GetIntrinsics(Cam cam, Camera& camera) {
  std::vector<double>& p = camera.params;
  const span<const size_t> focal = camera.FocalLengthIdxs();
  const span<const size_t> pp = camera.PrincipalPointIdxs();
  const span<const size_t> extra = camera.ExtraParamsIdxs();
  if (!focal.empty()) {
    p[focal[0]] = cam.fx();
  }
  if (focal.size() == 2) {
    p[focal[1]] = cam.fy();
  }
  if (!pp.empty()) {
    p[pp[0]] = cam.pp().x;
    p[pp[1]] = cam.pp().y;
  }
  for (size_t i = 0; i < extra.size(); ++i) {
    p[extra[i]] = (cam.*Extras<Cam>::kGet[i])();
  }
}

// Optimized intrinsics of a camera handle.
template <typename Cam>
int NumIntrinsicParams(Cam cam) {
  int num = cam.fx_optimize() + cam.fy_optimize() + 2 * cam.pp_optimize();
  for (const auto optimize : Extras<Cam>::kOptimize) {
    num += (cam.*optimize)();
  }
  return num;
}

template <typename Scalar, typename Cam>
void SetRigPose(Cam cam, const Rigid3d& sensor_from_rig) {
  cam.set_rot(arael::quatern<Scalar>::from_eigen(
      Eigen::Quaterniond(sensor_from_rig.rotation()).normalized()));
  cam.set_t(arael::vect3<Scalar>::from_eigen(
      Eigen::Vector3d(sensor_from_rig.translation())));
}

template <typename Cam>
void GetRigPose(Cam cam, Rigid3d& sensor_from_rig) {
  sensor_from_rig.rotation() =
      cam.rot().to_eigen().template cast<double>().normalized();
  sensor_from_rig.translation() = cam.t().to_eigen().template cast<double>();
}

template <typename Cam>
void SetRigPoseOptimize(Cam cam, const bool optimize) {
  cam.set_rot_optimize(optimize);
  cam.set_t_optimize(optimize);
}

// Optimized parameters of a rig camera handle: its intrinsics and its
// rig pose, the rotation as three.
template <typename Cam>
int NumRigCamParams(Cam cam) {
  return NumIntrinsicParams(cam) + kRotationDof * cam.rot_optimize() +
         3 * cam.t_optimize();
}

// What the solver's observer counts of a solve's damped attempts, and
// BundleAdjustmentOptions::check_if_stopped, which it asks after each.
struct AttemptObserver {
  const std::function<bool()>* check_if_stopped = nullptr;
  // Attempts whose damped system did not factorize, and attempts whose
  // step raised the cost; the rest were accepted.
  int factorization_failures = 0;
  int rejected_steps = 0;
};

// The solver's observer, `user` an AttemptObserver: false stops the solve.
template <typename LmIter>
bool ObserveAttempt(void* user, const LmIter* iter) noexcept {
  AttemptObserver& observer = *static_cast<AttemptObserver*>(user);
  if (iter->factorization_failed) {
    ++observer.factorization_failures;
  } else if (!iter->accepted) {
    ++observer.rejected_steps;
  }
  return !(observer.check_if_stopped != nullptr && *observer.check_if_stopped &&
           (*observer.check_if_stopped)());
}

template <typename M>
typename M::LmConfig CreateLmConfig(
    const AraelBundleAdjustmentOptions& options) {
  using LmConfig = typename M::LmConfig;
  LmConfig config;
  switch (options.preset) {
    case AraelBundleAdjustmentPreset::DEFAULTS:
      config = LmConfig::defaults();
      break;
    case AraelBundleAdjustmentPreset::CONSERVATIVE:
      config = LmConfig::conservative();
      break;
    case AraelBundleAdjustmentPreset::WELL_CONDITIONED:
      config = LmConfig::well_conditioned();
      break;
    case AraelBundleAdjustmentPreset::ILL_CONDITIONED:
      config = LmConfig::ill_conditioned();
      break;
  }
  if (options.driver == AraelDriver::NIELSEN) {
    // The preset field picks the driver on arael's side; the other
    // fields keep the chosen preset's values.
    config.preset = arael::LmPreset::IllConditioned;
  }
  config.max_iters = options.max_num_iterations;
  // arael's 0 is every core.
  config.num_threads = options.num_threads > 0 ? options.num_threads : 0;
  if (options.initial_lambda > 0) {
    config.initial_lambda = options.initial_lambda;
  }
  if (options.lambda_floor > 0) {
    config.lambda_floor = options.lambda_floor;
  } else if (options.gauge == AraelGauge::FREE) {
    // A free gauge needs a floor: the Ceres backend's for the f64 model.
    // An f32 factorization does not resolve a damping that small against
    // the diagonal and fails on the free directions, so the f32 model
    // takes a higher one.
    config.lambda_floor = static_cast<typename M::Scalar>(
        std::is_same_v<typename M::Scalar, float> ? 1e-5 : 1e-8);
  }
  if (options.rel_precision > 0) {
    config.rel_precision = options.rel_precision;
  }
  if (options.patience > 0) {
    config.patience = static_cast<uint32_t>(options.patience);
  }
  if (options.min_diagonal > 0) {
    config.min_diagonal = options.min_diagonal;
  }
  // arael's per-iteration trace (cost, damping, accepted) in the log,
  // and its per-phase timing for the summary line.
  config.verbose = VLOG_IS_ON(3);
  config.gather_timing = VLOG_IS_ON(3);
  return config;
}

// A solve's case, for the model crate's replay (examples/replay.rs): the
// model before the solve, saved as JSON, and beside it the solve's
// effective settings and its record.
template <typename F>
std::string JsonOptional(const arael::option<F>& v) {
  return v ? JsonNumber(static_cast<double>(*v)) : std::string("null");
}

template <typename LmConfig>
std::string JsonLmConfig(const LmConfig& c) {
  std::ostringstream j;
  j << "{\"preset\": " << static_cast<uint32_t>(c.preset)
    << ", \"max_iters\": " << c.max_iters << ", \"min_iters\": " << c.min_iters
    << ", \"patience\": " << c.patience
    << ", \"num_threads\": " << c.num_threads
    << ", \"abs_precision\": " << JsonNumber(c.abs_precision)
    << ", \"rel_precision\": " << JsonNumber(c.rel_precision)
    << ", \"initial_lambda\": " << JsonNumber(c.initial_lambda)
    << ", \"cost_threshold\": " << JsonNumber(c.cost_threshold)
    << ", \"lambda_floor\": " << JsonNumber(c.lambda_floor)
    << ", \"gradient_tolerance\": " << JsonOptional(c.gradient_tolerance)
    << ", \"parameter_tolerance\": " << JsonOptional(c.parameter_tolerance)
    << ", \"predicted_reduction_tolerance\": "
    << JsonOptional(c.predicted_reduction_tolerance)
    << ", \"min_diagonal\": " << JsonOptional(c.min_diagonal)
    << ", \"time_limit_seconds\": " << JsonOptional(c.time_limit_seconds)
    << ", \"assembly_threads\": " << JsonOptional(c.assembly_threads)
    << ", \"max_accepted_iters\": " << JsonOptional(c.max_accepted_iters)
    << "}";
  return j.str();
}

template <typename SparseOptions>
std::string JsonSparseOptions(const SparseOptions& s) {
  const auto u = [](auto e) { return static_cast<uint32_t>(e); };
  std::ostringstream j;
  j << "{\"schur\": " << u(s.schur) << ", \"ordering\": " << u(s.ordering)
    << ", \"envelope\": " << u(s.envelope)
    << ", \"envelope_panel_width\": " << s.envelope_panel_width
    << ", \"supernodal\": " << (s.supernodal ? "true" : "false")
    << ", \"narrow_band\": " << (s.narrow_band ? "true" : "false")
    << ", \"flop_margin\": " << JsonNumber(s.flop_margin)
    << ", \"obvious_flop_ratio\": " << JsonNumber(s.obvious_flop_ratio)
    << ", \"cg_tol\": " << JsonNumber(s.cg_tol)
    << ", \"schur_solve\": " << u(s.schur_solve)
    << ", \"schur_grouping\": " << u(s.schur_grouping)
    << ", \"cg_max_iters\": " << s.cg_max_iters
    << ", \"cg_restart_every\": " << s.cg_restart_every
    << ", \"block_supernodal\": " << u(s.block_supernodal)
    << ", \"block_supernodal_batch\": " << JsonNumber(s.block_supernodal_batch)
    << ", \"block_supernodal_memory_lean\": "
    << (s.block_supernodal_memory_lean ? "true" : "false")
    << ", \"mixed_precision\": " << (s.mixed_precision ? "true" : "false")
    << ", \"max_refinements\": " << s.max_refinements
    << ", \"refine_tol\": " << JsonNumber(s.refine_tol)
    << ", \"gpu\": " << u(s.gpu) << ", \"gpu_index\": " << s.gpu_index
    << ", \"gpu_assembly\": " << (s.gpu_assembly ? "true" : "false")
    << ", \"gpu_wide\": " << u(s.gpu_wide)
    << ", \"gpu_staging\": " << u(s.gpu_staging) << "}";
  return j.str();
}

// The cases a process has saved and kept, numbered across its solves, and
// the process's tag in their names (its start time), so that processes
// sharing a save_dir do not overwrite each other's cases.
std::atomic<int> g_case_count{0};
std::atomic<int> g_cases_kept{0};
const std::string g_case_tag =
    std::to_string(std::chrono::system_clock::now().time_since_epoch().count());

// arael's log messages go to COLMAP's log, from the first adjuster on:
// its errors and warnings as such, the rest as information (the GPU
// detected and, at log level 3, the per-attempt trace).
void SendAraelLogToColmap() {
  static std::once_flag once;
  std::call_once(once, [] {
    const auto sink = [](const arael::LogLevel level, const char* message) {
      switch (level) {
        case arael::LogLevel::Error:
          LOG(ERROR) << "arael: " << message;
          break;
        case arael::LogLevel::Warn:
          LOG(WARNING) << "arael: " << message;
          break;
        default:
          LOG(INFO) << "arael: " << message;
          break;
      }
    };
    // Each root's interface has the setter.
    colmap_arael::ba_problem::set_log_sink(sink);
#ifdef ARAEL_F32_ENABLED
    colmap_arael::ba_problem_f32::set_log_sink(sink);
#endif
  });
}

// The machine's preferred GPU among the build's runtimes (AraelGpu::AUTO),
// asked once per process; empty without one.
const arael::option<arael::GpuInfo>& DetectedGpu() {
  static const arael::option<arael::GpuInfo> gpu =
      colmap_arael::ba_problem::detect_gpu();
  return gpu;
}

// The sparse backend's options for a solve of `num_images` images (those
// in its config; schur_solve AUTO picks by them).
template <typename M>
typename M::SparseOptions CreateSparseOptions(
    const AraelBundleAdjustmentOptions& options, size_t num_images) {
  typename M::SparseOptions sparse;
  switch (options.schur_policy) {
    case AraelSchurPolicy::AUTO:
      sparse.schur = arael::SchurPolicy::Auto;
      break;
    case AraelSchurPolicy::FORCE:
      sparse.schur = arael::SchurPolicy::Force;
      break;
    case AraelSchurPolicy::NEVER:
      sparse.schur = arael::SchurPolicy::Never;
      break;
  }
  switch (options.schur_grouping) {
    case AraelSchurGrouping::OFF:
      sparse.schur_grouping = arael::SchurGrouping::Off;
      break;
    case AraelSchurGrouping::AUTO:
      sparse.schur_grouping = arael::SchurGrouping::Auto;
      break;
  }
  switch (options.schur_solve) {
    case AraelSchurSolve::FACTORIZE:
    case AraelSchurSolve::AUTO:  // Settled at the end, once the GPU is.
      sparse.schur_solve = arael::SchurMethod::Factorize;
      break;
    case AraelSchurSolve::ITERATIVE:
      sparse.schur_solve = arael::SchurMethod::Iterative;
      break;
    case AraelSchurSolve::ITERATIVE_IMPLICIT:
      sparse.schur_solve = arael::SchurMethod::IterativeImplicit;
      break;
  }
  sparse.cg_tol = options.cg_tol;
  sparse.cg_max_iters = options.max_cg_iterations;
  switch (options.ordering) {
    case AraelOrdering::AUTO:
      sparse.ordering = arael::SolveOrdering::Auto;
      break;
    case AraelOrdering::AMD:
      sparse.ordering = arael::SolveOrdering::Amd;
      break;
    case AraelOrdering::MARGINALIZE_FIRST:
      sparse.ordering = arael::SolveOrdering::MarginalizeFirst;
      break;
    case AraelOrdering::NATURAL:
      sparse.ordering = arael::SolveOrdering::Natural;
      break;
    case AraelOrdering::NESTED_DISSECTION:
      sparse.ordering = arael::SolveOrdering::NestedDissection;
      break;
  }
  const auto mode = [](const AraelRouteMode m) {
    switch (m) {
      case AraelRouteMode::ALWAYS:
        return arael::BlockSupernodalMode::Always;
      case AraelRouteMode::NEVER:
        return arael::BlockSupernodalMode::Never;
      default:
        return arael::BlockSupernodalMode::Auto;
    }
  };
  sparse.block_supernodal = mode(options.block_supernodal);
  switch (options.envelope) {
    case AraelRouteMode::AUTO:
      sparse.envelope = arael::EnvelopeMode::Auto;
      break;
    case AraelRouteMode::ALWAYS:
      sparse.envelope = arael::EnvelopeMode::Always;
      break;
    case AraelRouteMode::NEVER:
      sparse.envelope = arael::EnvelopeMode::Never;
      break;
  }
  sparse.mixed_precision = options.mixed_precision;
  sparse.max_refinements = static_cast<uint32_t>(options.max_refinements);
  sparse.refine_tol = options.refine_tol;
  switch (options.gpu) {
    case AraelGpu::NONE:
      sparse.gpu = arael::GpuBackend::None;
      break;
    case AraelGpu::AUTO:
      if (const auto& gpu = DetectedGpu()) {
        sparse.gpu = gpu->backend;
        sparse.gpu_index = gpu->index;
      } else {
        sparse.gpu = arael::GpuBackend::None;
      }
      break;
    case AraelGpu::CUDA:
      sparse.gpu = arael::GpuBackend::Cuda;
      break;
    case AraelGpu::HIP:
      sparse.gpu = arael::GpuBackend::Hip;
      break;
    case AraelGpu::METAL:
      sparse.gpu = arael::GpuBackend::Metal;
      break;
    case AraelGpu::CPU:
      sparse.gpu = arael::GpuBackend::Cpu;
      break;
  }
  if (options.gpu != AraelGpu::AUTO) {
    sparse.gpu_index = static_cast<uint32_t>(options.gpu_index);
  }
  // With a GPU the envelope route is taken only when asked for by name: it
  // runs on the host, and arael's AUTO weighs it against the host's
  // factorization, not the GPU's.
  if (sparse.gpu != arael::GpuBackend::None &&
      options.envelope == AraelRouteMode::AUTO) {
    sparse.envelope = arael::EnvelopeMode::Never;
  }
  // A GPU without f64 (Metal) factorizes an f64 solve in f32 and refines
  // its steps against the system: mixed precision. Without it the solve
  // cannot run there.
  if (sparse.gpu != arael::GpuBackend::None && !arael::has_f64(sparse.gpu) &&
      !sparse.mixed_precision) {
    sparse.mixed_precision = true;
    LOG_FIRST_N(INFO, 1)
        << "arael bundle adjustment: the GPU has no f64, so its solves "
           "factorize in f32 and refine their steps "
           "(BundleAdjustmentArael.mixed_precision is on)";
  }
  sparse.gpu_assembly = options.gpu_assembly;
  switch (options.gpu_wide) {
    case AraelGpuWide::DEFAULT:
      sparse.gpu_wide = arael::GpuWide::Default;
      break;
    case AraelGpuWide::F64:
      sparse.gpu_wide = arael::GpuWide::F64;
      break;
    case AraelGpuWide::DF32:
      sparse.gpu_wide = arael::GpuWide::Df32;
      break;
  }
  if (options.schur_solve == AraelSchurSolve::AUTO) {
    const bool on_gpu = sparse.gpu != arael::GpuBackend::None;
    const int min_images = on_gpu ? options.min_num_images_iterative_gpu
                                  : options.min_num_images_iterative_cpu;
    if (num_images >= static_cast<size_t>(min_images)) {
      sparse.schur_solve = arael::SchurMethod::Iterative;
      LOG_FIRST_N(INFO, 1)
          << "arael bundle adjustment: " << num_images
          << " images, the reduced system solved by conjugate gradients "
             "(BundleAdjustmentArael.schur_solve AUTO, from "
          << min_images << " images " << (on_gpu ? "on a GPU" : "on the host")
          << ")";
    }
  }
  return sparse;
}

// What a solve did on its GPU, in one line: the device, how much of the
// solve ran there and how it solved.
std::string DescribeGpu(const arael::GpuReport& gpu) {
  std::ostringstream text;
  switch (gpu.backend) {
    case arael::GpuBackend::Cuda:
      text << "cuda";
      break;
    case arael::GpuBackend::Hip:
      text << "hip";
      break;
    case arael::GpuBackend::Metal:
      text << "metal";
      break;
    case arael::GpuBackend::Cpu:
      text << "cpu";
      break;
    default:
      text << "none";
      break;
  }
  text << ":" << gpu.index;
  if (gpu.work == arael::GpuWork::Unused) {
    text << " not used: the solve took a route that runs on the host";
    return text.str();
  }
  text << " " << (gpu.name == nullptr ? "" : gpu.name) << " ("
       << (gpu.target == nullptr ? "" : gpu.target) << "), wide "
       << (gpu.wide == arael::GpuWide::Df32 ? "df32" : "f64") << ", "
       << (gpu.work == arael::GpuWork::Loop ? "assembly, solves and loop"
                                            : "solves");
  switch (gpu.solve) {
    case arael::GpuSolve::Factor:
      text << ", f64 factor";
      break;
    case arael::GpuSolve::FactorF32:
      text << ", f32 factor";
      break;
    case arael::GpuSolve::ConjugateGradients:
      text << ", conjugate gradients";
      break;
    default:
      break;
  }
  if (gpu.f32_system) {
    text << ", f32 system";
  }
  if (gpu.work == arael::GpuWork::Solves && gpu.no_device_form != nullptr &&
      gpu.no_device_form[0] != '\0') {
    text << ", host assembly: " << gpu.no_device_form;
  }
  return text.str();
}

// Keep the names from the solver report in the machine-readable record.
const char* GroupingStatusName(arael::SchurGroupingStatus status) {
  using Status = arael::SchurGroupingStatus;
  switch (status) {
    case Status::Off:
      return "Off";
    case Status::Grouped:
      return "Grouped";
    case Status::NoReduction:
      return "NoReduction";
    case Status::AutomaticPolicy:
      return "AutomaticPolicy";
    case Status::Iterative:
      return "Iterative";
    case Status::ExplicitOrdering:
      return "ExplicitOrdering";
    case Status::MixedPrecision:
      return "MixedPrecision";
    case Status::TooFewKept:
      return "TooFewKept";
    case Status::OddKeptCount:
      return "OddKeptCount";
    case Status::NoCandidates:
      return "NoCandidates";
    case Status::Incomplete:
      return "Incomplete";
    case Status::SharedBlock:
      return "SharedBlock";
    case Status::InvalidEndpoint:
      return "InvalidEndpoint";
    case Status::WidthLimit:
      return "WidthLimit";
    case Status::Cache:
      return "Cache";
    case Status::DeviceLimit:
      return "DeviceLimit";
    case Status::ExtraEdge:
      return "ExtraEdge";
    case Status::MissingEdge:
      return "MissingEdge";
    case Status::DifferentNeighbors:
      return "DifferentNeighbors";
    case Status::NoNeighbors:
      return "NoNeighbors";
    case Status::IndexOverflow:
      return "IndexOverflow";
    case Status::InvalidStructure:
      return "InvalidStructure";
    case Status::Declined:
      return "Declined";
  }
  return "Unknown";
}

// The route in one line: the reduction taken and how the reduced
// system was solved.
std::string DescribePlan(const arael::SchurPlan& plan,
                         const AraelBundleAdjustmentOptions& options) {
  std::ostringstream text;
  if (!plan.reduced) {
    text << "no reduction, sparse Cholesky of " << plan.kept_params
         << " parameters";
    return text.str();
  }
  text << "Schur: " << plan.eliminated_blocks << " points ("
       << plan.eliminated_params << " parameters) eliminated, "
       << plan.kept_params << " kept";
  if (plan.cg_iterations) {
    text << ", "
         << (options.schur_solve == AraelSchurSolve::ITERATIVE_IMPLICIT
                 ? "implicit "
                 : "")
         << "conjugate gradients, " << *plan.cg_iterations << " iterations";
  } else if (plan.envelope) {
    text << ", envelope Cholesky, half-bandwidth " << plan.kept_bandwidth;
  } else if (plan.block_supernodal) {
    text << ", block supernodal Cholesky";
  } else {
    text << ", supernodal Cholesky";
  }
  if (plan.fill_ratio) {
    text << ", fill " << *plan.fill_ratio;
  }
  return text.str();
}

// The helpers of the Ceres backend's position priors
// (bundle_adjustment_ceres.cc), which keeps them to itself.

// The priors with a position, on a camera's image that is in the config.
std::vector<PosePrior> FilterPosePriorsInConfig(
    std::vector<PosePrior> pose_priors, const BundleAdjustmentConfig& config) {
  pose_priors.erase(
      std::remove_if(pose_priors.begin(),
                     pose_priors.end(),
                     [&](const PosePrior& pose_prior) {
                       return !pose_prior.HasPosition() ||
                              pose_prior.corr_data_id.sensor_id.type !=
                                  SensorType::CAMERA ||
                              !config.HasImage(pose_prior.corr_data_id.id);
                     }),
      pose_priors.end());
  return pose_priors;
}

// Whether any frame's rig_from_world pose, rotation included, is variable.
bool HasVariableRigFromWorldPose(const BundleAdjustmentOptions& options,
                                 const BundleAdjustmentConfig& config,
                                 const Reconstruction& reconstruction) {
  return options.refine_rig_from_world &&
         !options.constant_rig_from_world_rotation &&
         std::any_of(config.Images().begin(),
                     config.Images().end(),
                     [&](const image_t image_id) {
                       return !config.HasConstantRigFromWorldPose(
                           reconstruction.Image(image_id).FrameId());
                     });
}

// Returns a normalized reconstruction to metric coordinates.
struct RestoreMetricGuard {
  Reconstruction& reconstruction;
  const std::optional<Sim3d>& normalized_from_metric;
  ~RestoreMetricGuard() {
    if (normalized_from_metric.has_value()) {
      reconstruction.Transform(Inverse(*normalized_from_metric));
    }
  }
};

// The arael model of the Ceres backend's problem: one pose per frame
// with images in the config, one fixed image (its cam_from_world as
// data) per image outside the config that observes a point of the
// problem (the constant-pose residuals of the Ceres backend), one
// camera entity per camera with its intrinsics and, for a camera
// that is not its rig's reference, its pose within the rig, one point
// per observed 3D point. Constant parameters are frozen by their
// optimize flags.
template <typename M>
class AraelBundleAdjuster : public BundleAdjuster {
 public:
  using Scalar = typename M::Scalar;

  AraelBundleAdjuster(const BundleAdjustmentOptions& options,
                      const BundleAdjustmentConfig& config,
                      Reconstruction& reconstruction,
                      const BundleAdjustmentPriors& priors)
      : BundleAdjuster(options, config), reconstruction_(reconstruction) {
    VLOG(2) << "Creating arael bundle adjuster";
    SendAraelLogToColmap();

    // In debug builds only: the check walks every keypoint and track of
    // the whole reconstruction, longer than building a local problem.
    DCHECK(reconstruction.IsValid());

    // As in the Ceres backend: with position priors in use the
    // reconstruction is aligned to them, and centred while the model is
    // built. The model keeps its own copy of the values, in that
    // normalized frame; the reconstruction returns to metric coordinates.
    const std::vector<PosePrior> active_pose_priors =
        AlignToPosePositionPriors(priors.pose_priors);
    if (!active_pose_priors.empty()) {
      normalized_from_metric_ = reconstruction_.Normalize(/*fixed_scale=*/true);
      kind_ = "pose prior bundle adjustment";
    }
    const RestoreMetricGuard restore_guard{reconstruction_,
                                           normalized_from_metric_};

    // The loss as the Ceres backend takes it: the kinds are numbered
    // alike, the weight multiplies the loss.
    const CeresBundleAdjustmentOptions& loss =
        *THROW_CHECK_NOTNULL(options_.ceres);
    THROW_CHECK(IsValidCeresLossFunction(loss.loss_function_type,
                                         loss.loss_function_scale,
                                         loss.loss_function_weight));
    problem_.set_loss(static_cast<uint32_t>(loss.loss_function_type));
    problem_.set_k2(loss.loss_function_scale * loss.loss_function_scale);
    problem_.set_w(loss.loss_function_weight);

    // Warning: AddPointObservationsOutsideConfig assumes that AddImage was
    // called for every image in the config. Do not change the order!
    for (const image_t image_id : config_.Images()) {
      AddImage(image_id);
    }
    for (const point3D_t point3D_id : config_.VariablePoints()) {
      AddPointObservationsOutsideConfig(point3D_id);
    }
    for (const point3D_t point3D_id : config_.ConstantPoints()) {
      AddPointObservationsOutsideConfig(point3D_id);
    }
    AddPointsAndObservations();

    AddPosePositionPriors(active_pose_priors);

    ParameterizeCameras();
    ParameterizeRigsAndFrames();
    ParameterizePoints();

    // Position priors hold the gauge themselves, and a problem without
    // observations has none to hold.
    if (active_pose_priors.empty() && num_observations_ > 0) {
      switch (THROW_CHECK_NOTNULL(options_.arael)->gauge) {
        case AraelGauge::FREE:
          break;
        case AraelGauge::TWO_CAMS_FROM_WORLD:
          FixGaugeWithTwoCamsFromWorld();
          break;
        case AraelGauge::THREE_POINTS:
          FixGaugeWithThreePoints();
          break;
        default:
          LOG(FATAL_THROW) << "Unknown AraelGauge";
      }
    }
  }

  // Aligns the reconstruction to the position priors and returns the
  // priors that take part, or none when the priors are off or cannot be
  // used. As the Ceres backend's.
  std::vector<PosePrior> AlignToPosePositionPriors(
      std::vector<PosePrior> pose_priors) {
    if (!options_.pose_prior.use_position) {
      return {};
    }

    // WGS84 priors to ENU before filtering, so that the ENU origin does
    // not depend on which images are optimized.
    ConvertPosePriorsToENU(pose_priors);
    pose_priors = FilterPosePriorsInConfig(std::move(pose_priors), config_);
    SetPosePriorPositionCovariances(
        options_.pose_prior.position_stddev,
        options_.pose_prior.overwrite_position_covariance,
        pose_priors);
    if (pose_priors.size() < 3) {
      return {};
    }

    if (!HasVariableRigFromWorldPose(options_, config_, reconstruction_)) {
      LOG_IF(WARNING,
             options_.refine_rig_from_world &&
                 options_.constant_rig_from_world_rotation)
          << "Position priors require variable rig_from_world rotations; "
             "ignoring position priors.";
      return {};
    }

    Sim3d metric_from_orig;
    if (!AlignReconstructionToPosePriors(
            reconstruction_,
            pose_priors,
            options_.pose_prior.position_alignment_ransac,
            &metric_from_orig)) {
      LOG(WARNING) << "Alignment w.r.t. prior positions failed";
      return {};
    }
    reconstruction_.Transform(metric_from_orig);
    return pose_priors;
  }

  // The priors on the camera centres, in the normalized frame, under the
  // position priors' loss, which is numbered and scaled as the
  // observations'.
  void AddPosePositionPriors(const std::vector<PosePrior>& active_pose_priors) {
    if (active_pose_priors.empty()) {
      return;
    }
    const CeresBundleAdjustmentOptions& loss =
        *THROW_CHECK_NOTNULL(options_.ceres);
    THROW_CHECK(IsValidCeresLossFunction(loss.prior_position_loss_function_type,
                                         loss.prior_position_loss_scale,
                                         /*weight=*/1.0));
    problem_.set_prior_loss(
        static_cast<uint32_t>(loss.prior_position_loss_function_type));
    problem_.set_prior_k2(loss.prior_position_loss_scale *
                          loss.prior_position_loss_scale);

    const Eigen::Matrix3d scaled_rotation =
        normalized_from_metric_->scale() *
        normalized_from_metric_->rotation().toRotationMatrix();
    for (const PosePrior& pose_prior : active_pose_priors) {
      // The whitening of the prior in the normalized frame: the
      // transposed lower Cholesky factor of its inverse covariance.
      const Eigen::Matrix3d covariance = scaled_rotation *
                                         pose_prior.position_covariance *
                                         scaled_rotation.transpose();
      AddPositionPrior(pose_prior.corr_data_id.id,
                       *normalized_from_metric_ * pose_prior.position,
                       covariance.inverse().llt().matrixL().transpose());
    }
  }

  // A prior on the camera centre of an image: the residual is
  // `sqrt_info * (position - centre)`. As in the Ceres backend, an image
  // whose frame pose and camera-to-rig pose are both constant gets none,
  // and an image without observations is in the problem through its
  // prior alone.
  void AddPositionPrior(const image_t image_id,
                        const Eigen::Vector3d& position,
                        const Eigen::Matrix3d& sqrt_info) {
    const Image& image = reconstruction_.Image(image_id);
    const bool constant_sensor_from_rig =
        image.IsRefInFrame() || !options_.refine_sensor_from_rig ||
        config_.HasConstantSensorFromRigPose(image.CameraPtr()->SensorId());
    const bool constant_rig_from_world =
        !options_.refine_rig_from_world ||
        config_.HasConstantRigFromWorldPose(image.FrameId());
    if (constant_sensor_from_rig && constant_rig_from_world) {
      return;
    }
    // An image without observations has no pose and camera entity yet. Its
    // camera's intrinsics stay constant: no residual reads them.
    CheckSupportedCameraModel(*image.CameraPtr());
    const CameraSlot& camera = AddCamera(image);
    auto pose_it = frame_poses_.find(image.FrameId());
    if (pose_it == frame_poses_.end()) {
      pose_it = frame_poses_
                    .emplace(image.FrameId(),
                             AddPose(image.FramePtr()->RigFromWorld()))
                    .first;
    }
    const uint32_t pose_index = pose_it->second;
    parameterized_image_ids_.insert(image_id);
    if (camera.rig) {
      typename M::RigPositionPrior prior = problem_.rig_priors().push();
      prior.set_pose(problem_.poses().ref_at(pose_index));
      prior.set_cam(problem_.rig_cams().ref_at(camera.index));
      prior.set_prior(arael::vect3<Scalar>::from_eigen(position));
      prior.set_sqrt_info(arael::matrix3<Scalar>::from_eigen(sqrt_info));
    } else {
      typename M::Pose pose = problem_.poses()[pose_index];
      THROW_CHECK(!pose.has_prior())
          << "Duplicate position prior for image " << image_id;
      typename M::PositionPrior prior = pose.make_prior();
      prior.set_prior(arael::vect3<Scalar>::from_eigen(position));
      prior.set_sqrt_info(arael::matrix3<Scalar>::from_eigen(sqrt_info));
    }
    num_position_priors_ += 1;
  }

  std::shared_ptr<BundleAdjustmentSummary> Solve() override {
    if (num_observations_ == 0 && num_position_priors_ == 0) {
      return std::make_shared<BundleAdjustmentSummary>();
    }

    // The model is in the normalized frame: the reconstruction joins it for
    // the solve's results and returns to metric coordinates on every exit.
    if (normalized_from_metric_.has_value()) {
      reconstruction_.Transform(*normalized_from_metric_);
    }
    const RestoreMetricGuard restore_guard{reconstruction_,
                                           normalized_from_metric_};

    auto summary = std::make_shared<AraelBundleAdjustmentSummary>();
    summary->kind = kind_;
    summary->loss = DescribeLossFunction(options_);
    summary->site = options_.report_site;
    CountResidualsAndParameters(&summary->num_residuals,
                                &summary->num_effective_parameters);

    const AraelBundleAdjustmentOptions& arael_options = *options_.arael;
    typename M::LmConfig lm_config = CreateLmConfig<M>(arael_options);
    // The per-phase timing goes into the report and the record; gather it
    // whenever either is written.
    if (options_.print_summary || VLOG_IS_ON(1) ||
        !options_.report_path.empty()) {
      lm_config.gather_timing = true;
    }
    // Asked after every damped attempt, as Ceres asks after every
    // iteration: it counts the attempts that were not accepted, and asks
    // check_if_stopped. On a GPU it reads nothing back.
    AttemptObserver attempts;
    if (options_.check_if_stopped) {
      attempts.check_if_stopped = &options_.check_if_stopped;
    }
    lm_config.observer = &ObserveAttempt<typename M::LmIter>;
    lm_config.observer_user = &attempts;

    typename M::SparseOptions sparse_options =
        CreateSparseOptions<M>(arael_options, config_.NumImages());
    if (sparse_options.schur == arael::SchurPolicy::Force &&
        !HasVariablePoint()) {
      // A forced reduction with nothing to eliminate is an error in
      // arael; a problem with every point constant factors as a whole.
      sparse_options.schur = arael::SchurPolicy::Never;
    }

    // The case of this solve (save_dir), its model saved right before the
    // solve; empty when not saving.
    std::string case_path;

    // The record and the report, on every exit; a failed solve is a
    // record line too.
    const auto finish = [&]() {
      summary->num_factorization_failures = attempts.factorization_failures;
      summary->num_rejected_steps = attempts.rejected_steps;
      if (!case_path.empty()) {
        if (attempts.factorization_failures >=
            arael_options.save_min_failures) {
          const std::string settings =
              case_path.substr(0, case_path.size() - 5) + ".solve.json";
          std::ofstream out(settings);
          out << "{\"precision\": "
              << JsonQuoted(arael_options.precision == AraelPrecision::F32
                                ? "f32"
                                : "f64")
              << ", \"lm\": " << JsonLmConfig(lm_config)
              << ", \"sparse\": " << JsonSparseOptions(sparse_options)
              << ", \"record\": " << summary->JsonRecord() << "}\n";
          g_cases_kept += 1;
          LOG(INFO) << "arael: saved the case " << case_path << " ("
                    << attempts.factorization_failures
                    << " failed factorizations)";
        } else {
          std::remove(case_path.c_str());
        }
      }
      if (!options_.report_path.empty()) {
        AppendBundleAdjustmentRecord(options_.report_path,
                                     summary->JsonRecord());
      }
      if (options_.print_summary || VLOG_IS_ON(1)) {
        LOG(INFO) << summary->BriefReport();
      }
      return summary;
    };

    if (!arael_options.save_dir.empty() &&
        (arael_options.save_max_cases == 0 ||
         g_cases_kept < arael_options.save_max_cases)) {
      std::error_code error;
      std::filesystem::create_directories(arael_options.save_dir, error);
      case_path = (std::filesystem::path(arael_options.save_dir) /
                   (options_.report_site.empty() ? std::string("solve")
                                                 : options_.report_site))
                      .string() +
                  "-" + g_case_tag + "-" + std::to_string(g_case_count++) +
                  ".json";
      if (!problem_.save_json(case_path.c_str())) {
        LOG(WARNING) << "arael: cannot save the case " << case_path << ": "
                     << problem_.last_error();
        case_path.clear();
      }
    }

    typename M::SolveResult result = M::SolveResult::err({});
    try {
      const auto solve_start = std::chrono::steady_clock::now();
      result = problem_.solve_sparse(lm_config, sparse_options);
      summary->wall_time = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - solve_start)
                               .count();
    } catch (const arael::PanicError& error) {
      LOG(ERROR) << "arael bundle adjustment panicked: " << error.what();
      summary->termination_type = BundleAdjustmentTerminationType::FAILURE;
      summary->termination_reason = "failed: panic";
      return finish();
    }

    if (result.is_err()) {
      const typename M::SolveError& error = result.error();
      if (error.failure.kind == arael::SolveFailureKind::SolverUnavailable) {
        // The options ask for what this build or this GPU cannot do: an
        // error of the configuration, as a backend that is not compiled in.
        if (!case_path.empty()) {
          std::remove(case_path.c_str());
        }
        LOG(FATAL_THROW) << "arael bundle adjustment: "
                         << (error.message == nullptr ? "" : error.message)
                         << " (BundleAdjustmentArael.gpu " << arael_options.gpu
                         << "; the build's GPU runtimes are set with "
                            "-DARAEL_GPU)";
      }
      LOG(ERROR) << "arael bundle adjustment failed: "
                 << arael::as_str(error.status) << ": "
                 << (error.message == nullptr ? "" : error.message);
      if (error.partial) {
        FillSummary(*error.partial, summary.get());
      }
      summary->termination_type = BundleAdjustmentTerminationType::FAILURE;
      summary->termination_reason =
          std::string("failed: ") + arael::as_str(error.status) +
          (error.message == nullptr ? "" : std::string(": ") + error.message);
      return finish();
    }

    const typename M::LmResult& lm_result = result.value();
    summary->num_threads = lm_config.num_threads;
    {
      const arael::ThreadReport threads = lm_result.threads();
      summary->sweep_threads = static_cast<int>(threads.sweeps_asked);
      summary->linear_threads = static_cast<int>(threads.linear);
      summary->threads_fell_back = threads.fell_back;
      if (threads.sweeps) {
        summary->assembly_threaded = threads.sweeps->assembly.threaded ? 1 : 0;
        summary->cost_threaded = threads.sweeps->cost.threaded ? 1 : 0;
      }
    }
    if (lm_result.has_timing) {
      const arael::LmTiming& t = lm_result.timing;
      if (t.gpu) {
        summary->time_gpu_assembly = t.gpu->assembly;
        summary->time_gpu_attempts = t.gpu->attempts;
      }
      if (t.setup) {
        const arael::SetupTiming& s = *t.setup;
        summary->time_setup = {{"blocks", s.blocks},
                               {"structure", s.structure},
                               {"gpu_open", s.gpu_open},
                               {"ordering", s.ordering},
                               {"weighing", s.weighing},
                               {"factor", s.factor},
                               {"gpu_plan", s.gpu_plan},
                               {"gpu_layout", s.gpu_layout}};
      }
      summary->has_timing = true;
      summary->time_total = t.total;
      summary->time_assembly = t.assembly;
      summary->time_analysis = t.analysis;
      summary->time_linear_solve = t.linear_solve;
      summary->time_cost = t.cost_eval;
      summary->time_advance = t.advance;
      summary->num_assemblies = t.assembly_count;
      summary->num_linear_solves = t.linear_solve_count;
      VLOG(3) << "arael timing [s]: total " << t.total << ", assembly "
              << t.assembly << " (" << t.assembly_count << ", first "
              << t.first_assembly << "), analysis " << t.analysis
              << ", linear solve " << t.linear_solve << " ("
              << t.linear_solve_count << ", first " << t.first_linear_solve
              << "), cost " << t.cost_eval << " (" << t.cost_eval_count
              << "), advance " << t.advance;
    }
    FillSummary(lm_result, summary.get());
    // A solve stopped through check_if_stopped ends as a Ceres one does.
    if (lm_result.status == arael::LmStatus::ObserverTerminated) {
      summary->termination_type = BundleAdjustmentTerminationType::USER_SUCCESS;
    } else {
      summary->termination_type =
          arael::is_success(lm_result.status)
              ? BundleAdjustmentTerminationType::CONVERGENCE
              : BundleAdjustmentTerminationType::NO_CONVERGENCE;
    }
    summary->termination_reason = arael::as_str(lm_result.status);

    WriteBack();
    return finish();
  }

 private:
  // Per point met: its index among the problem's points (kNone until it
  // has one), its observations in the problem, and once it has an index
  // its track's length.
  struct PointSlot {
    static constexpr uint32_t kNone = UINT32_MAX;
    uint32_t index = kNone;
    uint32_t num_observations = 0;
    uint32_t track_length = 0;
  };

  // The slots of the points met, by point id: a vector over the ids when
  // they are dense enough (a reconstruction numbers its points in order,
  // and filtering leaves gaps), else a hash map.
  class PointSlots {
   public:
    PointSlots(const point3D_t max_id, const size_t num_points) {
      if (max_id < 16 * num_points + 1024) {
        dense_.resize(max_id + 1);
      }
    }
    PointSlot& operator[](const point3D_t id) {
      return dense_.empty() ? sparse_[id] : dense_.at(id);
    }
    const PointSlot* Find(const point3D_t id) const {
      if (!dense_.empty()) {
        return id < dense_.size() ? &dense_[id] : nullptr;
      }
      const auto it = sparse_.find(id);
      return it == sparse_.end() ? nullptr : &it->second;
    }

   private:
    std::vector<PointSlot> dense_;
    FlatHashMap<point3D_t, PointSlot> sparse_;
  };

  struct CameraSlot {
    // A camera with a pose within its rig, held in `rig_cams`; else the
    // rig's reference camera, held in `cams`.
    bool rig = false;
    // Index in its collection.
    uint32_t index = 0;
    // A rig camera: the entity's rig pose is the sensor_from_rig of
    // that rig, written back after the solve.
    rig_t rig_id = kInvalidRigId;
    sensor_t sensor_id;
    // Whether that rig pose is a parameter of the problem.
    bool variable_rig_pose = false;

    bool IsRig() const { return rig; }
  };

  struct FixedImage {
    bool rig = false;
    uint32_t index = 0;
  };

  const CameraSlot& AddCamera(const Image& image) {
    const Camera& camera = *image.CameraPtr();
    const auto it = cameras_.find(camera.camera_id);
    if (it != cameras_.end()) {
      return it->second;
    }

    CameraSlot slot;
    slot.rig = !image.IsRefInFrame();
    slot.rig_id = image.FramePtr()->RigId();
    slot.sensor_id = camera.SensorId();

    if (slot.rig) {
      slot.index = problem_.rig_cams().size();
      auto cam = problem_.rig_cams().push();
      SetIntrinsics(cam, camera);
      SetRigPose<Scalar>(
          cam, image.FramePtr()->RigPtr()->SensorFromRig(slot.sensor_id));
      SetRigPoseOptimize(cam, false);
    } else {
      slot.index = problem_.cams().size();
      SetIntrinsics(problem_.cams().push(), camera);
    }
    return cameras_.emplace(camera.camera_id, slot).first->second;
  }

  // The point's index among the problem's points, given its slot; a
  // point met for the first time gets the next one, and its position
  // waits in point_pos_ for AddPointsAndObservations.
  uint32_t PointIndex(const point3D_t point3D_id, PointSlot& slot) {
    if (slot.index == PointSlot::kNone) {
      const Point3D& point3D = reconstruction_.Point3D(point3D_id);
      slot.index = static_cast<uint32_t>(point_ids_.size());
      slot.track_length = static_cast<uint32_t>(point3D.track.Length());
      point_ids_.push_back(point3D_id);
      point_pos_.push_back(arael::vect3<Scalar>::from_eigen(point3D.xyz));
    }
    return slot.index;
  }

  // Appends a pose holding the frame's rig_from_world, all parameters
  // variable until parameterized.
  uint32_t AddPose(const Rigid3d& rig_from_world) {
    const uint32_t index = problem_.poses().size();
    typename M::Pose pose = problem_.poses().push();
    pose.set_rot(arael::quatern<Scalar>::from_eigen(
        Eigen::Quaterniond(rig_from_world.rotation()).normalized()));
    pose.set_tx(rig_from_world.translation().x());
    pose.set_ty(rig_from_world.translation().y());
    pose.set_tz(rig_from_world.translation().z());
    pose.set_rot_optimize(true);
    pose.set_tx_optimize(true);
    pose.set_ty_optimize(true);
    pose.set_tz_optimize(true);
    return index;
  }

  // The observations of the image `slot` of the pose `pose` (an image of
  // a rig camera when `rig`), for AddPointsAndObservations to add.
  void AddPendingImage(const bool rig,
                       const uint32_t pose,
                       const uint32_t slot,
                       const std::vector<const Point2D*>& observations) {
    PendingImage pending{rig, pose, slot, obs_point_.size(), 0};
    for (const Point2D* point2D : observations) {
      PointSlot& point = points_[point2D->point3D_id];
      point.num_observations += 1;
      obs_point_.push_back(PointIndex(point2D->point3D_id, point));
      obs_px_.push_back(arael::vect2<Scalar>::from_eigen(point2D->xy));
    }
    pending.end = obs_point_.size();
    pending_images_.push_back(pending);
  }

  // The points and the observations collected so far, each collection
  // filled in a few calls: the points with their positions, then per
  // image (and per fixed image) its observations' points and pixels.
  void AddPointsAndObservations() {
    using PointRef = typename M::PointRef;
    auto points = problem_.points();
    const auto np = static_cast<uint32_t>(point_pos_.size());
    const uint32_t first = points.push_many(np);
    THROW_CHECK(points.set_pos(first, point_pos_.data(), np));
    std::vector<PointRef> point_refs(np);
    THROW_CHECK(points.get_refs(first, point_refs.data(), np));
    std::vector<PointRef> refs;
    const auto fill = [&](auto obs, const size_t begin, const size_t end) {
      const auto n = static_cast<uint32_t>(end - begin);
      refs.resize(n);
      for (uint32_t k = 0; k < n; ++k) {
        refs[k] = point_refs[obs_point_[begin + k]];
      }
      const uint32_t at = obs.push_many(n);
      THROW_CHECK(obs.set_point(at, refs.data(), n));
      THROW_CHECK(obs.set_px(at, obs_px_.data() + begin, n));
    };
    for (const PendingImage& p : pending_images_) {
      typename M::Pose pose = problem_.poses()[p.pose];
      if (p.rig) {
        fill(pose.rig_images()[p.slot].obs(), p.begin, p.end);
      } else {
        fill(pose.images()[p.slot].obs(), p.begin, p.end);
      }
    }
    // The observations through fixed images arrive point by point:
    // grouped by their image, in the order they arrived.
    const size_t base = obs_point_.size();
    const auto nf = problem_.fixed_images().size();
    const auto nrf = problem_.rig_fixed_images().size();
    std::vector<size_t> start(nf + nrf + 1, 0);
    for (const PendingFixed& o : pending_fixed_) {
      start[(o.rig ? nf : 0) + o.index + 1] += 1;
    }
    for (size_t k = 0; k < nf + nrf; ++k) {
      start[k + 1] += start[k];
    }
    obs_point_.resize(base + pending_fixed_.size());
    obs_px_.resize(base + pending_fixed_.size());
    std::vector<size_t> at(start.begin(), start.end() - 1);
    for (const PendingFixed& o : pending_fixed_) {
      const size_t k = base + at[(o.rig ? nf : 0) + o.index]++;
      obs_point_[k] = o.point;
      obs_px_[k] = o.px;
    }
    for (uint32_t i = 0; i < nf + nrf; ++i) {
      if (start[i + 1] == start[i]) {
        continue;
      }
      if (i < nf) {
        fill(problem_.fixed_images()[i].obs(),
             base + start[i],
             base + start[i + 1]);
      } else {
        fill(problem_.rig_fixed_images()[i - nf].obs(),
             base + start[i],
             base + start[i + 1]);
      }
    }
    std::vector<PendingImage>().swap(pending_images_);
    std::vector<PendingFixed>().swap(pending_fixed_);
    std::vector<uint32_t>().swap(obs_point_);
    std::vector<arael::vect2<Scalar>>().swap(obs_px_);
    std::vector<arael::vect3<Scalar>>().swap(point_pos_);
  }

  void AddImage(const image_t image_id) {
    const Image& image = reconstruction_.Image(image_id);
    CheckSupportedCameraModel(*image.CameraPtr());

    // The pose and image entities exist only for images with observations.
    std::vector<const Point2D*> observations;
    for (const Point2D& point2D : image.Points2D()) {
      if (!point2D.HasPoint3D() || config_.IsIgnoredPoint(point2D.point3D_id)) {
        continue;
      }
      // In debug builds only: a reconstruction keeps its points at two
      // observations or more, and the check is a lookup per observation.
      DCHECK_GT(reconstruction_.Point3D(point2D.point3D_id).track.Length(), 1);
      if (options_.min_track_length > 0 &&
          static_cast<int>(
              reconstruction_.Point3D(point2D.point3D_id).track.Length()) <
              options_.min_track_length) {
        continue;
      }
      observations.push_back(&point2D);
    }
    if (observations.empty()) {
      return;
    }

    const CameraSlot& camera = AddCamera(image);

    auto pose_it = frame_poses_.find(image.FrameId());
    if (pose_it == frame_poses_.end()) {
      pose_it = frame_poses_
                    .emplace(image.FrameId(),
                             AddPose(image.FramePtr()->RigFromWorld()))
                    .first;
    }
    typename M::Pose pose = problem_.poses()[pose_it->second];

    num_observations_ += observations.size();
    parameterized_camera_ids_.insert(image.CameraId());
    parameterized_image_ids_.insert(image_id);

    if (camera.rig) {
      const uint32_t slot = pose.rig_images().size();
      pose.rig_images().push().set_cam(
          problem_.rig_cams().ref_at(camera.index));
      AddPendingImage(true, pose_it->second, slot, observations);
    } else {
      const uint32_t slot = pose.images().size();
      pose.images().push().set_cam(problem_.cams().ref_at(camera.index));
      AddPendingImage(false, pose_it->second, slot, observations);
    }
  }

  // The observations of a point in images outside the config, through a
  // fixed image holding that image's cam_from_world as data (the Ceres
  // backend's constant-pose residuals). Its camera's intrinsics stay
  // variable if a config image made them so; a camera seen only here is
  // constant.
  void AddPointObservationsOutsideConfig(const point3D_t point3D_id) {
    THROW_CHECK(!config_.IsIgnoredPoint(point3D_id));
    const Point3D& point3D = reconstruction_.Point3D(point3D_id);

    if (options_.min_track_length > 0 &&
        static_cast<int>(point3D.track.Length()) < options_.min_track_length) {
      return;
    }

    PointSlot& point = points_[point3D_id];
    if (point.num_observations == point3D.track.Length()) {
      return;
    }

    for (const TrackElement& track_el : point3D.track.Elements()) {
      if (config_.HasImage(track_el.image_id)) {
        continue;
      }

      point.num_observations += 1;
      num_observations_ += 1;

      const Image& image = reconstruction_.Image(track_el.image_id);
      const FixedImage& fixed = AddFixedImage(image);
      const Point2D& point2D = image.Point2D(track_el.point2D_idx);
      pending_fixed_.push_back(
          PendingFixed{fixed.rig,
                       fixed.index,
                       PointIndex(point2D.point3D_id, point),
                       arael::vect2<Scalar>::from_eigen(point2D.xy)});

      if (parameterized_camera_ids_.insert(image.CameraId()).second) {
        config_.SetConstantCamIntrinsics(image.CameraId());
      }
    }
  }

  template <typename Image, typename CamRef>
  void FillFixedImage(Image img,
                      const CamRef cam_ref,
                      const arael::matrix3<Scalar>& r,
                      const arael::vect3<Scalar>& t) {
    img.set_cam(cam_ref);
    img.set_r(r);
    img.set_t(t);
  }

  const FixedImage& AddFixedImage(const Image& image) {
    const auto it = fixed_images_.find(image.ImageId());
    if (it != fixed_images_.end()) {
      return it->second;
    }
    const CameraSlot& camera = AddCamera(image);
    const Rigid3d cam_from_world = image.CamFromWorld();
    const arael::matrix3<Scalar> r = arael::matrix3<Scalar>::from_eigen(
        cam_from_world.rotation().normalized().toRotationMatrix());
    const arael::vect3<Scalar> t = arael::vect3<Scalar>::from_eigen(
        Eigen::Vector3d(cam_from_world.translation()));
    FixedImage fixed;
    fixed.rig = camera.rig;
    if (camera.rig) {
      fixed.index = problem_.rig_fixed_images().size();
      FillFixedImage(problem_.rig_fixed_images().push(),
                     problem_.rig_cams().ref_at(camera.index),
                     r,
                     t);
    } else {
      fixed.index = problem_.fixed_images().size();
      FillFixedImage(problem_.fixed_images().push(),
                     problem_.cams().ref_at(camera.index),
                     r,
                     t);
    }
    return fixed_images_.emplace(image.ImageId(), fixed).first->second;
  }

  void ParameterizeCameras() {
    const bool constant_camera = !options_.refine_focal_length &&
                                 !options_.refine_principal_point &&
                                 !options_.refine_extra_params;
    for (const camera_t camera_id : parameterized_camera_ids_) {
      const bool constant =
          constant_camera || config_.HasConstantCamIntrinsics(camera_id);
      const bool focal = !constant && options_.refine_focal_length;
      const bool pp = !constant && options_.refine_principal_point;
      const bool extra = !constant && options_.refine_extra_params;
      const CameraSlot& slot = cameras_.at(camera_id);
      const Camera& camera = reconstruction_.Camera(camera_id);
      if (slot.rig) {
        SetIntrinsicsOptimize(
            problem_.rig_cams()[slot.index], camera, focal, pp, extra);
      } else {
        SetIntrinsicsOptimize(
            problem_.cams()[slot.index], camera, focal, pp, extra);
      }
    }
  }

  void SetRigPoseVariable(CameraSlot& slot, const bool variable) {
    THROW_CHECK(slot.IsRig());
    slot.variable_rig_pose = variable;
    SetRigPoseOptimize(problem_.rig_cams()[slot.index], variable);
  }

  void ParameterizeRigsAndFrames() {
    FlatHashSet<rig_t> parameterized_rig_ids;
    FlatHashSet<sensor_t> parameterized_sensor_ids;
    FlatHashSet<frame_t> parameterized_frame_ids;
    for (const image_t image_id : parameterized_image_ids_) {
      const Image& image = reconstruction_.Image(image_id);
      parameterized_rig_ids.insert(image.FramePtr()->RigId());

      const sensor_t sensor_id = image.CameraPtr()->SensorId();
      if (parameterized_sensor_ids.insert(sensor_id).second &&
          !image.IsRefInFrame()) {
        SetRigPoseVariable(
            cameras_.at(image.CameraId()),
            options_.refine_sensor_from_rig &&
                !config_.HasConstantSensorFromRigPose(sensor_id));
      }

      if (parameterized_frame_ids.insert(image.FrameId()).second) {
        const bool variable =
            options_.refine_rig_from_world &&
            !config_.HasConstantRigFromWorldPose(image.FrameId());
        typename M::Pose pose =
            problem_.poses()[frame_poses_.at(image.FrameId())];
        pose.set_rot_optimize(variable &&
                              !options_.constant_rig_from_world_rotation);
        pose.set_tx_optimize(variable);
        pose.set_ty_optimize(variable);
        pose.set_tz_optimize(variable);
      }
    }

    // Without the reference sensor in the problem, the other sensors'
    // poses within the rig are not constrained; keep them constant.
    for (const rig_t rig_id : parameterized_rig_ids) {
      const Rig& rig = reconstruction_.Rig(rig_id);
      if (parameterized_sensor_ids.count(rig.RefSensorId()) != 0) {
        continue;
      }
      for (const auto& [sensor_id, sensor_from_rig] : rig.NonRefSensors()) {
        if (sensor_id.type != SensorType::CAMERA) {
          continue;
        }
        const auto it = cameras_.find(sensor_id.id);
        if (it != cameras_.end()) {
          SetRigPoseVariable(it->second, false);
        }
      }
    }
  }

  void ParameterizePoints() {
    // Per point, whether its position is a parameter, set in one call.
    const auto np = static_cast<uint32_t>(point_ids_.size());
    std::unique_ptr<bool[]> variable(new bool[np]());
    for (uint32_t i = 0; i < np; ++i) {
      const PointSlot& point = points_[point_ids_[i]];
      variable[i] = options_.refine_points3D &&
                    point.track_length == point.num_observations;
    }
    for (const point3D_t point3D_id : config_.ConstantPoints()) {
      const PointSlot* point = points_.Find(point3D_id);
      if (point != nullptr && point->index != PointSlot::kNone) {
        variable[point->index] = false;
      }
    }
    THROW_CHECK(problem_.points().set_pos_optimize(0, variable.get(), np));
  }

  bool IsVariablePose(const frame_t frame_id) const {
    return options_.refine_rig_from_world &&
           !config_.HasConstantRigFromWorldPose(frame_id);
  }

  // A sensor whose pose within the rig is not a parameter: the
  // reference sensor, or one held constant.
  bool IsParameterizedConstSensor(const Image& image) const {
    return image.IsRefInFrame() ||
           !cameras_.at(image.CameraId()).variable_rig_pose;
  }

  void FreezePose(const frame_t frame_id) {
    typename M::Pose pose = problem_.poses()[frame_poses_.at(frame_id)];
    pose.set_rot_optimize(false);
    pose.set_tx_optimize(false);
    pose.set_ty_optimize(false);
    pose.set_tz_optimize(false);
  }

  void FreezePoseTranslationCoord(const frame_t frame_id, const int coord) {
    typename M::Pose pose = problem_.poses()[frame_poses_.at(frame_id)];
    switch (coord) {
      case 0:
        pose.set_tx_optimize(false);
        break;
      case 1:
        pose.set_ty_optimize(false);
        break;
      default:
        pose.set_tz_optimize(false);
        break;
    }
  }

  // Adds the problem's constant points to `fixed_gauge` and returns
  // whether three of them span three dimensions, which holds the gauge.
  bool ConstantPointsHoldGauge(FixedGaugeWithThreePoints* fixed_gauge) {
    for (size_t i = 0; i < point_ids_.size(); ++i) {
      if (!problem_.points()[i].pos_optimize() &&
          fixed_gauge->MaybeAddFixedPoint(
              reconstruction_.Point3D(point_ids_[i]).xyz) &&
          fixed_gauge->num_fixed_points >= 3) {
        return true;
      }
    }
    return false;
  }

  // Holds the gauge with two frames: the pose of the first and one
  // translation coordinate of the second are held constant. Frames the
  // config holds constant count. Nothing is held where three constant
  // points hold the gauge already; without two frames, three points hold
  // it.
  void FixGaugeWithTwoCamsFromWorld() {
    if (!options_.refine_rig_from_world) {
      return;
    }
    FixedGaugeWithThreePoints constant_points;
    if (ConstantPointsHoldGauge(&constant_points)) {
      return;
    }

    const Image* image1 = nullptr;
    const Image* image2 = nullptr;

    // First, search through the already fixed cameras in the problem.
    for (const image_t image_id : parameterized_image_ids_) {
      const Image& image = reconstruction_.Image(image_id);
      if (config_.HasConstantRigFromWorldPose(image.FrameId()) &&
          IsParameterizedConstSensor(image)) {
        if (image1 == nullptr) {
          image1 = &image;
        } else if (image1->FrameId() != image.FrameId()) {
          // Two frames are already fixed.
          return;
        }
      }
    }

    // Otherwise, search through the variable cameras in the problem.
    int frame2_from_world_fixed_dim = 0;
    for (const image_t image_id : parameterized_image_ids_) {
      const Image& image = reconstruction_.Image(image_id);
      if (image1 == nullptr && IsParameterizedConstSensor(image)) {
        image1 = &image;
      } else if (image1 != nullptr && image1->FrameId() != image.FrameId() &&
                 IsParameterizedConstSensor(image) &&
                 IsVariablePose(image.FrameId())) {
        // Fix the largest baseline coordinate; a negligible baseline
        // does not constrain the scale.
        const Eigen::Vector3d baseline =
            (image1->FramePtr()->RigFromWorld() *
             Inverse(image.FramePtr()->RigFromWorld()))
                .translation();
        Eigen::Index max_coeff_idx = 0;
        if (baseline.cwiseAbs().maxCoeff(&max_coeff_idx) > 1e-9) {
          image2 = &image;
          frame2_from_world_fixed_dim = static_cast<int>(max_coeff_idx);
          break;
        }
      }
    }

    if (image1 == nullptr || image2 == nullptr) {
      VLOG(2) << "No two frames to fix the gauge with; fixing it with "
                 "three points.";
      FixGaugeWithThreePoints();
      return;
    }

    if (!config_.HasConstantRigFromWorldPose(image1->FrameId())) {
      FreezePose(image1->FrameId());
    }
    if (!config_.HasConstantRigFromWorldPose(image2->FrameId())) {
      FreezePoseTranslationCoord(image2->FrameId(),
                                 frame2_from_world_fixed_dim);
    }
  }

  // Holds the gauge with three points that span three dimensions; the
  // constant points count towards the three.
  void FixGaugeWithThreePoints() {
    FixedGaugeWithThreePoints fixed_gauge;

    // First check if we already fixed enough points in the problem.
    if (ConstantPointsHoldGauge(&fixed_gauge)) {
      return;
    }

    // Otherwise, fix sufficient points in the problem.
    for (size_t i = 0; i < point_ids_.size(); ++i) {
      typename M::Point point = problem_.points()[i];
      if (point.pos_optimize() &&
          fixed_gauge.MaybeAddFixedPoint(
              reconstruction_.Point3D(point_ids_[i]).xyz)) {
        point.set_pos_optimize(false);
        if (fixed_gauge.num_fixed_points >= 3) {
          return;
        }
      }
    }

    LOG(WARNING)
        << "Failed to fix Gauge due to insufficient number of fixed points: "
        << fixed_gauge.num_fixed_points;
  }

  bool HasVariablePoint() {
    for (auto point : problem_.points()) {
      if (point.pos_optimize()) {
        return true;
      }
    }
    return false;
  }

  // Residuals of the images with at least one variable parameter.
  template <typename ImagesVec, typename CamsVec, typename NumParams>
  void CountImageResiduals(ImagesVec images,
                           CamsVec cams,
                           NumParams num_params,
                           const bool pose_variable,
                           int* num_residuals) {
    for (auto img : images) {
      const bool cam_variable = num_params(cams.get(img.cam())) > 0;
      for (auto obs : img.obs()) {
        if (pose_variable || cam_variable ||
            problem_.points().get(obs.point()).pos_optimize()) {
          *num_residuals += 2;
        }
      }
    }
  }

  // Residuals with at least one variable parameter, and the variable
  // parameters, in the counting of the Ceres backend's reduced problem.
  void CountResidualsAndParameters(int* num_residuals, int* num_parameters) {
    *num_residuals = 0;
    *num_parameters = 0;

    const auto num_cam_params = [](auto cam) {
      return NumIntrinsicParams(cam);
    };
    const auto num_rig_cam_params = [](auto cam) {
      return NumRigCamParams(cam);
    };
    for (auto cam : problem_.cams()) {
      *num_parameters += num_cam_params(cam);
    }
    for (auto cam : problem_.rig_cams()) {
      *num_parameters += num_rig_cam_params(cam);
    }
    for (auto point : problem_.points()) {
      *num_parameters += 3 * point.pos_optimize();
    }

    for (auto pose : problem_.poses()) {
      const int num = kRotationDof * pose.rot_optimize() + pose.tx_optimize() +
                      pose.ty_optimize() + pose.tz_optimize();
      *num_parameters += num;
      const bool pose_variable = num > 0;
      CountImageResiduals(pose.images(),
                          problem_.cams(),
                          num_cam_params,
                          pose_variable,
                          num_residuals);
      CountImageResiduals(pose.rig_images(),
                          problem_.rig_cams(),
                          num_rig_cam_params,
                          pose_variable,
                          num_residuals);
    }

    CountImageResiduals(problem_.fixed_images(),
                        problem_.cams(),
                        num_cam_params,
                        /*pose_variable=*/false,
                        num_residuals);
    CountImageResiduals(problem_.rig_fixed_images(),
                        problem_.rig_cams(),
                        num_rig_cam_params,
                        /*pose_variable=*/false,
                        num_residuals);
    *num_residuals += 3 * static_cast<int>(num_position_priors_);
  }

  void FillSummary(const typename M::LmResult& result,
                   AraelBundleAdjustmentSummary* summary) const {
    if (const auto plan = result.plan()) {
      summary->linear_solver = DescribePlan(*plan, *options_.arael);
      summary->grouping_status = GroupingStatusName(plan->grouping_status);
      summary->grouping_candidates = plan->grouping_candidates;
      summary->grouped_pairs = plan->grouped_pairs;
      summary->grouping_width = plan->grouping_width;
    }
    if (const auto gpu = result.gpu()) {
      summary->gpu = DescribeGpu(*gpu);
      summary->gpu_reserved_bytes = gpu->reserved_bytes;
    }
    summary->num_iterations = static_cast<int>(result.iterations);
    summary->num_accepted_iterations =
        static_cast<int>(result.accepted_iterations);
    // arael sums rho(|r|^2) without Ceres' 1/2.
    summary->initial_cost = 0.5 * result.start_cost;
    summary->final_cost = 0.5 * result.end_cost;
  }

  // Only what the solve could have moved is written back: a constant
  // parameter keeps the reconstruction's value.
  void WriteBack() {
    for (const auto& [frame_id, index] : frame_poses_) {
      typename M::Pose pose = problem_.poses()[index];
      Rigid3d& rig_from_world = reconstruction_.Frame(frame_id).RigFromWorld();
      if (pose.rot_optimize()) {
        rig_from_world.rotation() =
            pose.rot().to_eigen().template cast<double>().normalized();
      }
      if (pose.tx_optimize()) rig_from_world.translation().x() = pose.tx();
      if (pose.ty_optimize()) rig_from_world.translation().y() = pose.ty();
      if (pose.tz_optimize()) rig_from_world.translation().z() = pose.tz();
    }

    for (const auto& [camera_id, slot] : cameras_) {
      Camera& camera = reconstruction_.Camera(camera_id);
      if (slot.rig) {
        auto cam = problem_.rig_cams()[slot.index];
        if (NumIntrinsicParams(cam) > 0) {
          GetIntrinsics(cam, camera);
        }
        if (cam.rot_optimize() || cam.t_optimize()) {
          GetRigPose(
              cam,
              reconstruction_.Rig(slot.rig_id).SensorFromRig(slot.sensor_id));
        }
      } else {
        auto cam = problem_.cams()[slot.index];
        if (NumIntrinsicParams(cam) > 0) {
          GetIntrinsics(cam, camera);
        }
      }
    }

    // The points' positions and flags, read in one call each.
    const auto np = static_cast<uint32_t>(point_ids_.size());
    std::vector<arael::vect3<Scalar>> pos(np);
    std::unique_ptr<bool[]> variable(new bool[np]());
    THROW_CHECK(problem_.points().get_pos(0, pos.data(), np));
    THROW_CHECK(problem_.points().get_pos_optimize(0, variable.get(), np));
    for (uint32_t i = 0; i < np; ++i) {
      if (variable[i]) {
        reconstruction_.Point3D(point_ids_[i]).xyz =
            pos[i].to_eigen().template cast<double>();
      }
    }
  }

  Reconstruction& reconstruction_;
  // The frame the model is in, with position priors in use; empty
  // otherwise, when it is the reconstruction's own.
  std::optional<Sim3d> normalized_from_metric_;
  typename M::Problem problem_;

  std::unordered_map<camera_t, CameraSlot> cameras_;
  std::unordered_map<frame_t, uint32_t> frame_poses_;
  std::unordered_map<image_t, FixedImage> fixed_images_;
  std::vector<point3D_t> point_ids_;
  PointSlots points_{reconstruction_.MaxPoint3DId(),
                     reconstruction_.NumPoints3D()};

  std::set<camera_t> parameterized_camera_ids_;
  std::set<image_t> parameterized_image_ids_;
  size_t num_observations_ = 0;
  size_t num_position_priors_ = 0;
  std::string kind_ = "bundle adjustment";

  // What the construction collects before AddPointsAndObservations adds
  // it: per image, where it is and its run of obs_point_ / obs_px_; the
  // observations through fixed images; per point index, its position.
  struct PendingImage {
    bool rig = false;
    uint32_t pose = 0;
    uint32_t slot = 0;
    size_t begin = 0;
    size_t end = 0;
  };
  struct PendingFixed {
    bool rig = false;
    uint32_t index = 0;
    uint32_t point = 0;
    arael::vect2<Scalar> px;
  };
  std::vector<PendingImage> pending_images_;
  std::vector<PendingFixed> pending_fixed_;
  std::vector<uint32_t> obs_point_;
  std::vector<arael::vect2<Scalar>> obs_px_;
  std::vector<arael::vect3<Scalar>> point_pos_;
};

}  // namespace

std::string AraelBundleAdjustmentSummary::BriefReport() const {
  // Costs as the Ceres report prints them: the root mean square
  // residual in pixels.
  const auto px = [this](const double cost) {
    return num_residuals > 0 ? std::sqrt(cost / num_residuals) : 0.0;
  };
  std::ostringstream report;
  std::string title = kind;
  if (!title.empty()) {
    title[0] = static_cast<char>(std::toupper(title[0]));
  }
  report << title << " report (arael)\n"
         << "    Residuals : " << num_residuals << "\n"
         << "   Parameters : " << num_effective_parameters << "\n"
         << "   Iterations : " << num_iterations << " ("
         << num_accepted_iterations << " accepted, "
         << num_factorization_failures << " not factorized, "
         << num_rejected_steps << " rejected)\n"
         << "         Loss : " << loss << "\n"
         << " Initial cost : " << px(initial_cost) << " [px]\n"
         << "   Final cost : " << px(final_cost) << " [px]\n";
  if (!linear_solver.empty()) {
    report << "       Solver : " << linear_solver << "\n";
  }
  if (!grouping_status.empty()) {
    report << "     Grouping : " << grouping_status << " (" << grouped_pairs
           << " pairs, " << grouping_candidates << " candidates, max width "
           << grouping_width << ")\n";
  }
  if (!gpu.empty()) {
    report << "          GPU : " << gpu << "\n";
  }
  if (has_timing) {
    report << "         Time : " << time_total << " [s] (assembly "
           << time_assembly << ", analysis " << time_analysis
           << ", linear solve " << time_linear_solve << ", cost " << time_cost
           << ")\n";
  }
  report << "  Termination : " << termination_type;
  if (!termination_reason.empty()) {
    report << " (" << termination_reason << ")";
  }
  report << "\n";
  return report.str();
}

std::string AraelBundleAdjustmentSummary::JsonRecord() const {
  std::ostringstream line;
  line << std::setprecision(17);
  line << "{\"backend\": \"arael\", \"kind\": " << JsonQuoted(kind)
       << ", \"site\": " << JsonQuoted(site)
       << ", \"residuals\": " << num_residuals
       << ", \"parameters\": " << num_effective_parameters
       << ", \"iterations\": " << num_iterations
       << ", \"accepted\": " << num_accepted_iterations
       << ", \"factorization_failures\": " << num_factorization_failures
       << ", \"rejected\": " << num_rejected_steps
       << ", \"initial_cost\": " << JsonNumber(initial_cost)
       << ", \"final_cost\": " << JsonNumber(final_cost)
       << ", \"termination\": " << JsonQuoted(termination_reason)
       << ", \"loss\": " << JsonQuoted(loss)
       << ", \"solver\": " << JsonQuoted(linear_solver)
       << ", \"grouping_status\": " << JsonQuoted(grouping_status)
       << ", \"grouping_candidates\": " << grouping_candidates
       << ", \"grouped_pairs\": " << grouped_pairs
       << ", \"grouping_width\": " << grouping_width
       << ", \"threads\": " << num_threads
       << ", \"thread_use\": {\"sweeps\": " << sweep_threads
       << ", \"linear\": " << linear_threads << ", \"assembly_threaded\": "
       << (assembly_threaded < 0 ? "null"
                                 : (assembly_threaded ? "true" : "false"))
       << ", \"cost_threaded\": "
       << (cost_threaded < 0 ? "null" : (cost_threaded ? "true" : "false"))
       << ", \"fell_back\": " << (threads_fell_back ? "true" : "false") << "}"
       << ", \"gpu\": " << JsonQuoted(gpu)
       << ", \"gpu_reserved_bytes\": " << gpu_reserved_bytes
       << ", \"time\": " << JsonNumber(wall_time);
  if (has_timing) {
    line << ", \"timing\": {\"total\": " << JsonNumber(time_total)
         << ", \"assembly\": " << JsonNumber(time_assembly)
         << ", \"assemblies\": " << num_assemblies
         << ", \"analysis\": " << JsonNumber(time_analysis)
         << ", \"linear_solve\": " << JsonNumber(time_linear_solve)
         << ", \"linear_solves\": " << num_linear_solves
         << ", \"cost\": " << JsonNumber(time_cost)
         << ", \"advance\": " << JsonNumber(time_advance)
         << ", \"gpu_assembly\": " << JsonNumber(time_gpu_assembly)
         << ", \"gpu_attempts\": " << JsonNumber(time_gpu_attempts);
    if (!time_setup.empty()) {
      line << ", \"setup\": {";
      for (size_t i = 0; i < time_setup.size(); ++i) {
        line << (i == 0 ? "" : ", ") << JsonQuoted(time_setup[i].first) << ": "
             << JsonNumber(time_setup[i].second);
      }
      line << "}";
    }
    line << "}";
  }
  line << "}";
  return line.str();
}

const std::vector<AraelGpuDevice>& AraelAvailableGpus() {
  static const std::vector<AraelGpuDevice> devices = [] {
    SendAraelLogToColmap();
    std::vector<AraelGpuDevice> devices;
    for (const arael::GpuInfo& gpu :
         colmap_arael::ba_problem::available_gpus()) {
      AraelGpuDevice device;
      switch (gpu.backend) {
        case arael::GpuBackend::Cuda:
          device.gpu = AraelGpu::CUDA;
          break;
        case arael::GpuBackend::Hip:
          device.gpu = AraelGpu::HIP;
          break;
        case arael::GpuBackend::Metal:
          device.gpu = AraelGpu::METAL;
          break;
        default:
          continue;
      }
      device.index = static_cast<int>(gpu.index);
      device.integrated = gpu.integrated;
      device.name = gpu.name;
      devices.push_back(std::move(device));
    }
    return devices;
  }();
  return devices;
}

bool AraelF32Available() {
#ifdef ARAEL_F32_ENABLED
  return true;
#else
  return false;
#endif
}

bool AraelGpuAssembles(const AraelGpu gpu, const AraelPrecision precision) {
  arael::GpuBackend backend = arael::GpuBackend::None;
  switch (gpu) {
    case AraelGpu::NONE:
      return false;
    case AraelGpu::AUTO:
      if (const auto& detected = DetectedGpu()) {
        backend = detected->backend;
      } else {
        return false;
      }
      break;
    case AraelGpu::CUDA:
      backend = arael::GpuBackend::Cuda;
      break;
    case AraelGpu::HIP:
      backend = arael::GpuBackend::Hip;
      break;
    case AraelGpu::METAL:
      backend = arael::GpuBackend::Metal;
      break;
    case AraelGpu::CPU:
      backend = arael::GpuBackend::Cpu;
      break;
  }
  return precision == AraelPrecision::F32 || arael::has_f64(backend);
}

std::unique_ptr<BundleAdjuster> CreateDefaultAraelBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction,
    const BundleAdjustmentPriors& priors) {
  THROW_CHECK(options.arael != nullptr);
  THROW_CHECK(options.arael->Check());
  if (options.arael->precision == AraelPrecision::F32) {
#ifdef ARAEL_F32_ENABLED
    return std::make_unique<AraelBundleAdjuster<ModelF32>>(
        options, config, reconstruction, priors);
#else
    // The options ask for what this build does not have: an error of the
    // configuration, as a GPU runtime that is not compiled in.
    LOG(FATAL_THROW) << "arael bundle adjustment: the single-precision model "
                        "(BundleAdjustmentArael.precision F32) is not "
                        "available: the build includes it with -DARAEL_F32=ON";
#endif
  }
  return std::make_unique<AraelBundleAdjuster<ModelF64>>(
      options, config, reconstruction, priors);
}

std::unique_ptr<BundleAdjuster> CreatePosePriorAraelBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const PosePriorBundleAdjustmentOptions& prior_options,
    const BundleAdjustmentConfig& config,
    std::vector<PosePrior> pose_priors,
    Reconstruction& reconstruction) {
  // The deprecated options onto the solver-agnostic ones, as
  // CreatePosePriorCeresBundleAdjuster does.
  THROW_CHECK(prior_options.Check());
  BundleAdjustmentOptions merged_options = options;
  merged_options.pose_prior.use_position = true;
  merged_options.pose_prior.position_stddev =
      Eigen::Vector3d::Constant(prior_options.prior_position_fallback_stddev);
  merged_options.pose_prior.position_alignment_ransac =
      prior_options.alignment_ransac_options;
  THROW_CHECK_NOTNULL(merged_options.ceres)->prior_position_loss_function_type =
      prior_options.ceres->prior_position_loss_function_type;
  merged_options.ceres->prior_position_loss_scale =
      prior_options.ceres->prior_position_loss_scale;
  BundleAdjustmentPriors priors;
  priors.pose_priors = std::move(pose_priors);
  return CreateDefaultAraelBundleAdjuster(
      merged_options, config, reconstruction, priors);
}

}  // namespace colmap
