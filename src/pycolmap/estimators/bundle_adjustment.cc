// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment.h"

#include "colmap/estimators/bundle_adjustment_arael.h"
#include "colmap/estimators/bundle_adjustment_caspar.h"
#include "colmap/estimators/bundle_adjustment_ceres.h"

#include "pycolmap/helpers.h"
#include "pycolmap/pybind11_extension.h"
#include "pycolmap/utils.h"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

using namespace colmap;
using namespace pybind11::literals;
namespace py = pybind11;

namespace {

class PyBundleAdjuster : public BundleAdjuster,
                         py::trampoline_self_life_support {
 public:
  PyBundleAdjuster(const BundleAdjustmentOptions& options,
                   const BundleAdjustmentConfig& config)
      : BundleAdjuster(options, config) {}

  std::shared_ptr<BundleAdjustmentSummary> Solve() override {
    PYBIND11_OVERRIDE_PURE(
        std::shared_ptr<BundleAdjustmentSummary>, BundleAdjuster, Solve);
  }
};

class PyCeresBundleAdjuster : public CeresBundleAdjuster,
                              py::trampoline_self_life_support {
 public:
  PyCeresBundleAdjuster(const BundleAdjustmentOptions& options,
                        const BundleAdjustmentConfig& config)
      : CeresBundleAdjuster(options, config) {}

  std::shared_ptr<BundleAdjustmentSummary> Solve() override {
    PYBIND11_OVERRIDE_PURE(
        std::shared_ptr<BundleAdjustmentSummary>, CeresBundleAdjuster, Solve);
  }

  std::shared_ptr<ceres::Problem>& Problem() override {
    // Cannot use PYBIND11_OVERRIDE_PURE for reference returns as it creates
    // a temporary. Instead, manually call override and store in member.
    py::gil_scoped_acquire gil;
    py::function override = py::get_override(
        static_cast<const CeresBundleAdjuster*>(this), "problem");
    if (override) {
      auto obj = override();
      problem_ = obj.cast<std::shared_ptr<ceres::Problem>>();
    }
    return problem_;
  }

 private:
  std::shared_ptr<ceres::Problem> problem_;
};

}  // namespace

void BindBundleAdjuster(py::module& m) {
  IsPyceresAvailable();  // Try to import pyceres to populate the docstrings.

  auto PyBundleAdjustmentTerminationType =
      py::enum_<BundleAdjustmentTerminationType>(
          m, "BundleAdjustmentTerminationType")
          .value("CONVERGENCE", BundleAdjustmentTerminationType::CONVERGENCE)
          .value("NO_CONVERGENCE",
                 BundleAdjustmentTerminationType::NO_CONVERGENCE)
          .value("FAILURE", BundleAdjustmentTerminationType::FAILURE)
          .value("USER_SUCCESS", BundleAdjustmentTerminationType::USER_SUCCESS)
          .value("USER_FAILURE", BundleAdjustmentTerminationType::USER_FAILURE);
  AddStringToEnumConstructor(PyBundleAdjustmentTerminationType);

  using BASummary = BundleAdjustmentSummary;
  auto PyBundleAdjustmentSummary =
      py::classh<BASummary>(m, "BundleAdjustmentSummary")
          .def(py::init<>())
          .def_readwrite("termination_type", &BASummary::termination_type)
          .def_readwrite("num_residuals", &BASummary::num_residuals)
          .def("is_solution_usable", &BASummary::IsSolutionUsable)
          .def("brief_report", &BASummary::BriefReport);
  MakeDataclass(PyBundleAdjustmentSummary);

  using CeresBASummary = CeresBundleAdjustmentSummary;
  auto PyCeresBundleAdjustmentSummary =
      py::classh<CeresBASummary, BASummary>(m, "CeresBundleAdjustmentSummary")
          .def(py::init<>())
          .def_readwrite("ceres_summary",
                         &CeresBASummary::ceres_summary,
                         "Full Ceres solver summary.");
  MakeDataclass(PyCeresBundleAdjustmentSummary);

#ifdef CASPAR_ENABLED
  using CasparBASummary = CasparBundleAdjustmentSummary;
  auto PyCasparBundleAdjustmentSummary =
      py::classh<CasparBASummary, BASummary>(m, "CasparBundleAdjustmentSummary")
          .def(py::init<>());
  MakeDataclass(PyCasparBundleAdjustmentSummary);
#endif

#ifdef ARAEL_ENABLED
  using AraelBASummary = AraelBundleAdjustmentSummary;
  auto PyAraelBundleAdjustmentSummary =
      py::classh<AraelBASummary, BASummary>(m, "AraelBundleAdjustmentSummary")
          .def(py::init<>())
          .def_readwrite("kind",
                         &AraelBASummary::kind,
                         "What was solved: \"bundle adjustment\" or \"pose "
                         "prior bundle adjustment\".")
          .def_readwrite("num_effective_parameters",
                         &AraelBASummary::num_effective_parameters)
          .def_readwrite("num_iterations", &AraelBASummary::num_iterations)
          .def_readwrite("num_accepted_iterations",
                         &AraelBASummary::num_accepted_iterations)
          .def_readwrite("num_factorization_failures",
                         &AraelBASummary::num_factorization_failures,
                         "Attempts whose damped system did not factorize.")
          .def_readwrite("num_rejected_steps",
                         &AraelBASummary::num_rejected_steps,
                         "Attempts whose step raised the cost.")
          .def_readwrite("initial_cost", &AraelBASummary::initial_cost)
          .def_readwrite("final_cost", &AraelBASummary::final_cost)
          .def_readwrite("termination_reason",
                         &AraelBASummary::termination_reason)
          .def_readwrite("linear_solver", &AraelBASummary::linear_solver)
          .def_readwrite("grouping_status", &AraelBASummary::grouping_status)
          .def_readwrite("grouping_candidates",
                         &AraelBASummary::grouping_candidates)
          .def_readwrite("grouped_pairs", &AraelBASummary::grouped_pairs)
          .def_readwrite("grouping_width", &AraelBASummary::grouping_width)
          .def_readwrite("loss", &AraelBASummary::loss)
          .def_readwrite("num_threads", &AraelBASummary::num_threads)
          .def_readwrite("gpu",
                         &AraelBASummary::gpu,
                         "What ran on the GPU, one line; empty without one.")
          .def_readwrite("gpu_reserved_bytes",
                         &AraelBASummary::gpu_reserved_bytes,
                         "Capacity of arael's GPU buffer pool in bytes.")
          .def_readwrite("time_gpu_assembly",
                         &AraelBASummary::time_gpu_assembly,
                         "The GPU's own assembly time, in seconds.")
          .def_readwrite("time_gpu_attempts",
                         &AraelBASummary::time_gpu_attempts,
                         "The GPU's own time in the damped attempts, in "
                         "seconds.")
          .def_readwrite("wall_time",
                         &AraelBASummary::wall_time,
                         "Wall time of the solve, in seconds.")
          .def_readwrite("has_timing",
                         &AraelBASummary::has_timing,
                         "Whether the per-phase times below were gathered "
                         "(with a report_path or at log level 3).")
          .def_readwrite("time_total", &AraelBASummary::time_total)
          .def_readwrite("time_assembly", &AraelBASummary::time_assembly)
          .def_readwrite("time_analysis", &AraelBASummary::time_analysis)
          .def_readwrite("time_setup",
                         &AraelBASummary::time_setup,
                         "Where time_analysis went: (part, seconds) in the "
                         "order the parts run.")
          .def_readwrite("time_linear_solve",
                         &AraelBASummary::time_linear_solve)
          .def_readwrite("time_cost", &AraelBASummary::time_cost)
          .def_readwrite("time_advance", &AraelBASummary::time_advance)
          .def_readwrite("num_assemblies", &AraelBASummary::num_assemblies)
          .def_readwrite("num_linear_solves",
                         &AraelBASummary::num_linear_solves)
          .def_readwrite("site", &AraelBASummary::site)
          .def("json_record",
               &AraelBASummary::JsonRecord,
               "The solve as one line of JSON, as written to report_path.");
  MakeDataclass(PyAraelBundleAdjustmentSummary);
#endif

  auto PyBundleAdjustmentBackend =
      py::enum_<BundleAdjustmentBackend>(m, "BundleAdjustmentBackend")
          .value("CERES", BundleAdjustmentBackend::CERES)
          .value("CASPAR", BundleAdjustmentBackend::CASPAR)
          .value("ARAEL", BundleAdjustmentBackend::ARAEL);
  AddStringToEnumConstructor(PyBundleAdjustmentBackend);

  using BACfg = BundleAdjustmentConfig;
  py::classh<BACfg> PyBundleAdjustmentConfig(m, "BundleAdjustmentConfig");
  PyBundleAdjustmentConfig.def(py::init<>())
      .def("num_points", &BACfg::NumPoints)
      .def("num_constant_cam_intrinsics", &BACfg::NumConstantCamIntrinsics)
      .def("num_constant_sensor_from_rig_poses",
           &BACfg::NumConstantSensorFromRigPoses)
      .def("num_constant_rig_from_world_poses",
           &BACfg::NumConstantRigFromWorldPoses)
      .def("num_variable_points", &BACfg::NumVariablePoints)
      .def("num_constant_points", &BACfg::NumConstantPoints)
      .def("num_residuals", &BACfg::NumResiduals, "reconstruction"_a)
      .def("add_image", &BACfg::AddImage, "image_id"_a)
      .def("has_image", &BACfg::HasImage, "image_id"_a)
      .def("remove_image", &BACfg::RemoveImage, "image_id"_a)
      .def("set_constant_cam_intrinsics",
           &BACfg::SetConstantCamIntrinsics,
           "camera_id"_a)
      .def("set_variable_cam_intrinsics",
           &BACfg::SetVariableCamIntrinsics,
           "camera_id"_a)
      .def("has_constant_cam_intrinsics",
           &BACfg::HasConstantCamIntrinsics,
           "camera_id"_a)
      .def("set_constant_sensor_from_rig_pose",
           &BACfg::SetConstantSensorFromRigPose,
           "sensor_id"_a)
      .def("set_variable_sensor_from_rig_pose",
           &BACfg::SetVariableSensorFromRigPose,
           "sensor_id"_a)
      .def("has_constant_sensor_from_rig_pose",
           &BACfg::HasConstantSensorFromRigPose,
           "sensor_id"_a)
      .def("set_constant_rig_from_world_pose",
           &BACfg::SetConstantRigFromWorldPose,
           "frame_id"_a)
      .def("set_variable_rig_from_world_pose",
           &BACfg::SetVariableRigFromWorldPose,
           "frame_id"_a)
      .def("has_constant_rig_from_world_pose",
           &BACfg::HasConstantRigFromWorldPose,
           "frame_id"_a)
      .def("add_variable_point", &BACfg::AddVariablePoint, "point3D_id"_a)
      .def("add_constant_point", &BACfg::AddConstantPoint, "point3D_id"_a)
      .def("has_point", &BACfg::HasPoint, "point3D_id"_a)
      .def("has_variable_point", &BACfg::HasVariablePoint, "point3D_id"_a)
      .def("has_constant_point", &BACfg::HasConstantPoint, "point3D_id"_a)
      .def("remove_variable_point", &BACfg::RemoveVariablePoint, "point3D_id"_a)
      .def("remove_constant_point", &BACfg::RemoveConstantPoint, "point3D_id"_a)
      .def_property_readonly("constant_cam_intrinsics",
                             &BACfg::ConstantCamIntrinsics)
      .def_property_readonly("images", &BACfg::Images)
      .def_property_readonly("variable_points", &BACfg::VariablePoints)
      .def_property_readonly("constant_points", &BACfg::ConstantPoints)
      .def_property_readonly("constant_sensor_from_rig_poses",
                             &BACfg::ConstantSensorFromRigPoses)
      .def_property_readonly("constant_rig_from_world_poses",
                             &BACfg::ConstantRigFromWorldPoses);
  MakeDataclass(PyBundleAdjustmentConfig);

  // Ceres-specific bundle adjustment options
  using CeresBAOpts = CeresBundleAdjustmentOptions;
  auto PyCeresLossFunctionType =
      py::enum_<CeresLossFunctionType>(m, "LossFunctionType")
          .value("TRIVIAL", CeresLossFunctionType::TRIVIAL)
          .value("SOFT_L1", CeresLossFunctionType::SOFT_L1)
          .value("CAUCHY", CeresLossFunctionType::CAUCHY)
          .value("HUBER", CeresLossFunctionType::HUBER)
          .value("GEMAN_MCCLURE", CeresLossFunctionType::GEMAN_MCCLURE);
  AddStringToEnumConstructor(PyCeresLossFunctionType);
  m.def(
      "create_ceres_loss_function",
      [](const CeresLossFunctionType type,
         const double robust_scale,
         const double weight) {
        return std::shared_ptr<ceres::LossFunction>(
            CreateCeresLossFunction(type, robust_scale, weight));
      },
      "loss_function_type"_a,
      "robust_scale"_a,
      "weight"_a = 1.0);

  auto PyCeresBundleAdjustmentOptions =
      py::classh<CeresBAOpts>(m, "CeresBundleAdjustmentOptions")
          .def(py::init<>())
          .def("create_solver_options",
               &CeresBAOpts::CreateSolverOptions,
               "config"_a,
               "problem"_a)
          .def_readwrite("loss_function_type",
                         &CeresBAOpts::loss_function_type,
                         "Loss function types: Trivial (non-robust) and Cauchy "
                         "(robust) loss.")
          .def_readwrite("loss_function_scale",
                         &CeresBAOpts::loss_function_scale,
                         "Scaling factor determines residual at which "
                         "robustification takes place.")
          .def_readwrite("loss_function_weight",
                         &CeresBAOpts::loss_function_weight,
                         "Multiplier applied to the loss function output.")
          .def_readwrite("prior_position_loss_function_type",
                         &CeresBAOpts::prior_position_loss_function_type,
                         "Loss function for prior position residuals.")
          .def_readwrite(
              "prior_position_loss_scale",
              &CeresBAOpts::prior_position_loss_scale,
              "Threshold on the whitened residual for the robust position "
              "prior loss (sqrt of chi2 for 3DOF at 95% = 2.795).")
          .def_readwrite("use_gpu",
                         &CeresBAOpts::use_gpu,
                         "Whether to use Ceres' CUDA linear algebra library, "
                         "if available.")
          .def_readwrite("gpu_index",
                         &CeresBAOpts::gpu_index,
                         "Which GPU to use for solving the problem.")
          .def_readwrite("solver_options",
                         &CeresBAOpts::solver_options,
                         "Options for the Ceres solver. Using this member "
                         "requires having PyCeres installed.")
          .def_readwrite("min_num_images_gpu_solver",
                         &CeresBAOpts::min_num_images_gpu_solver,
                         "Minimum number of images to use the GPU solver.")
          .def_readwrite(
              "min_num_residuals_for_cpu_multi_threading",
              &CeresBAOpts::min_num_residuals_for_cpu_multi_threading,
              "Minimum number of residuals to enable multi-threading. Note "
              "that single-threaded is typically better for small bundle "
              "adjustment problems due to the overhead of threading.")
          .def_readwrite("max_num_images_direct_dense_cpu_solver",
                         &CeresBAOpts::max_num_images_direct_dense_cpu_solver,
                         "Threshold to switch between direct, sparse, and "
                         "iterative solvers.")
          .def_readwrite("max_num_images_direct_sparse_cpu_solver",
                         &CeresBAOpts::max_num_images_direct_sparse_cpu_solver,
                         "Threshold to switch between direct, sparse, and "
                         "iterative solvers.")
          .def_readwrite("max_num_images_direct_dense_gpu_solver",
                         &CeresBAOpts::max_num_images_direct_dense_gpu_solver,
                         "Threshold to switch between direct, sparse, and "
                         "iterative solvers.")
          .def_readwrite("max_num_images_direct_sparse_gpu_solver",
                         &CeresBAOpts::max_num_images_direct_sparse_gpu_solver,
                         "Threshold to switch between direct, sparse, and "
                         "iterative solvers.")
          .def_readwrite(
              "auto_select_solver_type",
              &CeresBAOpts::auto_select_solver_type,
              "Whether to automatically select solver type based on "
              "problem size. When False, uses the linear_solver_type "
              "and preconditioner_type from solver_options directly.")
          .def("check", &CeresBAOpts::Check);
  MakeDataclass(PyCeresBundleAdjustmentOptions);

  // Caspar-specific bundle adjustment options
  using CasparBAOpts = CasparBundleAdjustmentOptions;
  auto PyCasparBundleAdjustmentOptions =
      py::classh<CasparBAOpts>(m, "CasparBundleAdjustmentOptions")
          .def(py::init<>())
          .def_readwrite("solver_iter_max",
                         &CasparBAOpts::solver_iter_max,
                         "Maximum number of Caspar solver iterations.")
          .def_readwrite("pcg_iter_max",
                         &CasparBAOpts::pcg_iter_max,
                         "Maximum number of PCG iterations per solver step.")
          .def_readwrite("diag_init",
                         &CasparBAOpts::diag_init,
                         "Initial diagonal damping value.")
          .def_readwrite("diag_min",
                         &CasparBAOpts::diag_min,
                         "Minimum diagonal damping value.")
          .def_readwrite("diag_scaling_up",
                         &CasparBAOpts::diag_scaling_up,
                         "Diagonal damping increase factor.")
          .def_readwrite("diag_scaling_down",
                         &CasparBAOpts::diag_scaling_down,
                         "Diagonal damping decrease factor.")
          .def_readwrite("diag_exit_value",
                         &CasparBAOpts::diag_exit_value,
                         "Diagonal damping value that triggers termination.")
          .def_readwrite("score_exit_value",
                         &CasparBAOpts::score_exit_value,
                         "Score threshold that triggers termination.")
          .def_readwrite("pcg_rel_error_exit",
                         &CasparBAOpts::pcg_rel_error_exit,
                         "Relative PCG error threshold that triggers exit.")
          .def_readwrite("pcg_rel_score_exit",
                         &CasparBAOpts::pcg_rel_score_exit,
                         "Relative PCG score threshold that triggers exit.")
          .def_readwrite("pcg_rel_decrease_min",
                         &CasparBAOpts::pcg_rel_decrease_min,
                         "Minimum relative PCG decrease.")
          .def_readwrite("solver_rel_decrease_min",
                         &CasparBAOpts::solver_rel_decrease_min,
                         "Minimum relative solver decrease.")
          .def_readwrite("gpu_index",
                         &CasparBAOpts::gpu_index,
                         "Which GPU to use for solving the problem.");
  MakeDataclass(PyCasparBundleAdjustmentOptions);

  // Solver-agnostic pose-prior options for bundle adjustment
  using BAPosePriorOpts = BundleAdjustmentPosePriorOptions;
  auto PyBundleAdjustmentPosePriorOptions =
      py::classh<BAPosePriorOpts>(m, "BundleAdjustmentPosePriorOptions")
          .def(py::init<>())
          .def_readwrite("use_position",
                         &BAPosePriorOpts::use_position,
                         "Whether to use position priors on camera projection "
                         "centers.")
          .def_readwrite(
              "position_stddev",
              &BAPosePriorOpts::position_stddev,
              "Per-axis fallback position standard deviation [m] used when a "
              "PosePrior lacks a finite covariance matrix, or unconditionally "
              "when overwrite_position_covariance is True.")
          .def_readwrite(
              "overwrite_position_covariance",
              &BAPosePriorOpts::overwrite_position_covariance,
              "Whether to ignore per-prior covariances and overwrite them in "
              "memory with diag(position_stddev^2).")
          .def_readwrite(
              "position_alignment_ransac",
              &BAPosePriorOpts::position_alignment_ransac,
              "Sim3 RANSAC options when aligning the reconstruction into the "
              "position-prior coordinate frame.")
          .def("check", &BAPosePriorOpts::Check);
  MakeDataclass(PyBundleAdjustmentPosePriorOptions);

  // arael-specific bundle adjustment options
  auto PyAraelBundleAdjustmentPreset =
      py::enum_<AraelBundleAdjustmentPreset>(m, "AraelBundleAdjustmentPreset")
          .value("DEFAULTS", AraelBundleAdjustmentPreset::DEFAULTS)
          .value("CONSERVATIVE", AraelBundleAdjustmentPreset::CONSERVATIVE)
          .value("WELL_CONDITIONED",
                 AraelBundleAdjustmentPreset::WELL_CONDITIONED)
          .value("ILL_CONDITIONED",
                 AraelBundleAdjustmentPreset::ILL_CONDITIONED);
  AddStringToEnumConstructor(PyAraelBundleAdjustmentPreset);

  auto PyAraelSchurPolicy = py::enum_<AraelSchurPolicy>(m, "AraelSchurPolicy")
                                .value("AUTO", AraelSchurPolicy::AUTO)
                                .value("FORCE", AraelSchurPolicy::FORCE)
                                .value("NEVER", AraelSchurPolicy::NEVER);
  AddStringToEnumConstructor(PyAraelSchurPolicy);

  auto PyAraelSchurGrouping =
      py::enum_<AraelSchurGrouping>(m, "AraelSchurGrouping")
          .value("OFF", AraelSchurGrouping::OFF)
          .value("AUTO", AraelSchurGrouping::AUTO);
  AddStringToEnumConstructor(PyAraelSchurGrouping);

  auto PyAraelSchurSolve =
      py::enum_<AraelSchurSolve>(m, "AraelSchurSolve")
          .value("FACTORIZE", AraelSchurSolve::FACTORIZE)
          .value("ITERATIVE", AraelSchurSolve::ITERATIVE)
          .value("ITERATIVE_IMPLICIT", AraelSchurSolve::ITERATIVE_IMPLICIT)
          .value("AUTO", AraelSchurSolve::AUTO);
  AddStringToEnumConstructor(PyAraelSchurSolve);

  auto PyAraelOrdering =
      py::enum_<AraelOrdering>(m, "AraelOrdering")
          .value("AUTO", AraelOrdering::AUTO)
          .value("AMD", AraelOrdering::AMD)
          .value("MARGINALIZE_FIRST", AraelOrdering::MARGINALIZE_FIRST)
          .value("NATURAL", AraelOrdering::NATURAL)
          .value("NESTED_DISSECTION", AraelOrdering::NESTED_DISSECTION);
  AddStringToEnumConstructor(PyAraelOrdering);

  auto PyAraelRouteMode = py::enum_<AraelRouteMode>(m, "AraelRouteMode")
                              .value("AUTO", AraelRouteMode::AUTO)
                              .value("ALWAYS", AraelRouteMode::ALWAYS)
                              .value("NEVER", AraelRouteMode::NEVER);
  AddStringToEnumConstructor(PyAraelRouteMode);

  auto PyAraelGpu = py::enum_<AraelGpu>(m, "AraelGpu")
                        .value("NONE", AraelGpu::NONE)
                        .value("AUTO", AraelGpu::AUTO)
                        .value("CUDA", AraelGpu::CUDA)
                        .value("HIP", AraelGpu::HIP)
                        .value("METAL", AraelGpu::METAL)
                        .value("CPU", AraelGpu::CPU);
  AddStringToEnumConstructor(PyAraelGpu);

  auto PyAraelGpuWide = py::enum_<AraelGpuWide>(m, "AraelGpuWide")
                            .value("DEFAULT", AraelGpuWide::DEFAULT)
                            .value("F64", AraelGpuWide::F64)
                            .value("DF32", AraelGpuWide::DF32);
  AddStringToEnumConstructor(PyAraelGpuWide);

  auto PyAraelPrecision = py::enum_<AraelPrecision>(m, "AraelPrecision")
                              .value("F64", AraelPrecision::F64)
                              .value("F32", AraelPrecision::F32);
  AddStringToEnumConstructor(PyAraelPrecision);

  auto PyAraelDriver = py::enum_<AraelDriver>(m, "AraelDriver")
                           .value("PRESET", AraelDriver::PRESET)
                           .value("NIELSEN", AraelDriver::NIELSEN);
  AddStringToEnumConstructor(PyAraelDriver);

  auto PyAraelGauge =
      py::enum_<AraelGauge>(m, "AraelGauge")
          .value("FREE", AraelGauge::FREE)
          .value("TWO_CAMS_FROM_WORLD", AraelGauge::TWO_CAMS_FROM_WORLD)
          .value("THREE_POINTS", AraelGauge::THREE_POINTS);
  AddStringToEnumConstructor(PyAraelGauge);

  using AraelBAOpts = AraelBundleAdjustmentOptions;
  auto PyAraelBundleAdjustmentOptions =
      py::classh<AraelBAOpts>(m, "AraelBundleAdjustmentOptions")
          .def(py::init<>())
          .def_readwrite("preset",
                         &AraelBAOpts::preset,
                         "Damping and termination preset of arael's LM.")
          .def_readwrite("driver",
                         &AraelBAOpts::driver,
                         "The damping schedule on top of the preset: the "
                         "preset's own, or Nielsen's gain-ratio driver "
                         "(the default).")
          .def_readwrite("initial_lambda",
                         &AraelBAOpts::initial_lambda,
                         "Initial LM damping; a non-positive value keeps "
                         "the preset's.")
          .def_readwrite("gauge",
                         &AraelBAOpts::gauge,
                         "How the gauge is held: by two frames, by three "
                         "points, or not at all (free, as in the Ceres "
                         "backend). The incremental mapper's local bundle "
                         "adjustment uses THREE_POINTS in place of "
                         "TWO_CAMS_FROM_WORLD.")
          .def_readwrite("lambda_floor",
                         &AraelBAOpts::lambda_floor,
                         "The damping LM never goes below; a non-positive "
                         "value keeps the preset's, which is no floor. A "
                         "free gauge needs one (the Ceres backend's is "
                         "1e-8).")
          .def_readwrite("max_num_iterations",
                         &AraelBAOpts::max_num_iterations,
                         "Maximum number of LM iterations.")
          .def_readwrite("num_threads",
                         &AraelBAOpts::num_threads,
                         "Threads for every stage of the solve; -1 uses "
                         "every core.")
          .def_readwrite("rel_precision",
                         &AraelBAOpts::rel_precision,
                         "Relative cost improvement below which an accepted "
                         "step counts as small; a non-positive value keeps "
                         "the preset's.")
          .def_readwrite("patience",
                         &AraelBAOpts::patience,
                         "Consecutive small steps that end the solve; a "
                         "non-positive value keeps the preset's.")
          .def_readwrite("min_diagonal",
                         &AraelBAOpts::min_diagonal,
                         "Floor under the damping scale of a parameter with "
                         "no curvature, so it stays put instead of ending "
                         "the solve; non-positive leaves the floor off.")
          .def_readwrite("schur_policy",
                         &AraelBAOpts::schur_policy,
                         "Whether each step eliminates the points before "
                         "factorizing: AUTO by analysis, FORCE, NEVER.")
          .def_readwrite("schur_grouping",
                         &AraelBAOpts::schur_grouping,
                         "AUTO lets arael group compatible pose and camera "
                         "blocks in direct Schur solves. OFF keeps them separate.")
          .def_readwrite("schur_solve",
                         &AraelBAOpts::schur_solve,
                         "How the reduced camera system is solved: "
                         "factorized, or conjugate gradients on the "
                         "assembled or the implicit reduced system, or "
                         "AUTO: factorized below an image count, conjugate "
                         "gradients from it.")
          .def_readwrite("min_num_images_iterative_cpu",
                         &AraelBAOpts::min_num_images_iterative_cpu,
                         "Image count from which schur_solve AUTO solves "
                         "the reduced system by conjugate gradients on "
                         "the host; unused by the other schur_solve values.")
          .def_readwrite("min_num_images_iterative_gpu",
                         &AraelBAOpts::min_num_images_iterative_gpu,
                         "Image count from which schur_solve AUTO solves "
                         "the reduced system by conjugate gradients on "
                         "a GPU; unused by the other schur_solve values.")
          .def_readwrite("cg_tol",
                         &AraelBAOpts::cg_tol,
                         "Conjugate-gradient tolerance: the fraction of its "
                         "starting value the preconditioned residual "
                         "r^T M^-1 r falls to.")
          .def_readwrite("max_cg_iterations",
                         &AraelBAOpts::max_cg_iterations,
                         "Iteration cap of the conjugate-gradient solves.")
          .def_readwrite("ordering",
                         &AraelBAOpts::ordering,
                         "Elimination ordering of the factorized system.")
          .def_readwrite("block_supernodal",
                         &AraelBAOpts::block_supernodal,
                         "The supernodal block Cholesky for the reduced "
                         "system: by analysis, always, never.")
          .def_readwrite("envelope",
                         &AraelBAOpts::envelope,
                         "The envelope (banded) factorization of the reduced "
                         "system: by analysis, always, never.")
          .def_readwrite("precision",
                         &AraelBAOpts::precision,
                         "The model's scalar: F64, or F32 with the "
                         "parameters, the data and the derivatives in f32 and "
                         "each residual's value computed in f64. F32 needs a "
                         "build with the single-precision model "
                         "(arael_f32_available).")
          .def_readwrite("mixed_precision",
                         &AraelBAOpts::mixed_precision,
                         "Factor the reduced system in single precision and "
                         "refine each damped solve; on a GPU it also sets "
                         "the precision of the system the GPU solves.")
          .def_readwrite("max_refinements",
                         &AraelBAOpts::max_refinements,
                         "Refinement steps at most per damped solve, under "
                         "mixed_precision.")
          .def_readwrite("refine_tol",
                         &AraelBAOpts::refine_tol,
                         "Relative residual the refinement stops at, under "
                         "mixed_precision.")
          .def_readwrite("gpu",
                         &AraelBAOpts::gpu,
                         "The GPU to solve on: NONE (the host), AUTO (the "
                         "machine's preferred one), or a runtime by name.")
          .def_readwrite("gpu_index",
                         &AraelBAOpts::gpu_index,
                         "The GPU of that runtime; unused by AUTO.")
          .def_readwrite("gpu_assembly",
                         &AraelBAOpts::gpu_assembly,
                         "Whether the GPU also assembles and runs the LM "
                         "loop; off, the host assembles.")
          .def_readwrite("gpu_wide",
                         &AraelBAOpts::gpu_wide,
                         "The GPU's wide scalar: DEFAULT, F64 or DF32.")
          .def_readwrite("save_dir",
                         &AraelBAOpts::save_dir,
                         "Directory the solves save their cases to (the "
                         "model before the solve as JSON, and its settings "
                         "and record); empty for none.")
          .def_readwrite("save_min_failures",
                         &AraelBAOpts::save_min_failures,
                         "Failed factorizations a solve needs for its case "
                         "to be kept; 0 keeps every solve.")
          .def_readwrite("save_max_cases",
                         &AraelBAOpts::save_max_cases,
                         "Cases a process keeps at most; 0 for no limit.")
          .def("check", &AraelBAOpts::Check);
  MakeDataclass(PyAraelBundleAdjustmentOptions);

#ifdef ARAEL_ENABLED
  auto PyAraelGpuDevice =
      py::classh<AraelGpuDevice>(m, "AraelGpuDevice")
          .def(py::init<>())
          .def_readwrite("gpu",
                         &AraelGpuDevice::gpu,
                         "The GPU's runtime, as "
                         "AraelBundleAdjustmentOptions.gpu names it.")
          .def_readwrite("index",
                         &AraelGpuDevice::index,
                         "The GPU within its runtime, as "
                         "AraelBundleAdjustmentOptions.gpu_index names it.")
          .def_readwrite("integrated",
                         &AraelGpuDevice::integrated,
                         "Whether it shares the host's memory: an integrated "
                         "GPU.")
          .def_readwrite("name",
                         &AraelGpuDevice::name,
                         "The device's name, as its driver reports it.");
  MakeDataclass(PyAraelGpuDevice);

  m.def(
      "arael_available_gpus",
      []() { return AraelAvailableGpus(); },
      "The machine's GPUs among the runtimes arael was built with, the one "
      "AraelGpu.AUTO solves on first; empty without one.");

  m.def(
      "arael_f32_available",
      []() { return AraelF32Available(); },
      "Whether the build has arael's single-precision model, which "
      "AraelBundleAdjustmentOptions.precision F32 needs.");
#endif

  // Solver-agnostic bundle adjustment options
  using BAOpts = BundleAdjustmentOptions;
  auto PyBundleAdjustmentOptions =
      py::classh<BAOpts>(m, "BundleAdjustmentOptions")
          .def(py::init<>())
          .def_readwrite("refine_focal_length",
                         &BAOpts::refine_focal_length,
                         "Whether to refine the focal length parameter group.")
          .def_readwrite(
              "refine_principal_point",
              &BAOpts::refine_principal_point,
              "Whether to refine the principal point parameter group.")
          .def_readwrite("refine_extra_params",
                         &BAOpts::refine_extra_params,
                         "Whether to refine the extra parameter group.")
          .def_readwrite("refine_rig_from_world",
                         &BAOpts::refine_rig_from_world,
                         "Whether to refine the frame from world extrinsic "
                         "parameter group.")
          .def_readwrite("refine_sensor_from_rig",
                         &BAOpts::refine_sensor_from_rig,
                         "Whether to refine the sensor from rig extrinsic "
                         "parameter group.")
          .def_readwrite("constant_rig_from_world_rotation",
                         &BAOpts::constant_rig_from_world_rotation,
                         "Whether to keep the rotation component of "
                         "rig_from_world constant. Only takes effect when "
                         "refine_rig_from_world is true.")
          .def_readwrite("refine_points3D",
                         &BAOpts::refine_points3D,
                         "Whether to refine 3D points.")
          .def_readwrite("min_track_length",
                         &BAOpts::min_track_length,
                         "Minimum track length for a 3D point.")
          .def_readwrite("pose_prior",
                         &BAOpts::pose_prior,
                         "Pose-prior bundle adjustment options.")
          .def_readwrite("print_summary",
                         &BAOpts::print_summary,
                         "Whether to print a final summary.")
          .def_readwrite("report_path",
                         &BAOpts::report_path,
                         "Path of a file every solve appends one line of "
                         "JSON to; empty for none.")
          .def_readwrite("backend",
                         &BAOpts::backend,
                         "Solver backend to use for bundle adjustment.")
          .def_readwrite("ceres",
                         &BAOpts::ceres,
                         "Ceres-specific bundle adjustment options.")
          .def_readwrite("caspar",
                         &BAOpts::caspar,
                         "Caspar-specific bundle adjustment options.")
          .def_readwrite("arael",
                         &BAOpts::arael,
                         "arael-specific bundle adjustment options.")
          .def("check", &BAOpts::Check);
  MakeDataclass(PyBundleAdjustmentOptions);

  auto PyBundleAdjustmentPriors =
      py::classh<BundleAdjustmentPriors>(m, "BundleAdjustmentPriors")
          .def(py::init<>())
          .def_readwrite(
              "pose_priors",
              &BundleAdjustmentPriors::pose_priors,
              py::return_value_policy::copy,
              "Pose priors on sensors. WGS84 position priors are converted in "
              "memory to a local ENU frame anchored at the first finite WGS84 "
              "prior. Note: the getter returns a copy; assign the list as a "
              "whole (e.g. `priors.pose_priors = [...]` or "
              "`BundleAdjustmentPriors(pose_priors=...)`) rather than mutating "
              "it in place via `.append()`.");
  MakeDataclass(PyBundleAdjustmentPriors);

  // Deprecated Ceres-specific pose prior bundle adjustment options
  using CeresPosePriorBAOpts = CeresPosePriorBundleAdjustmentOptions;
  auto PyCeresPosePriorBundleAdjustmentOptions =
      py::classh<CeresPosePriorBAOpts>(m,
                                       "CeresPosePriorBundleAdjustmentOptions")
          .def(py::init<>())
          .def_readwrite(
              "prior_position_loss_function_type",
              &CeresPosePriorBAOpts::prior_position_loss_function_type,
              "Loss function for prior position loss.")
          .def_readwrite("prior_position_loss_scale",
                         &CeresPosePriorBAOpts::prior_position_loss_scale,
                         "Threshold on the residual for the robust loss (sqrt "
                         "of chi2 for 3DOF at 95% = 2.795).")
          .def("check", &CeresPosePriorBAOpts::Check);
  MakeDataclass(PyCeresPosePriorBundleAdjustmentOptions);

  // Deprecated solver-agnostic pose prior bundle adjustment options
  using PosePriorBAOpts = PosePriorBundleAdjustmentOptions;
  auto PyPosePriorBundleAdjustmentOptions =
      py::classh<PosePriorBAOpts>(m, "PosePriorBundleAdjustmentOptions")
          .def(py::init<>())
          .def_readwrite(
              "prior_position_fallback_stddev",
              &PosePriorBAOpts::prior_position_fallback_stddev,
              "Fallback if no prior position covariance is provided.")
          .def_readwrite("alignment_ransac",
                         &PosePriorBAOpts::alignment_ransac_options,
                         "RANSAC options for Sim3 alignment.")
          .def_readwrite("ceres",
                         &PosePriorBAOpts::ceres,
                         "Ceres-specific pose prior bundle adjustment options.")
          .def("check", &PosePriorBAOpts::Check);
  MakeDataclass(PyPosePriorBundleAdjustmentOptions);

  py::classh<BundleAdjuster, PyBundleAdjuster>(m, "BundleAdjuster")
      .def(py::init([](const BundleAdjustmentOptions& options,
                       const BundleAdjustmentConfig& config) {
             return new PyBundleAdjuster(options, config);
           }),
           "options"_a,
           "config"_a)
      .def("solve", &BundleAdjuster::Solve)
      .def_property_readonly("options", &BundleAdjuster::Options)
      .def_property_readonly("config", &BundleAdjuster::Config);

  py::classh<CeresBundleAdjuster, BundleAdjuster, PyCeresBundleAdjuster>(
      m, "CeresBundleAdjuster")
      .def(py::init([](const BundleAdjustmentOptions& options,
                       const BundleAdjustmentConfig& config) {
             return new PyCeresBundleAdjuster(options, config);
           }),
           "options"_a,
           "config"_a)
      .def_property_readonly(
          "problem",
          &CeresBundleAdjuster::Problem,
          "Underlying Ceres Problem. When `normalized_from_metric` is not "
          "None, residuals are constructed in that internally normalized "
          "frame while `reconstruction` holds metric parameter values outside "
          "`solve()`; custom residuals must map metric constants with "
          "`normalized_from_metric`, and `problem` must not be solved directly "
          "on metric parameters or passed to "
          "`estimate_ba_covariance_from_problem`.")
      .def_property_readonly(
          "normalized_from_metric",
          &CeresBundleAdjuster::NormalizedFromMetric,
          "Similarity transform from metric reconstruction coordinates to the "
          "internal normalized solver frame when metric priors are active, or "
          "None otherwise.");

  // The adjusters reference the reconstruction, so they must keep it alive.
  m.def(
      "create_default_bundle_adjuster",
      CreateDefaultBundleAdjuster,
      "options"_a,
      "config"_a,
      "reconstruction"_a,
      py::arg_v("priors", BundleAdjustmentPriors(), "BundleAdjustmentPriors()"),
      py::keep_alive<0, 3>(),
      "Create a bundle adjuster. If options.pose_prior.use_position is "
      "enabled and the position priors are usable, the reconstruction is "
      "aligned to them at construction.");

  m.def(
      "create_default_ceres_bundle_adjuster",
      CreateDefaultCeresBundleAdjuster,
      "options"_a,
      "config"_a,
      "reconstruction"_a,
      py::arg_v("priors", BundleAdjustmentPriors(), "BundleAdjustmentPriors()"),
      py::keep_alive<0, 3>(),
      "Create a Ceres bundle adjuster. If options.pose_prior.use_position is "
      "enabled and the position priors are usable, the reconstruction is "
      "aligned to them at construction.");

  m.def("create_pose_prior_bundle_adjuster",
        CreatePosePriorBundleAdjuster,
        "options"_a,
        "prior_options"_a,
        "config"_a,
        "pose_priors"_a,
        "reconstruction"_a,
        py::keep_alive<0, 5>(),
        "Deprecated: use create_default_bundle_adjuster with "
        "options.pose_prior.use_position and BundleAdjustmentPriors instead.");

  m.def("create_pose_prior_ceres_bundle_adjuster",
        CreatePosePriorCeresBundleAdjuster,
        "options"_a,
        "prior_options"_a,
        "config"_a,
        "pose_priors"_a,
        "reconstruction"_a,
        py::keep_alive<0, 5>(),
        "Deprecated: use create_default_ceres_bundle_adjuster with "
        "options.pose_prior.use_position and BundleAdjustmentPriors instead.");
}
