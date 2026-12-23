// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/util/enum_utils.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace colmap {

// A selected device failed before arael could return a solution.
class AraelDeviceError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// arael's Levenberg-Marquardt presets: damping driver, termination
// tolerances and iteration defaults tuned for a class of problems.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelBundleAdjustmentPreset,
                                0,
                                DEFAULTS,
                                CONSERVATIVE,
                                WELL_CONDITIONED,
                                ILL_CONDITIONED);

// The damping schedule: the preset's own, or Nielsen's gain-ratio
// driver on the preset's other settings. On a poor start the fixed
// ladder of the other presets can reject every other step where the
// gain-ratio driver holds its steps; near a solution the two take the
// same iterations.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelDriver, 0, PRESET, NIELSEN);

// How the adjuster holds the gauge, the 7-DoF similarity freedom of a
// problem that nothing else holds in place. FREE leaves it free, as the
// Ceres backend does; then lambda_floor regularizes it.
// TWO_CAMS_FROM_WORLD holds one frame's pose and one translation
// coordinate of a second constant, and falls back to THREE_POINTS without
// two such frames. THREE_POINTS holds three points constant, unless three
// constant points span three dimensions already.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(
    AraelGauge, 0, FREE, TWO_CAMS_FROM_WORLD, THREE_POINTS);

// Whether each LM step eliminates the points (a Schur complement)
// before factorizing: AUTO lets arael's analysis decide, FORCE and
// NEVER settle it.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelSchurPolicy, 0, AUTO, FORCE, NEVER);

// Whether arael may combine a pose and its private camera parameters
// in one block of the reduced system.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelSchurGrouping, 0, OFF, AUTO);

// How the reduced camera system is solved: factorized, or by
// preconditioned conjugate gradients on the assembled reduced system
// or on its implicit form, or AUTO: factorized below an image count,
// ITERATIVE from it. The iterative choices need a reduction.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(
    AraelSchurSolve, 0, FACTORIZE, ITERATIVE, ITERATIVE_IMPLICIT, AUTO);

// Elimination ordering of the factorized system.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(
    AraelOrdering, 0, AUTO, AMD, MARGINALIZE_FIRST, NATURAL, NESTED_DISSECTION);

// A route arael picks by analysis unless told otherwise.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelRouteMode, 0, AUTO, ALWAYS, NEVER);

// The GPU a solve runs on: none (the host), the machine's preferred one
// among the runtimes the build has (AUTO), or a runtime by name. CPU is
// arael's CPU device, which runs the GPU kernels on the host, for tests.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelGpu, 0, NONE, AUTO, CUDA, HIP, METAL, CPU);

// The scalar a GPU computes the model's values in: the GPU's default
// (df32 on Metal, else f64), f64, or df32 (two f32 whose sum is the
// value, about 48 bits, in f32 arithmetic).
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelGpuWide, 0, DEFAULT, F64, DF32);

// The model's scalar: F64, F32 with the parameters, the data and the
// derivatives in f32 and each residual's value computed in f64, or AUTO:
// F32 for a solve on a GPU, F64 on the host (ResolveAraelPrecision).
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelPrecision, 0, AUTO, F64, F32);

// arael-specific bundle adjustment options.
struct AraelBundleAdjustmentOptions {
  // arael's damping and termination preset. Bundle adjustment starts
  // from a good estimate, where the well-conditioned preset converges
  // in the fewest iterations.
  AraelBundleAdjustmentPreset preset =
      AraelBundleAdjustmentPreset::WELL_CONDITIONED;

  // The damping schedule on top of the preset.
  AraelDriver driver = AraelDriver::NIELSEN;

  // Initial LM damping; a non-positive value keeps the preset's.
  double initial_lambda = -1.0;

  // How the gauge is held: free, as in the Ceres backend, by default. The
  // incremental mapper's local bundle adjustment uses its own
  // (IncrementalPipelineOptions::ba_local_gauge, three points). Position
  // priors in use hold the gauge themselves.
  AraelGauge gauge = AraelGauge::FREE;

  // The damping LM never goes below. A non-positive value keeps the
  // preset's (no floor in the f64 model, the f32 epsilon in the f32
  // model), and with a FREE gauge sets the Ceres backend's, 1e-8 (its
  // max_trust_region_radius of 1e8): a free gauge needs one. With a FREE
  // gauge the f32 model (precision) takes 1e-5, since an f32
  // factorization does not resolve 1e-8.
  double lambda_floor = -1.0;

  // Maximum number of LM iterations.
  int max_num_iterations = 100;

  // Relative cost improvement below which an accepted step counts as
  // small (arael's rel_precision). The presets' 1e-4 stops a step
  // short of the Ceres backend's optimum; 1e-6 reaches it at the cost
  // of at most one more iteration. A non-positive value keeps the
  // preset's.
  double rel_precision = 1e-6;

  // Consecutive small steps (rel_precision) that end the solve; a
  // non-positive value keeps the preset's (1 for WELL_CONDITIONED).
  int patience = -1;

  // Floor under the damping scale of a parameter with no curvature
  // (a point every observation of which is zeroed), so it stays put
  // instead of ending the solve; the Ceres backend's min_lm_diagonal.
  // A non-positive value leaves the floor off.
  double min_diagonal = 1e-6;

  // Threads for every stage of the solve. -1 uses every core, as the
  // Ceres backend's num_threads does.
  int num_threads = -1;

  // The sparse backend's route (arael's SparseOptions). The reduction
  // is forced: on every bundle adjustment shape measured, AUTO's
  // weighing of the two routes costs more than it ever saves.
  AraelSchurPolicy schur_policy = AraelSchurPolicy::FORCE;
  // AUTO lets arael check the live blocks and the cost of grouping
  // on each solve. OFF keeps every block separate.
  AraelSchurGrouping schur_grouping = AraelSchurGrouping::AUTO;
  AraelSchurSolve schur_solve = AraelSchurSolve::FACTORIZE;
  // Image count (the images in a solve's config) from which schur_solve
  // AUTO solves the reduced system by conjugate gradients, on the host and
  // on a GPU; below it AUTO factorizes. Unused by the other schur_solve
  // values.
  int min_num_images_iterative_cpu = 1000;
  int min_num_images_iterative_gpu = 1000;
  // Conjugate-gradient tolerance: a solve stops once the preconditioned
  // residual r^T M^-1 r is this fraction of its starting value (1e-1: the
  // residual norm down by about a third). Tighter tolerances cost more CG
  // iterations than they save LM attempts.
  double cg_tol = 1e-1;
  // Iteration cap of the conjugate-gradient solves.
  int max_cg_iterations = 200;
  AraelOrdering ordering = AraelOrdering::AUTO;
  // The reduced system's factorization: the supernodal block Cholesky,
  // or the envelope (banded) route.
  AraelRouteMode block_supernodal = AraelRouteMode::AUTO;
  AraelRouteMode envelope = AraelRouteMode::AUTO;

  // The model's scalar. F32 halves the model's memory, and a GPU runs the
  // assembly, the reduction and the factorization in f32 arithmetic. The
  // result has the precision of f32 parameters. A problem with a badly
  // conditioned reduced system costs an f32 solve failed factorizations
  // that an f64 solve does not have. F32 needs a build with ARAEL_F32
  // (AraelF32Available); without it a solve throws. AUTO picks per solve,
  // see ResolveAraelPrecision.
  AraelPrecision precision = AraelPrecision::AUTO;

  // Factor the reduced system in single precision and refine each damped
  // solve against it (arael's mixed precision), at most max_refinements
  // steps, until the relative residual is under refine_tol. On a GPU it
  // also sets the precision of the system the GPU solves.
  bool mixed_precision = false;
  int max_refinements = 4;
  double refine_tol = 1e-10;

  // The GPU to solve on. With a GPU the block supernodal Cholesky and
  // the conjugate gradients on the assembled reduced system run there.
  // The envelope route and the implicit conjugate gradients run on the
  // host: with a GPU, envelope AUTO does not take the envelope route, and
  // ALWAYS or ITERATIVE_IMPLICIT leave the GPU unused, with a warning. A
  // runtime the build lacks (ARAEL_GPU) is an error. If the device fails
  // before the solver has a result, Solve writes the requested record
  // and throws AraelDeviceError.
  AraelGpu gpu = AraelGpu::NONE;
  // The GPU of that runtime, as the runtime numbers them; unused by AUTO.
  int gpu_index = 0;
  // Whether the GPU also assembles the gradient and the Hessian and runs
  // the LM loop; off, the host assembles.
  bool gpu_assembly = true;
  AraelGpuWide gpu_wide = AraelGpuWide::DEFAULT;

  // A directory the solves save their cases to, empty for none: the model
  // before the solve as JSON (`<site>-<process tag>-<n>.json`, which the model
  // crate's replay loads) and beside it the solve's settings and record
  // (`.solve.json`). A case is kept when its solve had at least
  // save_min_failures failed factorizations (0 keeps every solve), at most
  // save_max_cases per process (0: no limit).
  std::string save_dir;
  int save_min_failures = 1;
  int save_max_cases = 50;

  bool Check() const {
    CHECK_OPTION_GT(max_num_iterations, 0);
    CHECK_OPTION(num_threads == -1 || num_threads > 0);
    CHECK_OPTION_GE(min_num_images_iterative_cpu, 0);
    CHECK_OPTION_GE(min_num_images_iterative_gpu, 0);
    CHECK_OPTION_GT(cg_tol, 0);
    CHECK_OPTION_GT(max_cg_iterations, 0);
    CHECK_OPTION_GE(max_refinements, 0);
    CHECK_OPTION_GT(refine_tol, 0);
    CHECK_OPTION_GE(gpu_index, 0);
    CHECK_OPTION_GE(save_min_failures, 0);
    CHECK_OPTION_GE(save_max_cases, 0);
    return true;
  }
};

// A GPU of this machine, as AraelBundleAdjustmentOptions::gpu and
// gpu_index name it.
struct AraelGpuDevice {
  AraelGpu gpu = AraelGpu::NONE;
  int index = 0;
  // Whether it shares the host's memory: an integrated GPU.
  bool integrated = false;
  // The device's name, as its driver reports it.
  std::string name;
};

// The machine's GPUs among the runtimes the build has (ARAEL_GPU), the one
// AraelGpu::AUTO solves on first; empty without one. Asked once per
// process. arael's CPU device is not among them.
const std::vector<AraelGpuDevice>& AraelAvailableGpus();

// Whether the build has the single-precision model (ARAEL_F32), which
// AraelBundleAdjustmentOptions::precision F32 needs.
bool AraelF32Available();

// Whether AUTO selected a GPU. Detection is cached for the process.
bool AraelHasAutoGpu();

// The scalar a solve with these options computes in, F64 or F32. AUTO is F32
// on a GPU and F64 on the host. It is F64 on a GPU too when the build has
// no single-precision model, with mixed_precision (an f64 solve with an f32
// factor), and for the routes that leave the GPU unused (envelope ALWAYS,
// block_supernodal NEVER, schur_solve ITERATIVE_IMPLICIT).
AraelPrecision ResolveAraelPrecision(
    const AraelBundleAdjustmentOptions& options);

// The same for a solve of this reconstruction. AUTO is F64 also when the
// scene lies more than ten times its size from the origin, as with map
// coordinates: f32 rounds coordinates that large too coarsely.
AraelPrecision ResolveAraelPrecision(
    const AraelBundleAdjustmentOptions& options,
    const Reconstruction& reconstruction);

// Whether the backend supports assembling this model precision, F32 for
// AUTO where the build has it. AraelGpu::AUTO uses the detected device.
// Explicit runtimes need not be installed for this capability check. The
// gpu_assembly option controls actual assembly.
bool AraelGpuCanAssemble(AraelGpu gpu, AraelPrecision precision);

// The arael bundle adjuster. It leaves the gauge free or holds it
// (AraelBundleAdjustmentOptions::gauge). As the Ceres backend's, with
// options.pose_prior.use_position, at least three usable position priors
// and a variable rig_from_world pose it aligns the reconstruction to the
// priors and adds a prior on the camera centre of each of their images.
std::unique_ptr<BundleAdjuster> CreateDefaultAraelBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction,
    const BundleAdjustmentPriors& priors = {});

// Deprecated, as CreatePosePriorCeresBundleAdjuster: use
// CreateDefaultAraelBundleAdjuster with options.pose_prior.use_position
// and BundleAdjustmentPriors instead.
std::unique_ptr<BundleAdjuster> CreatePosePriorAraelBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const PosePriorBundleAdjustmentOptions& prior_options,
    const BundleAdjustmentConfig& config,
    std::vector<PosePrior> pose_priors,
    Reconstruction& reconstruction);

#ifdef ARAEL_ENABLED
struct AraelBundleAdjustmentSummary : public BundleAdjustmentSummary {
  // What was solved, for the record: "bundle adjustment" or "pose prior
  // bundle adjustment".
  std::string kind = "bundle adjustment";
  // The model's scalar in this solve, F64 or F32.
  AraelPrecision precision = AraelPrecision::F64;
  // Number of optimized scalar parameters, rotations counted as three.
  int num_effective_parameters = 0;
  int num_iterations = 0;
  int num_accepted_iterations = 0;
  // The attempts that were not accepted: whose damped system did not
  // factorize, and whose step raised the cost.
  int num_factorization_failures = 0;
  int num_rejected_steps = 0;
  // The loss the costs were measured under (DescribeLossFunction).
  std::string loss;
  // Costs in the Ceres convention, 1/2 sum rho(|r|^2).
  double initial_cost = 0.0;
  double final_cost = 0.0;
  // arael's own termination status, e.g. "converged", "hit max_iters".
  std::string termination_reason;
  // The route the linear solves took, from arael's plan: the reduction
  // and the factorization of the reduced system.
  std::string linear_solver;
  // The grouping decision or first rejection reason, empty without a plan.
  std::string grouping_status;
  size_t grouping_candidates = 0;
  size_t grouped_pairs = 0;
  size_t grouping_width = 0;
  // Threads the solve was asked for (0: every core).
  int num_threads = 0;
  // What the threads did, from arael's thread report: the threads the
  // cost and assembly sweeps were asked for and the linear solve was given
  // (resolved, 0 never), whether the assembly and the cost sweeps ran over
  // several stores (-1: the model has no threaded sweep path), and whether
  // the sweeps fell back to one store though threads were asked for.
  int sweep_threads = 0;
  int linear_threads = 0;
  int assembly_threaded = -1;
  int cost_threaded = -1;
  bool threads_fell_back = false;
  // What ran on the GPU, from arael's GPU report, one line; empty for a
  // solve without a GPU.
  std::string gpu;
  // Capacity of arael's device buffer pool at the end of the solve.
  uint64_t gpu_reserved_bytes = 0;
  // The GPU's own time of the solve, in seconds: its assembly and its
  // damped attempts (with timing gathered; zero otherwise).
  double time_gpu_assembly = 0.0;
  double time_gpu_attempts = 0.0;
  // Wall time of the solve, in seconds.
  double wall_time = 0.0;
  // arael's own per-phase timing, in seconds, gathered when
  // BundleAdjustmentOptions::report_path is set or at log level 3.
  bool has_timing = false;
  double time_total = 0.0;
  double time_assembly = 0.0;
  double time_analysis = 0.0;
  double time_linear_solve = 0.0;
  double time_cost = 0.0;
  double time_advance = 0.0;
  int num_assemblies = 0;
  int num_linear_solves = 0;
  // Where time_analysis went (arael's SetupTiming), its parts named in the
  // order they run; empty without the sparse backend's timing.
  std::vector<std::pair<std::string, double>> time_setup;
  // The call site (BundleAdjustmentOptions::report_site), for the record.
  std::string site;

  std::string BriefReport() const override;
  // One line of JSON for BundleAdjustmentOptions::report_path.
  std::string JsonRecord() const;
};
#endif

}  // namespace colmap
