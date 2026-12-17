// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment_arael.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>

#include <arael/eigen.hpp>
#include <arael/solver.hpp>

namespace colmap::internal {

// The extra parameters of a camera handle (`Cam` or `RigCam`), by
// index in COLMAP's order.
template <typename Cam>
struct AraelExtras {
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

// Check the whole candidate before writing any part of it. Rotation
// increments in the solver's parameter vector are zero after acceptance,
// so check the stored quaternions, including their normalization.
template <typename Problem>
bool HasFiniteAraelParameters(Problem& problem) {
  const auto valid_rotation = [](const auto& rotation) {
    const double norm =
        rotation.to_eigen().template cast<double>().squaredNorm();
    return std::isfinite(norm) && norm > 0;
  };
  const auto finite_intrinsics = [](const auto& cam) {
    if (!std::isfinite(cam.fx()) || !std::isfinite(cam.fy()) ||
        !cam.pp().to_eigen().allFinite()) {
      return false;
    }
    for (const auto get : AraelExtras<std::decay_t<decltype(cam)>>::kGet) {
      if (!std::isfinite((cam.*get)())) {
        return false;
      }
    }
    return true;
  };

  auto poses = problem.poses();
  for (uint32_t i = 0, n = poses.size(); i < n; ++i) {
    const auto pose = poses[i];
    if (!valid_rotation(pose.rot()) || !std::isfinite(pose.tx()) ||
        !std::isfinite(pose.ty()) || !std::isfinite(pose.tz())) {
      return false;
    }
  }
  auto cams = problem.cams();
  for (uint32_t i = 0, n = cams.size(); i < n; ++i) {
    if (!finite_intrinsics(cams[i])) {
      return false;
    }
  }
  auto rig_cams = problem.rig_cams();
  for (uint32_t i = 0, n = rig_cams.size(); i < n; ++i) {
    const auto cam = rig_cams[i];
    if (!finite_intrinsics(cam) || !valid_rotation(cam.rot()) ||
        !cam.t().to_eigen().allFinite()) {
      return false;
    }
  }
  auto points = problem.points();
  for (uint32_t i = 0, n = points.size(); i < n; ++i) {
    if (!points[i].pos().to_eigen().allFinite()) {
      return false;
    }
  }
  return true;
}

// A jump can have infinite cost with finite geometry. Keep such a state
// for the mapper's observation filters, and retain the original diagnostic.
template <typename Problem, typename SolveError, typename WriteBack>
void HandleAraelSolveFailure(Problem& problem,
                             const SolveError& error,
                             AraelBundleAdjustmentSummary& summary,
                             WriteBack write_back) {
  // The next call on the model can invalidate the error text.
  const std::string detail =
      error.message == nullptr ? "" : std::string(": ") + error.message;
  if (error.partial && error.failure.kind == arael::SolveFailureKind::CostJump &&
      HasFiniteAraelParameters(problem)) {
    write_back();
    summary.termination_type = BundleAdjustmentTerminationType::NO_CONVERGENCE;
    summary.termination_reason =
        "CostJump (kept partial parameters for filtering)" + detail;
  } else {
    summary.termination_type = BundleAdjustmentTerminationType::FAILURE;
    summary.termination_reason =
        std::string("failed: ") + arael::as_str(error.status) + detail;
  }
}

}  // namespace colmap::internal
