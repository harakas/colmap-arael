// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment_arael.h"
#include "colmap/scene/camera.h"
#include "colmap/util/logging.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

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

// The camera's `model` index in the model crate; throws for a model the
// backend lacks.
uint32_t CheckSupportedCameraModel(const Camera& camera);

// The camera entity's `check`, the test of whether its model projects a
// point, by the `model` index.
uint32_t AraelProjectionCheck(uint32_t model);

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
  for (size_t i = 0; i < AraelExtras<Cam>::kNum; ++i) {
    (cam.*AraelExtras<Cam>::kSetOptimize[i])(extra && i < num_extra);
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
  using Scalar = typename AraelExtras<Cam>::Scalar;
  const std::vector<double>& p = camera.params;
  const span<const size_t> focal = camera.FocalLengthIdxs();
  const span<const size_t> pp = camera.PrincipalPointIdxs();
  const span<const size_t> extra = camera.ExtraParamsIdxs();
  const span<const size_t> metadata = camera.MetaDataParamsIdxs();
  THROW_CHECK_LE(extra.size() + metadata.size(), AraelExtras<Cam>::kNum);
  const uint32_t model = CheckSupportedCameraModel(camera);
  cam.set_model(model);
  cam.set_check(AraelProjectionCheck(model));
  cam.set_fx(static_cast<Scalar>(focal.empty() ? 1.0 : p[focal[0]]));
  cam.set_fy(
      static_cast<Scalar>(focal.empty() ? 1.0 : p[focal[focal.size() - 1]]));
  if (pp.empty()) {
    cam.set_pp({Scalar(0), Scalar(0)});
  } else {
    cam.set_pp({static_cast<Scalar>(p[pp[0]]), static_cast<Scalar>(p[pp[1]])});
  }
  for (size_t i = 0; i < extra.size(); ++i) {
    (cam.*AraelExtras<Cam>::kSet[i])(static_cast<Scalar>(p[extra[i]]));
  }
  for (size_t i = 0; i < metadata.size(); ++i) {
    (cam.*AraelExtras<Cam>::kSet[extra.size() + i])(
        static_cast<Scalar>(p[metadata[i]]));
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
    p[extra[i]] = (cam.*AraelExtras<Cam>::kGet[i])();
  }
}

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
  if (error.partial &&
      error.failure.kind == arael::SolveFailureKind::CostJump &&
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
