// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/pose.h"
#include "colmap/geometry/rigid3.h"
#include "colmap/scene/camera.h"

#include <vector>

#include <Eigen/Core>

namespace colmap {

// RefineAbsolutePose() with the arael backend, for a problem without a
// position prior: the same residuals and loss as the Ceres solve, in f64
// on one host thread. It stops when a step lowers the cost by less than a
// millionth, and does not use AbsolutePoseRefinementOptions'
// gradient_tolerance. When it returns false, the pose and the camera are
// unchanged.
bool RefineAbsolutePoseArael(const AbsolutePoseRefinementOptions& options,
                             const std::vector<char>& inlier_mask,
                             const std::vector<Eigen::Vector2d>& points2D,
                             const std::vector<Eigen::Vector3d>& points3D,
                             Rigid3d* cam_from_world,
                             Camera* camera);

}  // namespace colmap
