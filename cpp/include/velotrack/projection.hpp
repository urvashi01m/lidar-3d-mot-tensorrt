#pragma once

#include <Eigen/Dense>
#include <array>
#include <utility>
#include <vector>

#include "velotrack/types.hpp"

namespace velotrack {

// Standard 12 wireframe edges of a 3D box given corners:
//   0..3 = bottom face CCW (+l/2,+w/2), (-l/2,+w/2), (-l/2,-w/2), (+l/2,-w/2)
//   4..7 = top face directly above 0..3
constexpr std::array<std::pair<int, int>, 12> kBoxEdges = {{
    {0, 1}, {1, 2}, {2, 3}, {3, 0},  // bottom rectangle
    {4, 5}, {5, 6}, {6, 7}, {7, 4},  // top rectangle
    {0, 4}, {1, 5}, {2, 6}, {3, 7},  // vertical pillars
}};

struct CameraCalibration {
  Eigen::Matrix3d K = Eigen::Matrix3d::Identity();            // 3x3 pinhole intrinsics
  Eigen::Matrix4d T_cam_from_world = Eigen::Matrix4d::Identity();  // box frame -> camera optical frame
  int width = 1600;
  int height = 900;
  double near_plane_m = 0.1;  // clip edges behind this camera-Z to avoid division-by-zero / flips
};

struct ProjectedEdge {
  double u0 = 0, v0 = 0;
  double u1 = 0, v1 = 0;
};

struct ProjectedBox {
  std::vector<ProjectedEdge> edges;
  double center_depth = 0.0;  // camera-frame Z of the box center
  bool visible = false;       // true if at least one clipped edge overlaps the image
};

// Return the 8 corners of a BBox3D in the box's coordinate frame.
std::array<Eigen::Vector3d, 8> boxCorners3D(const BBox3D& box);

// Project a 3D point already in camera optical coordinates (+X right, +Y down, +Z forward).
Eigen::Vector2d projectCameraPoint(const Eigen::Vector3d& p_cam, const Eigen::Matrix3d& K);

// Project a 3D box onto the image plane with near-plane edge clipping.
ProjectedBox projectBox3D(const BBox3D& box, const CameraCalibration& cam);

}  // namespace velotrack
