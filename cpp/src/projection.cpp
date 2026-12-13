#include "velotrack/projection.hpp"

#include <algorithm>
#include <cmath>

namespace velotrack {

std::array<Eigen::Vector3d, 8> boxCorners3D(const BBox3D& box) {
  const double c = std::cos(box.yaw);
  const double s = std::sin(box.yaw);
  const double hl = 0.5 * box.length;
  const double hw = 0.5 * box.width;
  const double hh = 0.5 * box.height;

  const double lx[4] = {hl, -hl, -hl, hl};
  const double ly[4] = {hw, hw, -hw, -hw};

  std::array<Eigen::Vector3d, 8> corners;
  for (int i = 0; i < 4; ++i) {
    const double wx = box.x + c * lx[i] - s * ly[i];
    const double wy = box.y + s * lx[i] + c * ly[i];
    corners[i] = Eigen::Vector3d(wx, wy, box.z - hh);      // bottom
    corners[i + 4] = Eigen::Vector3d(wx, wy, box.z + hh);  // top
  }
  return corners;
}

Eigen::Vector2d projectCameraPoint(const Eigen::Vector3d& p_cam, const Eigen::Matrix3d& K) {
  const Eigen::Vector3d uvw = K * p_cam;
  return Eigen::Vector2d(uvw.x() / uvw.z(), uvw.y() / uvw.z());
}

namespace {
bool pointInImage(const Eigen::Vector2d& p, int w, int h) {
  return p.x() >= 0.0 && p.x() < static_cast<double>(w) && p.y() >= 0.0 &&
         p.y() < static_cast<double>(h);
}
}  // namespace

ProjectedBox projectBox3D(const BBox3D& box, const CameraCalibration& cam) {
  ProjectedBox out;
  const Eigen::Matrix3d R = cam.T_cam_from_world.topLeftCorner<3, 3>();
  const Eigen::Vector3d t = cam.T_cam_from_world.topRightCorner<3, 1>();

  const Eigen::Vector3d center_cam = R * Eigen::Vector3d(box.x, box.y, box.z) + t;
  out.center_depth = center_cam.z();

  const auto corners_world = boxCorners3D(box);
  std::array<Eigen::Vector3d, 8> corners_cam;
  for (int i = 0; i < 8; ++i) {
    corners_cam[i] = R * corners_world[i] + t;
  }

  const double z_min = cam.near_plane_m;
  for (const auto& [i0, i1] : kBoxEdges) {
    Eigen::Vector3d p0 = corners_cam[i0];
    Eigen::Vector3d p1 = corners_cam[i1];

    const bool in0 = p0.z() >= z_min;
    const bool in1 = p1.z() >= z_min;
    if (!in0 && !in1) continue;  // edge completely behind the near plane

    // Clip the behind-camera endpoint onto the near plane z = z_min so perspective
    // division never flips across the image.
    if (!in0) {
      const double alpha = (z_min - p0.z()) / (p1.z() - p0.z());
      p0 = p0 + alpha * (p1 - p0);
    } else if (!in1) {
      const double alpha = (z_min - p1.z()) / (p0.z() - p1.z());
      p1 = p1 + alpha * (p0 - p1);
    }

    const Eigen::Vector2d uv0 = projectCameraPoint(p0, cam.K);
    const Eigen::Vector2d uv1 = projectCameraPoint(p1, cam.K);
    out.edges.push_back(ProjectedEdge{uv0.x(), uv0.y(), uv1.x(), uv1.y()});

    if (pointInImage(uv0, cam.width, cam.height) || pointInImage(uv1, cam.width, cam.height)) {
      out.visible = true;
    }
  }
  return out;
}

}  // namespace velotrack
