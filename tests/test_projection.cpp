#include <gtest/gtest.h>

#include <cmath>

#include "velotrack/projection.hpp"

using namespace velotrack;

namespace {
CameraCalibration makeFrontCam() {
  CameraCalibration cam;
  // Standard pinhole camera (fx=fy=1000, cx=800, cy=450), identity extrinsic (optical frame).
  cam.K << 1000.0, 0.0, 800.0,
           0.0, 1000.0, 450.0,
           0.0, 0.0, 1.0;
  cam.T_cam_from_world = Eigen::Matrix4d::Identity();
  cam.width = 1600;
  cam.height = 900;
  cam.near_plane_m = 0.1;
  return cam;
}

BBox3D makeBox(double x, double y, double z, double l = 4.0, double w = 2.0, double h = 2.0,
               double yaw = 0.0) {
  BBox3D b;
  b.x = x; b.y = y; b.z = z; b.length = l; b.width = w; b.height = h; b.yaw = yaw;
  return b;
}
}  // namespace

TEST(Projection, BoxCornersPreserveDimensions) {
  const auto c = boxCorners3D(makeBox(1.0, 2.0, 3.0, 4.0, 2.0, 1.5, 0.7));
  EXPECT_NEAR((c[0] - c[1]).norm(), 4.0, 1e-9);  // length
  EXPECT_NEAR((c[1] - c[2]).norm(), 2.0, 1e-9);  // width
  EXPECT_NEAR((c[4] - c[0]).norm(), 1.5, 1e-9);  // height
}

TEST(Projection, BoxInFrontProjectsAll12Edges) {
  // Optical frame: +Z is forward. Box centered at (0, 0, 10) with size (2, 2, 2).
  const auto cam = makeFrontCam();
  const auto proj = projectBox3D(makeBox(0.0, 0.0, 10.0, 2.0, 2.0, 2.0), cam);
  EXPECT_TRUE(proj.visible);
  EXPECT_EQ(proj.edges.size(), 12u);
  EXPECT_NEAR(proj.center_depth, 10.0, 1e-9);

  // Near face is at Z=9 -> X=+-1 projects to 800 +- 1000/9 = 800 +- 111.11.
  double min_u = 1e9, max_u = -1e9;
  for (const auto& e : proj.edges) {
    min_u = std::min({min_u, e.u0, e.u1});
    max_u = std::max({max_u, e.u0, e.u1});
  }
  EXPECT_NEAR(min_u, 800.0 - 1000.0 / 9.0, 1e-6);
  EXPECT_NEAR(max_u, 800.0 + 1000.0 / 9.0, 1e-6);
}

TEST(Projection, BoxBehindCameraIsInvisible) {
  const auto cam = makeFrontCam();
  const auto proj = projectBox3D(makeBox(0.0, 0.0, -10.0, 2.0, 2.0, 2.0), cam);
  EXPECT_FALSE(proj.visible);
  EXPECT_TRUE(proj.edges.empty());
}

TEST(Projection, BoxStraddlingNearPlaneClipsCleanlyWithoutNaN) {
  // Box spans Z in [-2, +2], straddling the camera at Z=0.
  const auto cam = makeFrontCam();
  const auto proj = projectBox3D(makeBox(0.0, 0.0, 0.0, 2.0, 2.0, 4.0), cam);
  // Bottom face (Z=-2) is behind camera (4 edges dropped); top face (Z=+2) has 4 edges;
  // 4 vertical edges cross Z=0.1 and are clipped -> 8 edges total.
  EXPECT_EQ(proj.edges.size(), 8u);
  for (const auto& e : proj.edges) {
    EXPECT_TRUE(std::isfinite(e.u0) && std::isfinite(e.v0));
    EXPECT_TRUE(std::isfinite(e.u1) && std::isfinite(e.v1));
  }
}

TEST(Projection, LidarToCameraExtrinsicTransform) {
  // LiDAR frame (+X forward, +Y left, +Z up) -> Camera optical (+X right, +Y down, +Z forward).
  CameraCalibration cam = makeFrontCam();
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T.topLeftCorner<3, 3>() << 0.0, -1.0,  0.0,
                             0.0,  0.0, -1.0,
                             1.0,  0.0,  0.0;
  cam.T_cam_from_world = T;

  // Box 10 m ahead in LiDAR (+X = 10) -> should project to center of image (u=800, v=450).
  const auto proj = projectBox3D(makeBox(10.0, 0.0, 0.0, 2.0, 2.0, 2.0), cam);
  EXPECT_TRUE(proj.visible);
  EXPECT_NEAR(proj.center_depth, 10.0, 1e-9);
  EXPECT_EQ(proj.edges.size(), 12u);
}
