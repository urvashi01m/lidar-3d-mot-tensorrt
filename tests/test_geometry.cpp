#include <gtest/gtest.h>

#include <cmath>

#include "velotrack/geometry.hpp"

using namespace velotrack;

namespace {
BBox3D box(double x, double y, double z, double l, double w, double h, double yaw = 0) {
  BBox3D b;
  b.x = x; b.y = y; b.z = z; b.length = l; b.width = w; b.height = h; b.yaw = yaw;
  return b;
}
}  // namespace

TEST(Polygon, ShoelaceArea) {
  Polygon sq = {{0, 0}, {2, 0}, {2, 3}, {0, 3}};
  EXPECT_NEAR(polygonArea(sq), 6.0, 1e-12);
}

TEST(Polygon, ConvexHullDropsInteriorPoint) {
  auto h = convexHull({{0, 0}, {2, 0}, {2, 2}, {0, 2}, {1, 1}});
  EXPECT_EQ(h.size(), 4u);
  EXPECT_NEAR(polygonArea(h), 4.0, 1e-12);
}

TEST(Corners, RotatedBoxKeepsArea) {
  const auto c = bevCorners(box(3, -2, 0, 4, 2, 1, 0.7));
  EXPECT_NEAR(polygonArea(Polygon(c.begin(), c.end())), 8.0, 1e-12);
}

TEST(IoU3D, IdenticalIsOne) {
  const auto b = box(1, 2, 0.5, 4, 2, 1.5, 0.3);
  EXPECT_NEAR(iou3D(b, b), 1.0, 1e-9);
  EXPECT_NEAR(giou3D(b, b), 1.0, 1e-9);
}

TEST(IoU3D, DisjointIsZero) {
  EXPECT_NEAR(iou3D(box(0, 0, 0, 2, 2, 2), box(10, 0, 0, 2, 2, 2)), 0.0, 1e-12);
}

TEST(IoU3D, ZDisjointIsZero) {
  EXPECT_NEAR(iou3D(box(0, 0, 0, 2, 2, 2), box(0, 0, 5, 2, 2, 2)), 0.0, 1e-12);
}

TEST(IoU3D, HalfShiftIsOneThird) {
  // inter = 1*2*2 = 4, union = 8 + 8 - 4 = 12.
  EXPECT_NEAR(iou3D(box(0, 0, 0, 2, 2, 2), box(1, 0, 0, 2, 2, 2)), 1.0 / 3.0, 1e-9);
}

TEST(IoU3D, Rotated90DegreesOfSquareIsOne) {
  EXPECT_NEAR(iou3D(box(0, 0, 0, 2, 2, 2, 0), box(0, 0, 0, 2, 2, 2, kPi / 2)), 1.0, 1e-9);
}

TEST(IoU3D, Rotated90DegreesOfRectangle) {
  // 4x2 vs 2x4 (same center): BEV overlap is the central 2x2 = 4. h = 1.
  // inter = 4, union = 8 + 8 - 4 = 12.
  EXPECT_NEAR(iou3D(box(0, 0, 0, 4, 2, 1, 0), box(0, 0, 0, 4, 2, 1, kPi / 2)), 4.0 / 12.0, 1e-9);
}

TEST(IoU3D, Rotated45DegreeSquareIsOctagon) {
  // Octagon area for side-2 square vs its 45-deg copy = 8(sqrt2 - 1).
  const double oct = 8.0 * (std::sqrt(2.0) - 1.0);
  EXPECT_NEAR(bevIntersectionArea(box(0, 0, 0, 2, 2, 1, 0), box(0, 0, 0, 2, 2, 1, kPi / 4)), oct,
              1e-9);
}

TEST(IoU3D, ContainmentIsVolumeRatio) {
  EXPECT_NEAR(iou3D(box(0, 0, 0, 4, 4, 4), box(0, 0, 0, 2, 2, 2)), 8.0 / 64.0, 1e-9);
}

TEST(IoU3D, Symmetric) {
  const auto a = box(0, 0, 0, 4, 2, 1.5, 0.4);
  const auto b = box(1, 0.5, 0.2, 3, 2, 1.5, -0.2);
  EXPECT_NEAR(iou3D(a, b), iou3D(b, a), 1e-12);
  EXPECT_NEAR(giou3D(a, b), giou3D(b, a), 1e-12);
}

TEST(GIoU3D, DisjointIsNegativeAndCloserIsLarger) {
  // x = 0 and x = 4, 2x2x2: hull = 6x2 BEV, V_C = 24, union = 16 -> GIoU = -1/3.
  EXPECT_NEAR(giou3D(box(0, 0, 0, 2, 2, 2), box(4, 0, 0, 2, 2, 2)), -1.0 / 3.0, 1e-9);
  EXPECT_GT(giou3D(box(0, 0, 0, 2, 2, 2), box(4, 0, 0, 2, 2, 2)),
            giou3D(box(0, 0, 0, 2, 2, 2), box(10, 0, 0, 2, 2, 2)));
}

TEST(GIoU3D, NeverExceedsIoU) {
  const auto a = box(0, 0, 0, 4, 2, 1.5, 0.4);
  const auto b = box(1, 0.5, 0.2, 3, 2, 1.5, -0.2);
  EXPECT_LE(giou3D(a, b), iou3D(a, b) + 1e-12);
}
