#pragma once
#include <array>
#include <vector>

#include "velotrack/types.hpp"

namespace velotrack {

struct Vec2 {
  double x = 0, y = 0;
};

using Polygon = std::vector<Vec2>;  // counter-clockwise vertex order

// The 4 bird's-eye-view corners of a box, counter-clockwise.
std::array<Vec2, 4> bevCorners(const BBox3D& b);

// Area of a simple polygon (shoelace formula), always >= 0.
double polygonArea(const Polygon& poly);

// Intersection of two convex CCW polygons (Sutherland-Hodgman). Empty if disjoint.
Polygon clipConvex(const Polygon& subject, const Polygon& clip);

// Convex hull (Andrew's monotone chain), CCW.
Polygon convexHull(std::vector<Vec2> pts);

// Overlap area of the two boxes' BEV footprints.
double bevIntersectionArea(const BBox3D& a, const BBox3D& b);

// Length of the overlap of the two boxes' vertical extents [z - h/2, z + h/2].
double zOverlap(const BBox3D& a, const BBox3D& b);

// 3D IoU = V_inter / (V_a + V_b - V_inter), with V_inter = A_bev_inter * z_overlap.
double iou3D(const BBox3D& a, const BBox3D& b);

// 3D GIoU = IoU - (V_C - V_union) / V_C, where C is the smallest "yaw-free" prism that
// contains both boxes: convex hull of the 8 BEV corners, extruded over the joint z range.
// Range [-1, 1]; unlike IoU it still gives a gradient / ranking for disjoint boxes.
double giou3D(const BBox3D& a, const BBox3D& b);

}  // namespace velotrack
