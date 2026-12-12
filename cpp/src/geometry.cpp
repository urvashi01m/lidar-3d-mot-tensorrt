#include "velotrack/geometry.hpp"

#include <algorithm>
#include <cmath>

namespace velotrack {

namespace {
// z-component of (b-a) x (p-a): >0 if p is left of the directed line a->b.
double cross(const Vec2& a, const Vec2& b, const Vec2& p) {
  return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}

// Intersection of segment p->q with the infinite line through a->b.
Vec2 lineIntersect(const Vec2& p, const Vec2& q, const Vec2& a, const Vec2& b) {
  const double dp = cross(a, b, p);  // signed distance (scaled) of p from the line
  const double dq = cross(a, b, q);
  const double t = dp / (dp - dq);   // fraction along p->q where the sign flips
  return {p.x + t * (q.x - p.x), p.y + t * (q.y - p.y)};
}
}  // namespace

std::array<Vec2, 4> bevCorners(const BBox3D& b) {
  const double c = std::cos(b.yaw), s = std::sin(b.yaw);
  const double hl = 0.5 * b.length, hw = 0.5 * b.width;
  // Local corners, CCW, then rotate by yaw and translate to the center.
  const double lx[4] = {hl, -hl, -hl, hl};
  const double ly[4] = {hw, hw, -hw, -hw};
  std::array<Vec2, 4> out;
  for (int i = 0; i < 4; ++i) {
    out[i] = {b.x + c * lx[i] - s * ly[i], b.y + s * lx[i] + c * ly[i]};
  }
  return out;
}

double polygonArea(const Polygon& poly) {
  const size_t n = poly.size();
  if (n < 3) return 0.0;
  double acc = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const Vec2& p = poly[i];
    const Vec2& q = poly[(i + 1) % n];
    acc += p.x * q.y - q.x * p.y;
  }
  return std::abs(acc) * 0.5;
}

Polygon clipConvex(const Polygon& subject, const Polygon& clip) {
  Polygon out = subject;
  const size_t m = clip.size();
  for (size_t e = 0; e < m && !out.empty(); ++e) {
    const Vec2& a = clip[e];
    const Vec2& b = clip[(e + 1) % m];
    Polygon in = std::move(out);
    out.clear();
    for (size_t i = 0; i < in.size(); ++i) {
      const Vec2& cur = in[i];
      const Vec2& prev = in[(i + in.size() - 1) % in.size()];
      const bool cur_in = cross(a, b, cur) >= 0.0;
      const bool prev_in = cross(a, b, prev) >= 0.0;
      if (cur_in) {
        if (!prev_in) out.push_back(lineIntersect(prev, cur, a, b));
        out.push_back(cur);
      } else if (prev_in) {
        out.push_back(lineIntersect(prev, cur, a, b));
      }
    }
  }
  return out;
}

Polygon convexHull(std::vector<Vec2> pts) {
  std::sort(pts.begin(), pts.end(), [](const Vec2& a, const Vec2& b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
  });
  const size_t n = pts.size();
  if (n < 3) return pts;
  Polygon h(2 * n);
  size_t k = 0;
  for (size_t i = 0; i < n; ++i) {  // lower hull
    while (k >= 2 && cross(h[k - 2], h[k - 1], pts[i]) <= 0) --k;
    h[k++] = pts[i];
  }
  for (size_t i = n - 1, t = k + 1; i > 0; --i) {  // upper hull
    while (k >= t && cross(h[k - 2], h[k - 1], pts[i - 1]) <= 0) --k;
    h[k++] = pts[i - 1];
  }
  h.resize(k - 1);
  return h;
}

double bevIntersectionArea(const BBox3D& a, const BBox3D& b) {
  const auto ca = bevCorners(a);
  const auto cb = bevCorners(b);
  return polygonArea(clipConvex(Polygon(ca.begin(), ca.end()), Polygon(cb.begin(), cb.end())));
}

double zOverlap(const BBox3D& a, const BBox3D& b) {
  const double lo = std::max(a.z - 0.5 * a.height, b.z - 0.5 * b.height);
  const double hi = std::min(a.z + 0.5 * a.height, b.z + 0.5 * b.height);
  return std::max(0.0, hi - lo);
}

namespace {
double volume(const BBox3D& b) { return b.length * b.width * b.height; }
}  // namespace

double iou3D(const BBox3D& a, const BBox3D& b) {
  const double inter = bevIntersectionArea(a, b) * zOverlap(a, b);
  const double uni = volume(a) + volume(b) - inter;
  return uni > 0.0 ? inter / uni : 0.0;
}

double giou3D(const BBox3D& a, const BBox3D& b) {
  const double inter = bevIntersectionArea(a, b) * zOverlap(a, b);
  const double uni = volume(a) + volume(b) - inter;
  if (uni <= 0.0) return 0.0;

  std::vector<Vec2> pts;
  for (const auto& p : bevCorners(a)) pts.push_back(p);
  for (const auto& p : bevCorners(b)) pts.push_back(p);
  const double hull_area = polygonArea(convexHull(pts));
  const double z_lo = std::min(a.z - 0.5 * a.height, b.z - 0.5 * b.height);
  const double z_hi = std::max(a.z + 0.5 * a.height, b.z + 0.5 * b.height);
  const double v_c = hull_area * (z_hi - z_lo);
  if (v_c <= 0.0) return 0.0;

  return inter / uni - (v_c - uni) / v_c;
}

}  // namespace velotrack
