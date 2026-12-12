#pragma once
#include <cmath>

namespace velotrack {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;

// Wrap an angle (radians) into (-pi, pi].
// Yaw is circular: 3.1 and -3.1 rad are ~0.08 rad apart, not 6.2. Every place that
// subtracts or averages angles must wrap the result with this function.
// Derivation: ceil((a - pi) / 2pi) counts how many full turns we must remove so that
// a - 2pi*k lands in (-pi, pi].
inline double normalizeAngle(double a) {
  return a - kTwoPi * std::ceil((a - kPi) / kTwoPi);
}

// Oriented 3D box in the LiDAR/ego frame (x forward, y left, z up).
// (x, y, z) is the box CENTER; yaw is rotation about +z; the box is axis-aligned
// with length along its local x axis and width along its local y axis.
struct BBox3D {
  double x = 0, y = 0, z = 0;
  double length = 0, width = 0, height = 0;
  double yaw = 0;
  double score = 0;
  int class_id = -1;
};

// Track lifecycle: a new track starts Tentative, becomes Confirmed after enough
// consecutive hits, and is Deleted after being unmatched for too long.
enum class TrackState { Tentative, Confirmed, Deleted };

}  // namespace velotrack
