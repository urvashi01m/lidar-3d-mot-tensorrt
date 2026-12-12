#include <gtest/gtest.h>

#include "velotrack/types.hpp"

using namespace velotrack;

TEST(NormalizeAngle, IdentityInsideRange) {
  EXPECT_DOUBLE_EQ(normalizeAngle(0.0), 0.0);
  EXPECT_NEAR(normalizeAngle(1.0), 1.0, 1e-12);
  EXPECT_NEAR(normalizeAngle(-1.0), -1.0, 1e-12);
}

TEST(NormalizeAngle, WrapsPastPi) {
  EXPECT_NEAR(normalizeAngle(kPi + 0.1), -kPi + 0.1, 1e-12);
  EXPECT_NEAR(normalizeAngle(-kPi - 0.1), kPi - 0.1, 1e-12);
}

TEST(NormalizeAngle, MultipleTurns) {
  EXPECT_NEAR(normalizeAngle(7.0 * kPi + 0.2), -kPi + 0.2, 1e-9);
  EXPECT_NEAR(normalizeAngle(-10.0 * kPi + 0.3), 0.3, 1e-9);
}

TEST(NormalizeAngle, RangeIsHalfOpenAtPi) {
  // Range is (-pi, pi]: +pi stays +pi, -pi maps to +pi.
  EXPECT_NEAR(normalizeAngle(kPi), kPi, 1e-12);
  EXPECT_NEAR(normalizeAngle(-kPi), kPi, 1e-12);
}

TEST(NormalizeAngle, DifferenceAcrossSeamIsSmall) {
  EXPECT_NEAR(normalizeAngle(3.1 - (-3.1)), 6.2 - kTwoPi, 1e-12);  // ~ -0.083
}

TEST(BBox3DTest, DefaultsAreSane) {
  BBox3D b;
  EXPECT_EQ(b.class_id, -1);
  EXPECT_DOUBLE_EQ(b.length, 0.0);
}
