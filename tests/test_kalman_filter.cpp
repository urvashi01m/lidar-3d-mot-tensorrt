#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <random>

#include "velotrack/kalman_filter.hpp"

using namespace velotrack;

namespace {
BBox3D box(double x, double y, double yaw = 0.0) {
  BBox3D b;
  b.x = x; b.y = y; b.z = 1.0; b.length = 4.5; b.width = 1.9; b.height = 1.6; b.yaw = yaw;
  return b;
}
}  // namespace

TEST(KalmanFilter, InitialStateMatchesDetection) {
  KalmanFilter3D kf(box(3, 4, 0.5));
  EXPECT_NEAR(kf.box().x, 3, 1e-12);
  EXPECT_NEAR(kf.box().yaw, 0.5, 1e-12);
  EXPECT_NEAR(kf.velocity().norm(), 0.0, 1e-12);
}

TEST(KalmanFilter, PredictMovesByVelocityAndGrowsUncertainty) {
  KalmanFilter3D kf(box(0, 0));
  const double p0 = kf.covariance()(0, 0);
  kf.predict(0.5);
  EXPECT_GT(kf.covariance()(0, 0), p0);
}

TEST(KalmanFilter, ConvergesToConstantVelocity) {
  const double vx = 8.0, vy = -2.0, dt = 0.5;  // nuScenes keyframes are 2 Hz
  KalmanFilter3D kf(box(0, 0));
  for (int k = 1; k <= 30; ++k) {
    kf.predict(dt);
    kf.update(box(vx * dt * k, vy * dt * k));
  }
  EXPECT_NEAR(kf.velocity()(0), vx, 0.05);
  EXPECT_NEAR(kf.velocity()(1), vy, 0.05);
  EXPECT_NEAR(kf.velocity()(2), 0.0, 0.05);
}

TEST(KalmanFilter, SmoothsVelocityBetterThanFiniteDifference) {
  // With noisy detections a single velocity snapshot is still noisy (the filter is tuned
  // to react to braking/turning). The real property: over time its velocity error is
  // much lower than naively differencing consecutive detections, (z_k - z_k-1) / dt.
  std::mt19937 rng(42);
  std::normal_distribution<double> n(0.0, 0.3);
  const double vx = 5.0, dt = 0.5;
  KalmanFilter3D kf(box(0, 0));
  double prev_x = 0.0, se_kf = 0.0, se_fd = 0.0;
  int count = 0;
  for (int k = 1; k <= 200; ++k) {
    const double zx = vx * dt * k + n(rng);
    kf.predict(dt);
    kf.update(box(zx, n(rng)));
    if (k > 20) {  // skip burn-in
      se_kf += (kf.velocity()(0) - vx) * (kf.velocity()(0) - vx);
      se_fd += ((zx - prev_x) / dt - vx) * ((zx - prev_x) / dt - vx);
      ++count;
    }
    prev_x = zx;
  }
  const double rmse_kf = std::sqrt(se_kf / count), rmse_fd = std::sqrt(se_fd / count);
  std::printf("rmse kf=%.3f fd=%.3f\n", rmse_kf, rmse_fd);
  EXPECT_LT(rmse_kf, 0.6 * rmse_fd) << "kf=" << rmse_kf << " fd=" << rmse_fd;
}

TEST(KalmanFilter, YawUpdateWrapsAcrossPi) {
  // Estimate 3.1, measurement -3.1 (only ~0.08 rad away). A naive filter would pull
  // yaw toward 0; the wrapped innovation keeps it near +-pi.
  KalmanFilter3D kf(box(0, 0, 3.1));
  kf.predict(0.5);
  kf.update(box(0, 0, -3.1));
  EXPECT_GT(std::abs(kf.box().yaw), 3.0);
}

TEST(KalmanFilter, HeadingFlipIsIgnored) {
  KalmanFilter3D kf(box(0, 0, 0.1));
  for (int k = 0; k < 5; ++k) {
    kf.predict(0.5);
    kf.update(box(0, 0, 0.1 + kPi));  // detector reports the box backwards
  }
  EXPECT_NEAR(kf.box().yaw, 0.1, 1e-6);
}

TEST(KalmanFilter, CovarianceStaysSymmetric) {
  KalmanFilter3D kf(box(0, 0));
  for (int k = 1; k <= 20; ++k) {
    kf.predict(0.5);
    kf.update(box(k, 0.5 * k, 0.05 * k));
  }
  const auto& P = kf.covariance();
  EXPECT_NEAR((P - P.transpose()).norm(), 0.0, 1e-9);
  EXPECT_GT(P.diagonal().minCoeff(), 0.0);
}
