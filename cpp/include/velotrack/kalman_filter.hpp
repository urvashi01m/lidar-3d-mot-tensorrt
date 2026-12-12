#pragma once
#include <Eigen/Dense>

#include "velotrack/types.hpp"

namespace velotrack {

// Constant-velocity Kalman filter for one 3D box.
//
// State x (10):       [x, y, z, yaw, l, w, h, vx, vy, vz]
// Measurement z (7):  [x, y, z, yaw, l, w, h]   (a detection)
//
// Motion model (linear): p_k+1 = p_k + v_k * dt, everything else stays constant.
// Yaw and size are modelled as slowly drifting (random walk); velocity is never measured
// directly but is inferred from successive position updates through the covariance.
struct KalmanConfig {
  // Process noise (how much reality deviates from the model per second).
  double accel_std = 2.0;      // m/s^2, white-noise acceleration on x/y
  double accel_std_z = 0.5;    // m/s^2, vertical acceleration (cars rarely jump)
  double yaw_rate_std = 0.5;   // rad/sqrt(s), yaw random walk
  double size_std = 0.05;      // m/sqrt(s), box dimension random walk
  // Measurement noise (detector accuracy).
  double meas_pos_std = 0.3;   // m
  double meas_yaw_std = 0.2;   // rad
  double meas_size_std = 0.2;  // m
  // Initial uncertainty for the (unobserved) velocity of a newborn track.
  double init_vel_std = 10.0;  // m/s
};

class KalmanFilter3D {
 public:
  static constexpr int kStateDim = 10;
  static constexpr int kMeasDim = 7;
  using StateVec = Eigen::Matrix<double, kStateDim, 1>;
  using StateMat = Eigen::Matrix<double, kStateDim, kStateDim>;
  using MeasVec = Eigen::Matrix<double, kMeasDim, 1>;
  using MeasMat = Eigen::Matrix<double, kMeasDim, kMeasDim>;
  using ObsMat = Eigen::Matrix<double, kMeasDim, kStateDim>;

  explicit KalmanFilter3D(const BBox3D& det, const KalmanConfig& cfg = KalmanConfig{});

  // x <- F x,  P <- F P F^T + Q(dt)
  void predict(double dt);

  // Standard KF update with (1) heading-flip correction, (2) wrapped yaw innovation,
  // (3) Joseph-form covariance update for numerical stability.
  void update(const BBox3D& det);

  // Current estimate as a box (score/class_id are not tracked by the filter).
  BBox3D box() const;
  Eigen::Vector3d velocity() const { return x_.segment<3>(7); }

  const StateVec& state() const { return x_; }
  const StateMat& covariance() const { return P_; }

 private:
  KalmanConfig cfg_;
  StateVec x_;
  StateMat P_;
  ObsMat H_;
  MeasMat R_;
};

}  // namespace velotrack
