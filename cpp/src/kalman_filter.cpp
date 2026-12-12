#include "velotrack/kalman_filter.hpp"

#include <cmath>

namespace velotrack {

namespace {
constexpr int kYaw = 3;
inline double sq(double v) { return v * v; }
}  // namespace

KalmanFilter3D::KalmanFilter3D(const BBox3D& det, const KalmanConfig& cfg) : cfg_(cfg) {
  x_.setZero();
  x_ << det.x, det.y, det.z, normalizeAngle(det.yaw), det.length, det.width, det.height, 0, 0, 0;

  // H picks the first 7 state entries: z = H x.
  H_.setZero();
  H_.leftCols<kMeasDim>().setIdentity();

  R_.setZero();
  R_.diagonal() << sq(cfg_.meas_pos_std), sq(cfg_.meas_pos_std), sq(cfg_.meas_pos_std),
      sq(cfg_.meas_yaw_std), sq(cfg_.meas_size_std), sq(cfg_.meas_size_std),
      sq(cfg_.meas_size_std);

  // Observed parts start with measurement uncertainty; velocity is unknown -> large.
  P_.setZero();
  P_.topLeftCorner<kMeasDim, kMeasDim>() = R_;
  P_.bottomRightCorner<3, 3>().diagonal().setConstant(sq(cfg_.init_vel_std));
}

void KalmanFilter3D::predict(double dt) {
  // F = I with position += velocity * dt.
  StateMat F = StateMat::Identity();
  F(0, 7) = F(1, 8) = F(2, 9) = dt;

  // Q from the discrete white-noise-acceleration model, per axis:
  //   [p, v] driven by acceleration a ~ N(0, s^2):  G = [dt^2/2, dt]^T,  Q = G G^T s^2
  //   -> Q_pp = dt^4/4 s^2,  Q_pv = dt^3/2 s^2,  Q_vv = dt^2 s^2
  StateMat Q = StateMat::Zero();
  const double stds[3] = {cfg_.accel_std, cfg_.accel_std, cfg_.accel_std_z};
  for (int i = 0; i < 3; ++i) {
    const double s2 = sq(stds[i]);
    Q(i, i) = 0.25 * std::pow(dt, 4) * s2;
    Q(i, i + 7) = Q(i + 7, i) = 0.5 * std::pow(dt, 3) * s2;
    Q(i + 7, i + 7) = sq(dt) * s2;
  }
  // Random walks: variance grows linearly with time.
  Q(kYaw, kYaw) = sq(cfg_.yaw_rate_std) * dt;
  for (int i = 4; i < 7; ++i) Q(i, i) = sq(cfg_.size_std) * dt;

  x_ = F * x_;
  x_(kYaw) = normalizeAngle(x_(kYaw));
  P_ = F * P_ * F.transpose() + Q;
}

void KalmanFilter3D::update(const BBox3D& det) {
  MeasVec z;
  z << det.x, det.y, det.z, normalizeAngle(det.yaw), det.length, det.width, det.height;

  // Heading-flip handling: LiDAR detectors often confuse front/back of a box (same
  // footprint, yaw differs by pi). If the measured yaw is more than 90 deg from our
  // estimate, flip it by pi so the filter sees a small correction instead of a U-turn.
  if (std::abs(normalizeAngle(z(kYaw) - x_(kYaw))) > kPi / 2.0) {
    z(kYaw) = normalizeAngle(z(kYaw) + kPi);
  }

  // Innovation y = z - Hx, with the yaw component wrapped to (-pi, pi].
  MeasVec y = z - H_ * x_;
  y(kYaw) = normalizeAngle(y(kYaw));

  const MeasMat S = H_ * P_ * H_.transpose() + R_;                // innovation covariance
  const Eigen::Matrix<double, kStateDim, kMeasDim> K =
      P_ * H_.transpose() * S.ldlt().solve(MeasMat::Identity());  // Kalman gain

  x_ += K * y;
  x_(kYaw) = normalizeAngle(x_(kYaw));

  // Joseph form: P = (I-KH) P (I-KH)^T + K R K^T. Same as (I-KH)P in exact math, but
  // stays symmetric positive semi-definite under floating-point rounding.
  const StateMat IKH = StateMat::Identity() - K * H_;
  P_ = IKH * P_ * IKH.transpose() + K * R_ * K.transpose();
}

BBox3D KalmanFilter3D::box() const {
  BBox3D b;
  b.x = x_(0);
  b.y = x_(1);
  b.z = x_(2);
  b.yaw = x_(kYaw);
  b.length = x_(4);
  b.width = x_(5);
  b.height = x_(6);
  return b;
}

}  // namespace velotrack
