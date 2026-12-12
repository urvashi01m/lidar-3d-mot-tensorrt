#pragma once
#include <Eigen/Dense>
#include <vector>

#include "velotrack/kalman_filter.hpp"
#include "velotrack/types.hpp"

namespace velotrack {

struct TrackerConfig {
  int min_hits = 2;            // matched frames needed to become Confirmed
  int max_age = 3;             // frames a Confirmed track may coast without a match
  double giou_gate = -0.5;     // reject pairs with GIoU3D below this (cost = 1 - GIoU)
  double min_birth_score = 0.0;  // detections below this never start a new track
  bool output_coasting = false;  // also report Confirmed tracks that were not matched
  KalmanConfig kf;
};

struct Track {
  int id;
  int class_id;
  double score;          // score of the last matched detection
  TrackState state;
  int hits;              // total number of matched frames
  int time_since_update; // frames since the last match (0 = matched this frame)
  KalmanFilter3D kf;
};

struct TrackOutput {
  int id;
  BBox3D box;            // filtered box, with class_id and score filled in
  Eigen::Vector3d velocity;
  TrackState state;
};

// Tracking-by-detection: Kalman predict -> Hungarian on (1 - GIoU3D) -> update/lifecycle.
class Tracker {
 public:
  explicit Tracker(const TrackerConfig& cfg = TrackerConfig{});

  // Process one frame of detections; dt = seconds since the previous frame.
  std::vector<TrackOutput> update(const std::vector<BBox3D>& detections, double dt);

  const std::vector<Track>& tracks() const { return tracks_; }
  int frameCount() const { return frame_count_; }

 private:
  TrackerConfig cfg_;
  std::vector<Track> tracks_;
  int next_id_ = 0;
  int frame_count_ = 0;
};

}  // namespace velotrack
