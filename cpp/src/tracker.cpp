#include "velotrack/tracker.hpp"

#include <algorithm>
#include <limits>

#include "velotrack/geometry.hpp"
#include "velotrack/hungarian.hpp"

namespace velotrack {

Tracker::Tracker(const TrackerConfig& cfg) : cfg_(cfg) {}

std::vector<TrackOutput> Tracker::update(const std::vector<BBox3D>& detections, double dt) {
  ++frame_count_;

  // 1) Predict every track to the current timestamp.
  for (auto& t : tracks_) {
    t.kf.predict(dt);
    ++t.time_since_update;
  }

  // 2) Cost matrix: rows = tracks, cols = detections. Class mismatch is forbidden.
  const int nt = static_cast<int>(tracks_.size()), nd = static_cast<int>(detections.size());
  Eigen::MatrixXd cost(nt, nd);
  for (int i = 0; i < nt; ++i) {
    const BBox3D pred = tracks_[i].kf.box();
    for (int j = 0; j < nd; ++j) {
      cost(i, j) = (tracks_[i].class_id != detections[j].class_id)
                       ? std::numeric_limits<double>::infinity()
                       : 1.0 - giou3D(pred, detections[j]);
    }
  }
  const AssignmentResult assignment = assignWithGate(cost, 1.0 - cfg_.giou_gate);

  // 3) Matched tracks: KF update, count the hit, promote if enough hits.
  for (const auto& [ti, di] : assignment.matches) {
    Track& t = tracks_[ti];
    t.kf.update(detections[di]);
    t.score = detections[di].score;
    t.time_since_update = 0;
    ++t.hits;
    if (t.state == TrackState::Tentative && t.hits >= cfg_.min_hits) {
      t.state = TrackState::Confirmed;
    }
  }

  // 4) Unmatched tracks: Tentative ones die on their first miss (most are false positives);
  //    Confirmed ones coast on their prediction until max_age.
  for (int ti : assignment.unmatched_rows) {
    Track& t = tracks_[ti];
    if (t.state == TrackState::Tentative || t.time_since_update > cfg_.max_age) {
      t.state = TrackState::Deleted;
    }
  }
  tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                               [](const Track& t) { return t.state == TrackState::Deleted; }),
                tracks_.end());

  // 5) Unmatched detections start new Tentative tracks.
  for (int di : assignment.unmatched_cols) {
    const BBox3D& d = detections[di];
    if (d.score < cfg_.min_birth_score) continue;
    tracks_.push_back(Track{next_id_++, d.class_id, d.score, TrackState::Tentative, 1, 0,
                            KalmanFilter3D(d, cfg_.kf)});
    if (cfg_.min_hits <= 1) tracks_.back().state = TrackState::Confirmed;
  }

  // 6) Output. During the first min_hits frames nothing could be confirmed yet, so we
  //    also report fresh Tentative tracks to avoid an empty start of every sequence.
  std::vector<TrackOutput> out;
  const bool warmup = frame_count_ <= cfg_.min_hits;
  for (const auto& t : tracks_) {
    const bool fresh = t.time_since_update == 0;
    const bool report = (t.state == TrackState::Confirmed && (fresh || cfg_.output_coasting)) ||
                        (t.state == TrackState::Tentative && fresh && warmup);
    if (!report) continue;
    BBox3D b = t.kf.box();
    b.class_id = t.class_id;
    b.score = t.score;
    out.push_back(TrackOutput{t.id, b, t.kf.velocity(), t.state});
  }
  return out;
}

}  // namespace velotrack
