#include <gtest/gtest.h>

#include "velotrack/geometry.hpp"
#include "velotrack/tracker.hpp"

using namespace velotrack;

namespace {
constexpr int kCar = 0, kPed = 1;
constexpr double kDt = 0.5;  // nuScenes keyframe rate (2 Hz)

BBox3D car(double x, double y, int cls = kCar) {
  BBox3D b;
  b.x = x; b.y = y; b.z = 1.0; b.length = 4.5; b.width = 1.9; b.height = 1.6;
  b.score = 0.9; b.class_id = cls;
  return b;
}

const TrackOutput* findById(const std::vector<TrackOutput>& v, int id) {
  for (const auto& o : v) if (o.id == id) return &o;
  return nullptr;
}
}  // namespace

TEST(Tracker, SingleObjectKeepsIdAndGetsConfirmed) {
  Tracker tr;
  auto out = tr.update({car(0, 0)}, kDt);
  ASSERT_EQ(out.size(), 1u);  // warm-up: tentative is still reported
  const int id = out[0].id;
  EXPECT_EQ(out[0].state, TrackState::Tentative);
  for (int k = 1; k < 10; ++k) {
    out = tr.update({car(2.0 * k, 0)}, kDt);  // 4 m/s
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].id, id);
    EXPECT_EQ(out[0].state, TrackState::Confirmed);
  }
  EXPECT_NEAR(out[0].velocity.x(), 4.0, 0.2);
}

TEST(Tracker, FastMoverStillAssociatesThanksToGIoU) {
  // 15 m/s at 2 Hz = 7.5 m per frame: a 4.5 m car has ZERO IoU with its previous box when
  // the newborn track has no velocity yet. GIoU is still > gate, so the ID survives.
  ASSERT_DOUBLE_EQ(iou3D(car(0, 0), car(7.5, 0)), 0.0);
  Tracker tr;
  const int id = tr.update({car(0, 0)}, kDt)[0].id;
  for (int k = 1; k < 8; ++k) {
    const auto out = tr.update({car(7.5 * k, 0)}, kDt);
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].id, id) << "frame " << k;
  }
}

TEST(Tracker, TwoParallelObjectsKeepDistinctIds) {
  Tracker tr;
  auto out = tr.update({car(0, 0), car(0, 4)}, kDt);
  ASSERT_EQ(out.size(), 2u);
  const int a = out[0].id, b = out[1].id;
  EXPECT_NE(a, b);
  for (int k = 1; k < 8; ++k) {
    out = tr.update({car(0 + 2.0 * k, 4), car(0 + 2.0 * k, 0)}, kDt);  // order swapped
    ASSERT_EQ(out.size(), 2u);
    EXPECT_NEAR(findById(out, a)->box.y, 0.0, 0.5);
    EXPECT_NEAR(findById(out, b)->box.y, 4.0, 0.5);
  }
}

TEST(Tracker, ShortOcclusionKeepsIdViaCoasting) {
  Tracker tr;
  int id = -1;
  for (int k = 0; k < 5; ++k) id = tr.update({car(2.0 * k, 0)}, kDt)[0].id;
  // Missed for 2 frames (<= max_age = 3): not reported, but kept alive internally.
  EXPECT_TRUE(tr.update({}, kDt).empty());
  EXPECT_TRUE(tr.update({}, kDt).empty());
  EXPECT_EQ(tr.tracks().size(), 1u);
  // Reappears where the constant-velocity prediction says it should be.
  const auto out = tr.update({car(2.0 * 7, 0)}, kDt);
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].id, id);
}

TEST(Tracker, OutputCoastingReportsPredictedBox) {
  TrackerConfig cfg;
  cfg.output_coasting = true;
  Tracker tr(cfg);
  for (int k = 0; k < 5; ++k) tr.update({car(2.0 * k, 0)}, kDt);
  const auto out = tr.update({}, kDt);
  ASSERT_EQ(out.size(), 1u);
  EXPECT_NEAR(out[0].box.x, 10.0, 0.3);  // predicted forward at ~4 m/s
}

TEST(Tracker, LongOcclusionDeletesTrack) {
  Tracker tr;
  int id = -1;
  for (int k = 0; k < 5; ++k) id = tr.update({car(2.0 * k, 0)}, kDt)[0].id;
  for (int k = 0; k < 4; ++k) tr.update({}, kDt);  // 4 > max_age
  EXPECT_TRUE(tr.tracks().empty());
  const auto out = tr.update({car(2.0 * 9, 0)}, kDt);
  ASSERT_EQ(tr.tracks().size(), 1u);
  EXPECT_NE(tr.tracks()[0].id, id);
  EXPECT_TRUE(out.empty());  // new track is Tentative and warm-up is over
}

TEST(Tracker, ClassMismatchNeverAssociates) {
  Tracker tr;
  for (int k = 0; k < 3; ++k) tr.update({car(0, 0)}, kDt);
  tr.update({car(0, 0, kPed)}, kDt);  // same place, different class
  ASSERT_EQ(tr.tracks().size(), 2u);
  EXPECT_NE(tr.tracks()[0].class_id, tr.tracks()[1].class_id);
}

TEST(Tracker, SingleFrameFalsePositiveIsSuppressedAndDropped) {
  Tracker tr;
  for (int k = 0; k < 3; ++k) tr.update({car(2.0 * k, 0)}, kDt);
  auto out = tr.update({car(8, 0), car(50, 50)}, kDt);  // ghost at (50, 50)
  EXPECT_EQ(out.size(), 1u);           // ghost is Tentative -> not reported
  EXPECT_EQ(tr.tracks().size(), 2u);
  out = tr.update({car(10, 0)}, kDt);  // ghost not seen again -> deleted
  EXPECT_EQ(out.size(), 1u);
  EXPECT_EQ(tr.tracks().size(), 1u);
}

TEST(Tracker, LowScoreDetectionsDoNotSpawnTracks) {
  TrackerConfig cfg;
  cfg.min_birth_score = 0.5;
  Tracker tr(cfg);
  BBox3D weak = car(0, 0);
  weak.score = 0.2;
  EXPECT_TRUE(tr.update({weak}, kDt).empty());
  EXPECT_TRUE(tr.tracks().empty());
}

TEST(Tracker, IdsAreNeverReused) {
  Tracker tr;
  tr.update({car(0, 0)}, kDt);
  tr.update({}, kDt);           // tentative dies on first miss
  tr.update({car(0, 0)}, kDt);
  ASSERT_EQ(tr.tracks().size(), 1u);
  EXPECT_EQ(tr.tracks()[0].id, 1);
}
