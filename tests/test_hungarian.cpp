#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <random>

#include "velotrack/hungarian.hpp"

using namespace velotrack;

namespace {
double totalCost(const Eigen::MatrixXd& c, const std::vector<int>& r2c) {
  double s = 0;
  for (int i = 0; i < static_cast<int>(r2c.size()); ++i)
    if (r2c[i] >= 0) s += c(i, r2c[i]);
  return s;
}

// Brute force: try every way to assign the smaller side into the larger side.
double bruteForce(const Eigen::MatrixXd& c) {
  const bool tr = c.rows() > c.cols();
  const Eigen::MatrixXd a = tr ? Eigen::MatrixXd(c.transpose()) : c;
  const int n = a.rows(), m = a.cols();
  std::vector<int> cols(m);
  std::iota(cols.begin(), cols.end(), 0);
  double best = std::numeric_limits<double>::infinity();
  do {  // permutations of m columns; first n entries are the assignment (dupes are fine)
    double s = 0;
    for (int i = 0; i < n; ++i) s += a(i, cols[i]);
    best = std::min(best, s);
  } while (std::next_permutation(cols.begin(), cols.end()));
  return best;
}
}  // namespace

TEST(Hungarian, ClassicSquareExample) {
  Eigen::MatrixXd c(3, 3);
  c << 4, 1, 3,
       2, 0, 5,
       3, 2, 2;
  const auto r2c = hungarian(c);
  EXPECT_DOUBLE_EQ(totalCost(c, r2c), 5.0);  // (0,1) + (1,0) + (2,2) = 1 + 2 + 2
}

TEST(Hungarian, GreedyWouldBeWrong) {
  // Greedy picks (0,0)=1 then is forced into (1,1)=100. Optimal is 2 + 2.
  Eigen::MatrixXd c(2, 2);
  c << 1, 2,
       2, 100;
  EXPECT_DOUBLE_EQ(totalCost(c, hungarian(c)), 4.0);
}

TEST(Hungarian, EmptyAndRectangular) {
  EXPECT_TRUE(hungarian(Eigen::MatrixXd(0, 3)).empty());
  EXPECT_EQ(hungarian(Eigen::MatrixXd::Zero(2, 0)), std::vector<int>({-1, -1}));

  Eigen::MatrixXd tall(3, 1);
  tall << 5, 1, 3;
  EXPECT_EQ(hungarian(tall), std::vector<int>({-1, 0, -1}));
}

TEST(Hungarian, MatchesBruteForceOnRandomMatrices) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(0.0, 10.0);
  std::uniform_int_distribution<int> dim(1, 6);
  for (int trial = 0; trial < 300; ++trial) {
    const int n = dim(rng), m = dim(rng);
    Eigen::MatrixXd c(n, m);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < m; ++j) c(i, j) = u(rng);
    const auto r2c = hungarian(c);

    // Valid: exactly min(n, m) assignments, no column used twice.
    std::vector<int> seen;
    for (int j : r2c) if (j >= 0) seen.push_back(j);
    std::sort(seen.begin(), seen.end());
    ASSERT_EQ(static_cast<int>(seen.size()), std::min(n, m));
    ASSERT_TRUE(std::adjacent_find(seen.begin(), seen.end()) == seen.end());

    ASSERT_NEAR(totalCost(c, r2c), bruteForce(c), 1e-9) << "trial " << trial;
  }
}

TEST(AssignWithGate, RejectsExpensivePairs) {
  Eigen::MatrixXd c(2, 2);
  c << 0.1, 0.9,
       0.9, 0.95;
  const auto r = assignWithGate(c, 0.5);
  ASSERT_EQ(r.matches.size(), 1u);
  EXPECT_EQ(r.matches[0], std::make_pair(0, 0));
  EXPECT_EQ(r.unmatched_rows, std::vector<int>({1}));
  EXPECT_EQ(r.unmatched_cols, std::vector<int>({1}));
}

TEST(AssignWithGate, InfinityMeansForbidden) {
  const double inf = std::numeric_limits<double>::infinity();
  Eigen::MatrixXd c(2, 2);
  c << inf, 0.2,
       0.3, inf;
  const auto r = assignWithGate(c, 1.0);
  ASSERT_EQ(r.matches.size(), 2u);
  EXPECT_EQ(r.matches[0], std::make_pair(0, 1));
  EXPECT_EQ(r.matches[1], std::make_pair(1, 0));
}

TEST(AssignWithGate, AllForbiddenLeavesEverythingUnmatched) {
  const double inf = std::numeric_limits<double>::infinity();
  Eigen::MatrixXd c = Eigen::MatrixXd::Constant(2, 3, inf);
  const auto r = assignWithGate(c, 1.0);
  EXPECT_TRUE(r.matches.empty());
  EXPECT_EQ(r.unmatched_rows.size(), 2u);
  EXPECT_EQ(r.unmatched_cols.size(), 3u);
}
