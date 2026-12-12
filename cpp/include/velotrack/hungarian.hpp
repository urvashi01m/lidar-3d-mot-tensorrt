#pragma once
#include <Eigen/Dense>
#include <utility>
#include <vector>

namespace velotrack {

// Optimal assignment (minimum total cost) for an n x m cost matrix, n and m arbitrary.
// Returns row_to_col of size n: the column assigned to each row, or -1 if the row is
// unassigned (only possible when n > m). Exactly min(n, m) pairs are assigned.
// Complexity O(min(n,m)^2 * max(n,m)). Costs must be finite.
std::vector<int> hungarian(const Eigen::MatrixXd& cost);

struct AssignmentResult {
  std::vector<std::pair<int, int>> matches;  // (row, col)
  std::vector<int> unmatched_rows;
  std::vector<int> unmatched_cols;
};

// Hungarian + gating: solve the optimal assignment, then reject pairs whose cost exceeds
// max_cost. Entries may be +inf (forbidden pair, e.g. class mismatch); they are replaced
// by a large finite value internally so the solver stays numerically valid.
AssignmentResult assignWithGate(const Eigen::MatrixXd& cost, double max_cost);

}  // namespace velotrack
