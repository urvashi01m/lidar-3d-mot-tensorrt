#include "velotrack/hungarian.hpp"

#include <cmath>
#include <limits>

namespace velotrack {

namespace {
// Kuhn-Munkres with dual potentials (shortest augmenting path), for n <= m.
// Invariant: u[i] + v[j] <= c[i][j] for all i, j (feasible dual); assigned pairs are
// "tight" (equality). Each row is added by growing a Dijkstra-like search over reduced
// costs c[i][j] - u[i] - v[j] >= 0 until a free column is reached, then the path is
// flipped. 1-based indices; column 0 is a sentinel holding the row being inserted.
std::vector<int> solveRowsLeCols(const Eigen::MatrixXd& c) {
  const int n = static_cast<int>(c.rows()), m = static_cast<int>(c.cols());
  const double kInf = std::numeric_limits<double>::infinity();
  std::vector<double> u(n + 1, 0.0), v(m + 1, 0.0);
  std::vector<int> p(m + 1, 0), way(m + 1, 0);  // p[j] = row matched to column j

  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(m + 1, kInf);
    std::vector<char> used(m + 1, false);
    do {
      used[j0] = true;
      const int i0 = p[j0];
      double delta = kInf;
      int j1 = 0;
      for (int j = 1; j <= m; ++j) {
        if (used[j]) continue;
        const double cur = c(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (int j = 0; j <= m; ++j) {  // shift potentials by the smallest slack
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
        else { minv[j] -= delta; }
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {  // augment along the alternating path back to the sentinel
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }

  std::vector<int> row_to_col(n, -1);
  for (int j = 1; j <= m; ++j) {
    if (p[j] != 0) row_to_col[p[j] - 1] = j - 1;
  }
  return row_to_col;
}
}  // namespace

std::vector<int> hungarian(const Eigen::MatrixXd& cost) {
  const int n = static_cast<int>(cost.rows()), m = static_cast<int>(cost.cols());
  if (n == 0 || m == 0) return std::vector<int>(n, -1);
  if (n <= m) return solveRowsLeCols(cost);

  // More rows than columns: solve the transpose, then invert the mapping.
  const std::vector<int> col_to_row = solveRowsLeCols(cost.transpose());
  std::vector<int> row_to_col(n, -1);
  for (int j = 0; j < m; ++j) row_to_col[col_to_row[j]] = j;
  return row_to_col;
}

AssignmentResult assignWithGate(const Eigen::MatrixXd& cost, double max_cost) {
  const int n = static_cast<int>(cost.rows()), m = static_cast<int>(cost.cols());
  AssignmentResult res;

  // Replace forbidden (+inf / NaN) entries with a "big M" that is larger than any sum of
  // real costs, so the solver prefers any valid pairing, and the gate below rejects it.
  double max_finite = 0.0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < m; ++j)
      if (std::isfinite(cost(i, j))) max_finite = std::max(max_finite, std::abs(cost(i, j)));
  const double big_m = (max_finite + std::abs(max_cost) + 1.0) * (std::max(n, m) + 1);
  Eigen::MatrixXd c = cost.unaryExpr([big_m](double x) { return std::isfinite(x) ? x : big_m; });

  const std::vector<int> row_to_col = hungarian(c);
  std::vector<char> col_used(m, false);
  for (int i = 0; i < n; ++i) {
    const int j = row_to_col[i];
    if (j >= 0 && std::isfinite(cost(i, j)) && cost(i, j) <= max_cost) {
      res.matches.emplace_back(i, j);
      col_used[j] = true;
    } else {
      res.unmatched_rows.push_back(i);
    }
  }
  for (int j = 0; j < m; ++j)
    if (!col_used[j]) res.unmatched_cols.push_back(j);
  return res;
}

}  // namespace velotrack
