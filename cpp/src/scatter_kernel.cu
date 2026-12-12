#include <cuda_runtime.h>

#include <cstdint>

namespace velotrack {

namespace {
// Scatter (num_pillars, C) pillar features onto (C, grid_h, grid_w) BEV canvas.
// coords_yx has shape (num_pillars, 2) holding (row=y, col=x).
__global__ void scatterPillarsKernel(const float* __restrict__ pillar_feats,
                                     const int32_t* __restrict__ coords_yx,
                                     float* __restrict__ bev_canvas,
                                     int num_pillars,
                                     int channels,
                                     int grid_h,
                                     int grid_w) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = num_pillars * channels;
  if (idx >= total) return;

  const int p = idx / channels;
  const int c = idx % channels;
  const int y = coords_yx[2 * p];
  const int x = coords_yx[2 * p + 1];
  if (y < 0 || y >= grid_h || x < 0 || x >= grid_w) return;

  bev_canvas[(c * grid_h + y) * grid_w + x] = pillar_feats[idx];
}
}  // namespace

void launchScatterPillars(const float* d_pillar_feats,
                          const int32_t* d_coords_yx,
                          float* d_bev_canvas,
                          int num_pillars,
                          int channels,
                          int grid_h,
                          int grid_w,
                          cudaStream_t stream) {
  const int total = num_pillars * channels;
  if (total <= 0) return;
  constexpr int kThreads = 256;
  const int blocks = (total + kThreads - 1) / kThreads;
  scatterPillarsKernel<<<blocks, kThreads, 0, stream>>>(
      d_pillar_feats, d_coords_yx, d_bev_canvas, num_pillars, channels, grid_h, grid_w);
}

}  // namespace velotrack
