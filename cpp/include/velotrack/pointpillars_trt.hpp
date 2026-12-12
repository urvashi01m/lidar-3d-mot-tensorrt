#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "velotrack/trt_engine.hpp"

namespace velotrack {

struct PointPillarsTimings {
  float h2d_ms = 0.0f;
  float pfe_ms = 0.0f;
  float scatter_ms = 0.0f;
  float rpn_ms = 0.0f;
  float d2h_ms = 0.0f;
  float total_gpu_ms = 0.0f;  // PFE + Scatter + RPN/Head on GPU
};

struct PointPillarsRawOutput {
  std::vector<float> cls_score;     // (1, 140, 200, 200)
  std::vector<float> bbox_pred;     // (1, 126, 200, 200)
  std::vector<float> dir_cls_pred;  // (1, 28,  200, 200)
  PointPillarsTimings timings;
};

// Split-graph PointPillars inference in C++17 + CUDA + TensorRT (enqueueV3):
//   PFE (.engine) -> CUDA scatter kernel -> RPN/Head (.engine)
// All GPU buffers are pre-allocated once at construction (zero per-frame cudaMalloc).
class PointPillarsTRT {
 public:
  static constexpr int kMaxPillars = 40000;
  static constexpr int kPointsPerPillar = 64;
  static constexpr int kPillarInDims = 10;
  static constexpr int kPillarChannels = 64;
  static constexpr int kGridH = 400;
  static constexpr int kGridW = 400;
  static constexpr int kFeatH = 200;
  static constexpr int kFeatW = 200;
  static constexpr size_t kClsCount = 140ULL * kFeatH * kFeatW;
  static constexpr size_t kRegCount = 126ULL * kFeatH * kFeatW;
  static constexpr size_t kDirCount = 28ULL * kFeatH * kFeatW;

  PointPillarsTRT(const std::string& pfe_engine_path, const std::string& rpn_engine_path);
  ~PointPillarsTRT();

  PointPillarsTRT(const PointPillarsTRT&) = delete;
  PointPillarsTRT& operator=(const PointPillarsTRT&) = delete;

  // Run full GPU pipeline on host-staged pillar arrays.
  // If copy_outputs_to_host is false, skips D2H copy (useful for GPU-only benchmarking).
  PointPillarsRawOutput infer(const float* pillar_feats,
                              const float* point_mask,
                              const int32_t* coords_yx,
                              int num_pillars,
                              bool copy_outputs_to_host = true);

 private:
  TrtEngine pfe_;
  TrtEngine rpn_;
  CudaStream stream_;

  DeviceBuffer d_pillar_feats_;
  DeviceBuffer d_point_mask_;
  DeviceBuffer d_coords_yx_;
  DeviceBuffer d_pillar_out_;
  DeviceBuffer d_bev_;
  DeviceBuffer d_cls_;
  DeviceBuffer d_reg_;
  DeviceBuffer d_dir_;

  cudaEvent_t ev_[6]{};
};

}  // namespace velotrack
