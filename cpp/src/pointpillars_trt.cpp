#include "velotrack/pointpillars_trt.hpp"

#include <stdexcept>

namespace velotrack {

// Defined in scatter_kernel.cu.
void launchScatterPillars(const float* d_pillar_feats,
                          const int32_t* d_coords_yx,
                          float* d_bev_canvas,
                          int num_pillars,
                          int channels,
                          int grid_h,
                          int grid_w,
                          cudaStream_t stream);

PointPillarsTRT::PointPillarsTRT(const std::string& pfe_engine_path,
                                 const std::string& rpn_engine_path)
    : pfe_(pfe_engine_path),
      rpn_(rpn_engine_path),
      d_pillar_feats_(static_cast<size_t>(kMaxPillars) * kPointsPerPillar * kPillarInDims *
                      sizeof(float)),
      d_point_mask_(static_cast<size_t>(kMaxPillars) * kPointsPerPillar * sizeof(float)),
      d_coords_yx_(static_cast<size_t>(kMaxPillars) * 2 * sizeof(int32_t)),
      d_pillar_out_(static_cast<size_t>(kMaxPillars) * kPillarChannels * sizeof(float)),
      d_bev_(static_cast<size_t>(kPillarChannels) * kGridH * kGridW * sizeof(float)),
      d_cls_(kClsCount * sizeof(float)),
      d_reg_(kRegCount * sizeof(float)),
      d_dir_(kDirCount * sizeof(float)) {
  // Bind static addresses once.
  pfe_.setTensorAddress("pillar_feats", d_pillar_feats_.data());
  pfe_.setTensorAddress("point_mask", d_point_mask_.data());
  pfe_.setTensorAddress("pillar_out", d_pillar_out_.data());

  rpn_.setTensorAddress("bev_canvas", d_bev_.data());
  rpn_.setTensorAddress("cls_score", d_cls_.data());
  rpn_.setTensorAddress("bbox_pred", d_reg_.data());
  rpn_.setTensorAddress("dir_cls_pred", d_dir_.data());

  for (auto& e : ev_) cudaEventCreate(&e);
}

PointPillarsTRT::~PointPillarsTRT() {
  for (auto& e : ev_) {
    if (e) cudaEventDestroy(e);
  }
}

PointPillarsRawOutput PointPillarsTRT::infer(const float* pillar_feats,
                                             const float* point_mask,
                                             const int32_t* coords_yx,
                                             int num_pillars,
                                             bool copy_outputs_to_host) {
  if (num_pillars < 1 || num_pillars > kMaxPillars) {
    throw std::invalid_argument("num_pillars out of range [1, 40000]");
  }

  cudaStream_t s = stream_.get();
  const size_t pf_bytes =
      static_cast<size_t>(num_pillars) * kPointsPerPillar * kPillarInDims * sizeof(float);
  const size_t pm_bytes = static_cast<size_t>(num_pillars) * kPointsPerPillar * sizeof(float);
  const size_t co_bytes = static_cast<size_t>(num_pillars) * 2 * sizeof(int32_t);

  // Set dynamic PFE input shapes for this frame's pillar count.
  nvinfer1::Dims3 pf_dims{num_pillars, kPointsPerPillar, kPillarInDims};
  nvinfer1::Dims3 pm_dims{num_pillars, kPointsPerPillar, 1};
  pfe_.setInputShape("pillar_feats", pf_dims);
  pfe_.setInputShape("point_mask", pm_dims);

  cudaEventRecord(ev_[0], s);
  d_pillar_feats_.copyFromHostAsync(pillar_feats, pf_bytes, s);
  d_point_mask_.copyFromHostAsync(point_mask, pm_bytes, s);
  d_coords_yx_.copyFromHostAsync(coords_yx, co_bytes, s);

  cudaEventRecord(ev_[1], s);
  pfe_.enqueue(s);

  cudaEventRecord(ev_[2], s);
  d_bev_.zeroAsync(s);
  launchScatterPillars(static_cast<const float*>(d_pillar_out_.data()),
                       static_cast<const int32_t*>(d_coords_yx_.data()),
                       static_cast<float*>(d_bev_.data()), num_pillars, kPillarChannels, kGridH,
                       kGridW, s);

  cudaEventRecord(ev_[3], s);
  rpn_.enqueue(s);

  cudaEventRecord(ev_[4], s);
  PointPillarsRawOutput out;
  if (copy_outputs_to_host) {
    out.cls_score.resize(kClsCount);
    out.bbox_pred.resize(kRegCount);
    out.dir_cls_pred.resize(kDirCount);
    d_cls_.copyToHostAsync(out.cls_score.data(), kClsCount * sizeof(float), s);
    d_reg_.copyToHostAsync(out.bbox_pred.data(), kRegCount * sizeof(float), s);
    d_dir_.copyToHostAsync(out.dir_cls_pred.data(), kDirCount * sizeof(float), s);
  }
  cudaEventRecord(ev_[5], s);
  stream_.synchronize();

  cudaEventElapsedTime(&out.timings.h2d_ms, ev_[0], ev_[1]);
  cudaEventElapsedTime(&out.timings.pfe_ms, ev_[1], ev_[2]);
  cudaEventElapsedTime(&out.timings.scatter_ms, ev_[2], ev_[3]);
  cudaEventElapsedTime(&out.timings.rpn_ms, ev_[3], ev_[4]);
  cudaEventElapsedTime(&out.timings.d2h_ms, ev_[4], ev_[5]);
  cudaEventElapsedTime(&out.timings.total_gpu_ms, ev_[1], ev_[4]);
  return out;
}

}  // namespace velotrack
