// velotrack_bench_trt: Pure-C++17 TensorRT (enqueueV3) latency, VRAM, and parity tool.
//
// Usage:
//   velotrack_bench_trt <pfe.engine> <rpn_head.engine> [num_pillars=16000] [iters=50]
//   velotrack_bench_trt <pfe.engine> <rpn_head.engine> --frame <frame.bin> [--dump-out <out.bin>]
//
// Binary frame format (little-endian):
//   int32 num_pillars
//   float32[num_pillars * 64 * 10] pillar_feats
//   float32[num_pillars * 64]      point_mask
//   int32  [num_pillars * 2]       coords_yx
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "velotrack/pointpillars_trt.hpp"

using velotrack::PointPillarsTRT;

namespace {
double gpuUsedMB() {
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: " << argv[0]
              << " <pfe.engine> <rpn_head.engine> [--frame frame.bin] [--dump-out out.bin] "
                 "[--pillars N] [--iters K]\n";
    return 2;
  }

  const std::string pfe_path = argv[1];
  const std::string rpn_path = argv[2];
  std::string frame_path;
  std::string dump_path;
  int num_pillars = 16000;
  int iters = 50;
  int warmup = 10;

  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--frame" && i + 1 < argc) frame_path = argv[++i];
    else if (a == "--dump-out" && i + 1 < argc) dump_path = argv[++i];
    else if (a == "--pillars" && i + 1 < argc) num_pillars = std::stoi(argv[++i]);
    else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
  }

  std::vector<float> pf, pm;
  std::vector<int32_t> coords;
  if (!frame_path.empty()) {
    std::ifstream in(frame_path, std::ios::binary);
    if (!in) {
      std::cerr << "Cannot open frame file: " << frame_path << "\n";
      return 1;
    }
    in.read(reinterpret_cast<char*>(&num_pillars), sizeof(int32_t));
    pf.resize(static_cast<size_t>(num_pillars) * 64 * 10);
    pm.resize(static_cast<size_t>(num_pillars) * 64);
    coords.resize(static_cast<size_t>(num_pillars) * 2);
    in.read(reinterpret_cast<char*>(pf.data()), static_cast<std::streamsize>(pf.size() * 4));
    in.read(reinterpret_cast<char*>(pm.data()), static_cast<std::streamsize>(pm.size() * 4));
    in.read(reinterpret_cast<char*>(coords.data()), static_cast<std::streamsize>(coords.size() * 4));
  } else {
    pf.assign(static_cast<size_t>(num_pillars) * 64 * 10, 0.1f);
    pm.assign(static_cast<size_t>(num_pillars) * 64, 1.0f);
    coords.resize(static_cast<size_t>(num_pillars) * 2);
    for (int i = 0; i < num_pillars; ++i) {
      coords[2 * i] = (i / 400) % 400;
      coords[2 * i + 1] = i % 400;
    }
  }

  cudaFree(nullptr);  // initialize CUDA context before baseline VRAM reading
  const double base_vram = gpuUsedMB();

  PointPillarsTRT detector(pfe_path, rpn_path);

  // Warmup
  for (int i = 0; i < warmup; ++i) {
    detector.infer(pf.data(), pm.data(), coords.data(), num_pillars, false);
  }

  std::vector<float> h2d, pfe, scat, rpn, d2h, tot;
  double peak_vram = gpuUsedMB();
  for (int i = 0; i < iters; ++i) {
    const auto out = detector.infer(pf.data(), pm.data(), coords.data(), num_pillars, true);
    h2d.push_back(out.timings.h2d_ms);
    pfe.push_back(out.timings.pfe_ms);
    scat.push_back(out.timings.scatter_ms);
    rpn.push_back(out.timings.rpn_ms);
    d2h.push_back(out.timings.d2h_ms);
    tot.push_back(out.timings.total_gpu_ms);
    peak_vram = std::max(peak_vram, gpuUsedMB());
  }

  if (!dump_path.empty()) {
    const auto out = detector.infer(pf.data(), pm.data(), coords.data(), num_pillars, true);
    std::ofstream fout(dump_path, std::ios::binary);
    fout.write(reinterpret_cast<const char*>(out.cls_score.data()),
               static_cast<std::streamsize>(out.cls_score.size() * sizeof(float)));
    fout.write(reinterpret_cast<const char*>(out.bbox_pred.data()),
               static_cast<std::streamsize>(out.bbox_pred.size() * sizeof(float)));
    fout.write(reinterpret_cast<const char*>(out.dir_cls_pred.data()),
               static_cast<std::streamsize>(out.dir_cls_pred.size() * sizeof(float)));
  }

  auto mean = [](const std::vector<float>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0f) / static_cast<float>(v.size());
  };
  std::sort(tot.begin(), tot.end());
  const float p50 = tot[tot.size() / 2];
  const float p95 = tot[(tot.size() * 95) / 100];
  const float m_tot = mean(tot);

  std::printf(
      "C++ TensorRT FP16 (enqueueV3) | pillars=%d | iters=%d\n"
      "  H2D=%.2f ms | PFE=%.2f ms | Scatter=%.2f ms | RPN/Head=%.2f ms | D2H=%.2f ms\n"
      "  GPU Total: mean=%.2f ms (%.1f FPS) | p50=%.2f ms | p95=%.2f ms | VRAM delta=%.0f MB\n",
      num_pillars, iters, mean(h2d), mean(pfe), mean(scat), mean(rpn), mean(d2h), m_tot,
      1000.0f / m_tot, p50, p95, std::max(0.0, peak_vram - base_vram));
  return 0;
}
