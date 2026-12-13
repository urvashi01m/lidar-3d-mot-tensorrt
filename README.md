# velotrack-rt

3D LiDAR object detection, multi-object tracking (MOT), and camera projection in **C++17, CUDA, TensorRT, and Python**, evaluated on **nuScenes (`v1.0-mini`)**.

The goal of this project was to implement the core 3D tracking geometry and inference runtime from scratch rather than calling a black-box framework: rotated BEV polygon clipping, 3D IoU/GIoU, a 10-state Kalman filter with yaw wrapping and 180° heading-flip handling, Kuhn–Munkres assignment, split-graph PointPillars ONNX/TensorRT FP16 deployment (`enqueueV3`), and 3D-to-2D camera projection with near-plane clipping.

![velotrack-rt demo on nuScenes-mini scene-0061](docs/demo_scene0061.gif)
*`nuScenes-mini` (`scene-0061`, 39 keyframes at 2× playback): PointPillars detections tracked by the C++17 Kalman/Hungarian tracker, projected onto `CAM_FRONT` (left) alongside the synchronized BEV LiDAR point cloud, oriented boxes, and Kalman velocity vectors (right).*

## Pipeline

```mermaid
flowchart LR
  A["nuScenes LiDAR\n(10 sweeps)"] --> B["Voxelization\n(P x 64 x 10)"]
  B --> C["PFE Engine\nTensorRT FP16\n(dynamic P)"]
  C --> D["CUDA Scatter\nKernel\n(64 x 400 x 400)"]
  D --> E["RPN + Head Engine\nTensorRT FP16"]
  E --> F["Decode + NMS\n(global frame)"]
  F --> G["C++17 Tracker\nKF + GIoU3D + Hungarian"]
  G --> H["nuScenes TrackingEval\n(AMOTA / AMOTP / IDS)"]
  G --> I["C++ Projection\n(CAM_FRONT overlay)"]
```

PointPillars is split into two engines (`pfe_fp16.engine` and `rpn_head_fp16.engine`) with the pillar-to-BEV scatter implemented as a separate CUDA kernel (`cpp/src/scatter_kernel.cu`). Keeping scatter outside ONNX avoids dynamic `ScatterND` / `NonZero` export issues in TensorRT.

---

## Results

All GPU benchmarks were measured on an **NVIDIA RTX A6000** (driver `580.196.07`, CUDA `12.8`, TensorRT `11.5.0.63`, Ubuntu `24.04`, `g++ 13.3`). Tracking metrics use the official `nuscenes-devkit 1.2.0` `TrackingEval`.

### 1. Tracking Accuracy (`nuScenes v1.0-mini`)

| Split | Detector / Input | Frames | AMOTA ↑ | AMOTP ↓ | MOTA ↑ | IDS ↓ | Car AMOTA |
|---|---|---:|---:|---:|---:|---:|---:|
| `mini_train` (8 scenes) | Oracle GT (clean) | 323 | 0.9158 | 0.144 m | 0.9290 | 9 | 0.9108 |
| `mini_train` (8 scenes) | Synthetic noisy GT (σ=0.25 m, 10% drop, 2 FP/fr, 5% flip) | 323 | 0.8385 | 0.560 m | 0.8460 | 152 | 0.8477 |
| `mini_train` (8 scenes) | PointPillars (PyTorch FP32, 10 sweeps) | 323 | **0.5109** | **1.095 m** | 0.4881 | 54 | 0.7479 |
| `mini_train` (8 scenes) | PointPillars (TensorRT FP16, 10 sweeps) | 323 | **0.5111** | **1.095 m** | 0.4880 | 64 | 0.7473 |
| `mini_val` (2 scenes)* | PointPillars (PyTorch FP32, 10 sweeps) | 81 | 0.5441 | 1.043 m | 0.5483 | 43 | 0.7427 |

*\*`mini_val` only has 2 scenes and zero `trailer` annotations (`trailer: nan`), so `mini_train` (8 scenes, all 7 tracking classes present; pretrained weights were not trained on this split) is used as the main reference.*

Per-class AMOTA on `mini_train` (PointPillars + C++ tracker): `trailer` 0.800, `bus` 0.779, `car` 0.748, `pedestrian` 0.610, `truck` 0.532, `motorcycle` 0.108, `bicycle` 0.000. Weak recall on sparse two-wheelers is a known limitation of PointPillars on 32-beam LiDAR.

**Cross-class NMS ablation:** Visual inspection of `CAM_FRONT` showed occasional overlapping `truck` + `car` tracks on the same box-truck because NMS runs per class. Adding a cross-class BEV NMS pass (`IoU > 0.5`) removed the visual duplicates, but dropped `mini_train` AMOTA from **0.5109 → 0.4820** (and raised IDS `54 → 65`) because `TrackingEval` scores each class independently and suppressing an ambiguous `bus`/`truck` creates false negatives. Cross-class NMS is therefore kept off by default (`cross_class_nms_thr=0.0`) and exposed as an optional flag for cleaner visualization.

### 2. Inference Latency & Peak VRAM (RTX A6000)

Measured over 30 real 10-sweep `nuScenes-mini` frames (10 warmup frames), with each Python backend isolated in its own subprocess so CUDA contexts do not share VRAM. TF32 was disabled for true FP32 baselines.

| Backend | PFE (ms) | Scatter (ms) | RPN/Head (ms) | GPU Mean (ms) | p95 (ms) | GPU FPS | Peak VRAM | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 29.51 | 0.31 | 9.72 | 39.55 | 50.05 | 25.3 | 6,656 MB* | 1.00× |
| ONNX Runtime FP32 (CUDA IO-Binding) | 34.45 | 0.24 | 11.33 | 46.02 | 56.34 | 21.7 | 9,300 MB* | 0.86× |
| TensorRT 11.5 FP16 (Python `execute_async_v3`) | 4.19 | 0.33 | 0.99 | **5.50** | 6.26 | **181.8** | 2,982 MB* | **7.19×** |
| **C++17 TensorRT FP16 (`enqueueV3` + CUDA scatter)**† | 6.13 | **0.11** | **0.89** | **7.14** | 8.17 | **140.1** | **1,600 MB** | — |

*\*Python subprocess VRAM includes PyTorch's CUDA context and 30 pre-staged GPU frames (~1.5 GB).*
*†C++ benchmark ran 50 iterations on `sample[15]` (19,604 pillars, heavier than the 30-frame average). Outputs matched Python TensorRT FP16 bit-exactly (`max_abs_diff = 0.0` across all 11.76M floats). In C++, pageable host transfers currently take `H2D = 9.23 ms` and `D2H = 17.10 ms` (~47 MB raw head output per frame).*

**Numerical parity checks (5 real frames, 4.9k–19.6k pillars):**
- PyTorch FP32 vs. ONNX Runtime FP32 (`use_tf32=0`): PFE `0.000e+00`, head outputs `1.0e-5 – 6.9e-5`.
- PyTorch FP32 vs. TensorRT FP16: zero NaNs/Infs, mean decoded 3D box center shift **0.05 – 1.16 cm**, and zero AMOTA loss (`0.5111` vs `0.5109`).

### 3. Stress Tests (`mini_train`, 323 frames, TensorRT FP16 + C++ Tracker)

| Scenario | Perturbation | AMOTA ↑ | Δ AMOTA | AMOTP ↓ | IDS ↓ | Car AMOTA |
|---|---|---:|---:|---:|---:|---:|
| `baseline_10sweeps` | Nominal | 0.5111 | — | 1.095 m | 64 | 0.7473 |
| `extrinsic_rot_0.5deg` | 0.5° yaw / 0.25° pitch & roll | 0.5136 | +0.0025 | 1.129 m | 72 | 0.7498 |
| `extrinsic_rot_1.0deg` | 1.0° yaw / 0.5° pitch & roll | 0.5108 | −0.0003 | 1.157 m | 59 | 0.7499 |
| `extrinsic_rot_2.0deg` | 2.0° yaw / 1.0° pitch & roll | **0.4743** | **−0.0368** | **1.366 m** | 59 | 0.7170 |
| `sweeps_5` | 5 sweeps instead of 10 | 0.4784 | −0.0327 | 1.146 m | 63 | 0.7228 |
| `sweeps_1` | Single-sweep LiDAR | **0.3992** | **−0.1119** | **1.249 m** | 74 | 0.6330 |
| `point_drop_50pct` | 10 sweeps, 50% random point drop | 0.4799 | −0.0312 | 1.169 m | 49 | 0.6961 |

Takeaways: small mount miscalibrations (`0.5°–1.0°`) mostly degrade localization (`AMOTP`) before hurting `AMOTA` (2.0 m match radius), while `2.0°` shifts distant objects ~1.4–1.7 m and drops AMOTA by 3.7 pts. Losing temporal sweeps (`10 → 1`, −11.2 pts) hurts much more than dropping 50% of points randomly across 10 sweeps (−3.1 pts).

---

## Build & Run

### Core C++17 Library & Unit Tests (CPU only, no sudo needed)

Requirements: CMake ≥ 3.22, C++17 compiler (`g++` or `clang++`). Eigen 3.4 and GoogleTest are picked up from the system if installed, or fetched automatically by CMake.

```bash
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure   # 51 unit + CLI tests

# Debug build with AddressSanitizer + UndefinedBehaviorSanitizer
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DVELOTRACK_SANITIZE=ON
cmake --build build-asan && ctest --test-dir build-asan --output-on-failure
```

### Optional C++17 TensorRT + CUDA Build

```bash
cmake -S . -B build-trt -G Ninja \
  -DVELOTRACK_BUILD_TRT=ON \
  -DVELOTRACK_BUILD_TESTS=OFF \
  -DTENSORRT_INCLUDE_DIR=/path/to/trt_include \
  -DTENSORRT_LIB_DIR=/path/to/trt_lib
cmake --build build-trt
./build-trt/velotrack_bench_trt build/engines/pfe_fp16.engine build/engines/rpn_head_fp16.engine --pillars 16000 --iters 50
```

### Offline nuScenes-mini Evaluation, ONNX/TensorRT Export & Visualization

Download the OpenMMLab PointPillars nuScenes weights (`hv_pointpillars_secfpn_sbn-all_4x8_2x_nus-3d`) to `weights/pointpillars_nus.pth` (gitignored), then:

```bash
# 1. Run PointPillars + C++ tracker + official TrackingEval
python python/run_detector.py --dataroot /path/to/nuscenes --eval-set mini_train
python python/run_nuscenes.py --dataroot /path/to/nuscenes --eval-set mini_train \
  --mode detections_json --detections-json build/nuscenes_eval/detections_mini_train.json --min-birth-score 0.25

# 2. Split-graph ONNX export -> FP16 TensorRT engines -> 3-backend benchmark
python python/export_onnx.py
python python/build_trt_engines.py
python python/benchmark_backends.py

# 3. Render tracked 3D boxes (+ optional white GT overlay) onto CAM_FRONT
python python/render_cam_front.py --scene scene-0061 --max-frames 10 --show-gt

# 4. Run extrinsic-noise and dropout stress tests
python python/stress_test.py --eval-set mini_train
```

---

## Repository Layout

```
cpp/include/velotrack/
  types.hpp              BBox3D, TrackState, normalizeAngle()
  geometry.hpp           BEV corners, Sutherland-Hodgman clipping, shoelace, 3D IoU / GIoU
  kalman_filter.hpp      10-state constant-velocity KF (Eigen), yaw wrap, 180-deg flip handling
  hungarian.hpp          Kuhn-Munkres (potentials) + gated assignment
  tracker.hpp            GIoU/class-gated tracker lifecycle (Tentative / Confirmed / coasting)
  projection.hpp         3D-to-2D pinhole projection with near-plane edge clipping
  trt_engine.hpp         RAII DeviceBuffer, CudaStream, TensorRT enqueueV3 wrapper (optional)
  pointpillars_trt.hpp   Split-graph PFE -> CUDA scatter -> RPN/Head runner (optional)
cpp/src/                 Implementations + scatter_kernel.cu
tools/                   velotrack_track_csv (offline CLI), velotrack_bench_trt (C++ TRT bench)
tests/                   51 GoogleTest unit tests + CLI end-to-end CTests
python/                  Standalone PointPillars, nuScenes runner, ONNX/TRT export, benchmarks, stress tests, CAM_FRONT renderer
.github/workflows/ci.yml GitHub Actions CI (gcc Release, clang Release, gcc Debug + ASan/UBSan)
```

---

## Known Limitations & Next Steps

- **Pre/post-processing bottleneck in Python:** While TensorRT FP16 runs the neural network in `5.5–7.1 ms`, Python pillar voxelization (`~144 ms`) and Shapely rotated NMS (`~151 ms`) currently dominate offline end-to-end wall time. Moving voxelization and anchor decoding/NMS into C++/CUDA is required for true end-to-end real-time (>30 FPS) throughput.
- **Host-device transfer overhead in C++:** `velotrack_bench_trt` uses pageable `std::vector<float>` buffers (`H2D = 9.2 ms`, `D2H = 17.1 ms` for 47 MB of raw head tensors). Switching to pinned memory (`cudaHostAlloc`) and filtering boxes above `score_thr` on the GPU before D2H would cut transfer latency significantly.
- **Dataset size:** Evaluated on `v1.0-mini` (10 scenes total) rather than full `v1.0-val` (150 scenes) due to local disk constraints.
- **Small-object recall:** Pretrained PointPillars gets `0.00` AMOTA on `bicycle` and `0.11` on `motorcycle` on `mini_train`. Swapping the detector for CenterPoint would improve small-object recall without changing the C++ tracker.
- **TensorRT 11 engine portability:** TensorRT 11 removed legacy weak-typing `BuilderFlag.FP16`, so FP16 engines are built from strongly-typed FP16-compute ONNX (`HalfComputeWrapper`) and are tied to the GPU architecture (`sm_86`) and TensorRT version that built them.
- **ROS 2 integration:** Not yet added; `velotrack_core` has zero ROS dependencies so a thin `rclcpp` node (`PointCloud2` + `tf2` → `MarkerArray`) can wrap it cleanly later.
