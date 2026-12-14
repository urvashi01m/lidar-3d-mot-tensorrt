# lidar-3d-mot-tensorrt

3D LiDAR detection, multi-object tracking, and camera projection in C++17, CUDA, and TensorRT on nuScenes (`v1.0-mini`).

I built this to understand the full perception pipeline without hiding behind a big framework like mmdetection3d. The 3D geometry (rotated BEV IoU/GIoU), constant-velocity Kalman filter, Hungarian assignment, tracker lifecycle, camera projection, and TensorRT `enqueueV3` inference wrapper are all written in C++17. For detection, I reimplemented PointPillars in standalone PyTorch so I could load the pretrained OpenMMLab nuScenes weights directly and export clean split-graph ONNX/TensorRT engines.

![demo on nuScenes-mini scene-0061](docs/demo_scene0061.gif)

`scene-0061` from `nuScenes-mini` (39 keyframes played at 4 fps). Left is `CAM_FRONT` with projected 3D tracks; right is the BEV LiDAR point cloud with oriented boxes and Kalman velocity arrows in matching colors.

## How it is put together

```mermaid
flowchart LR
  A["nuScenes LiDAR\n(10 sweeps)"] --> B["Voxelization\n(P x 64 x 10)"]
  B --> C["PFE\nTensorRT FP16\n(dynamic P)"]
  C --> D["CUDA Scatter\n(64 x 400 x 400)"]
  D --> E["RPN + Head\nTensorRT FP16"]
  E --> F["Decode + NMS\n(global frame)"]
  F --> G["C++17 Tracker\nKF + GIoU3D + Hungarian"]
  G --> H["TrackingEval\n(AMOTA / AMOTP / IDS)"]
  G --> I["C++ Projection\n(CAM_FRONT)"]
```

PointPillars is split into two engines (`pfe_fp16.engine` and `rpn_head_fp16.engine`) with the pillar-to-BEV scatter done in a small CUDA kernel (`cpp/src/scatter_kernel.cu`) in between. Keeping scatter outside ONNX avoids dynamic `ScatterND` and `NonZero` issues when building TensorRT engines.

## Numbers

Tested on an NVIDIA RTX A6000 (driver 580.196.07, CUDA 12.8, TensorRT 11.5.0.63, Ubuntu 24.04, `g++ 13.3`). Tracking is scored with `nuscenes-devkit 1.2.0` (`TrackingEval`).

### Tracking on `nuScenes v1.0-mini`

| Split | Input | Frames | AMOTA | AMOTP | MOTA | IDS | Car AMOTA |
|---|---|---:|---:|---:|---:|---:|---:|
| `mini_train` (8 scenes) | Clean GT (sanity check) | 323 | 0.9158 | 0.144 m | 0.9290 | 9 | 0.9108 |
| `mini_train` (8 scenes) | Noisy GT (0.25 m noise, 10% drop, 2 FP/fr, 5% flip) | 323 | 0.8385 | 0.560 m | 0.8460 | 152 | 0.8477 |
| `mini_train` (8 scenes) | PointPillars (PyTorch FP32, 10 sweeps) | 323 | 0.5109 | 1.095 m | 0.4881 | 54 | 0.7479 |
| `mini_train` (8 scenes) | PointPillars (TensorRT FP16, 10 sweeps) | 323 | 0.5111 | 1.095 m | 0.4880 | 64 | 0.7473 |
| `mini_val` (2 scenes) | PointPillars (PyTorch FP32, 10 sweeps) | 81 | 0.5441 | 1.043 m | 0.5483 | 43 | 0.7427 |

`mini_val` only has 2 scenes and no trailers at all (`trailer: nan`), so I used `mini_train` (8 scenes, all 7 classes present) as the main benchmark. On `mini_train`, per-class AMOTA is: trailer 0.800, bus 0.779, car 0.748, pedestrian 0.610, truck 0.532, motorcycle 0.108, bicycle 0.000. PointPillars misses most bicycles and motorcycles on sparse 32-beam LiDAR.

### GPU latency and VRAM (RTX A6000)

Timed over 30 real 10-sweep `nuScenes-mini` frames (after 10 warmup frames). Each Python backend runs in its own subprocess so CUDA contexts do not share VRAM, and TF32 is turned off for true FP32 baselines.

| Backend | PFE (ms) | Scatter (ms) | RPN/Head (ms) | GPU Mean (ms) | p95 (ms) | GPU FPS | Peak VRAM | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 29.51 | 0.31 | 9.72 | 39.55 | 50.05 | 25.3 | 6656 MB | 1.00x |
| ONNX Runtime FP32 (CUDA IO-Binding) | 34.45 | 0.24 | 11.33 | 46.02 | 56.34 | 21.7 | 9300 MB | 0.86x |
| TensorRT 11.5 FP16 (Python) | 4.19 | 0.33 | 0.99 | 5.50 | 6.26 | 181.8 | 2982 MB | 7.19x |
| C++17 TensorRT FP16 (`enqueueV3`) | 6.13 | 0.11 | 0.89 | 7.14 | 8.17 | 140.1 | 1600 MB | - |

Two caveats on those numbers:
- The Python VRAM numbers include PyTorch's CUDA context plus 30 pre-staged frames (~1.5 GB), which is why the standalone C++ process uses much less memory (1600 MB).
- The C++ row was timed over 50 runs on `sample[15]` (19,604 pillars, heavier than average). Its raw head outputs matched Python TensorRT FP16 bit-for-bit (`max_abs_diff = 0.0`). Host copies in C++ currently take `H2D = 9.23 ms` and `D2H = 17.10 ms` because `std::vector<float>` is pageable memory and the 3 raw head tensors are ~47 MB per frame.

### Stress tests (`mini_train`, 323 frames, TensorRT FP16 + C++ tracker)

| Scenario | What changed | AMOTA | AMOTP | IDS | Car AMOTA |
|---|---|---:|---:|---:|---:|
| `baseline_10sweeps` | nominal | 0.5111 | 1.095 m | 64 | 0.7473 |
| `extrinsic_rot_0.5deg` | 0.5 deg yaw, 0.25 deg pitch/roll | 0.5136 | 1.129 m | 72 | 0.7498 |
| `extrinsic_rot_1.0deg` | 1.0 deg yaw, 0.5 deg pitch/roll | 0.5108 | 1.157 m | 59 | 0.7499 |
| `extrinsic_rot_2.0deg` | 2.0 deg yaw, 1.0 deg pitch/roll | 0.4743 | 1.366 m | 59 | 0.7170 |
| `sweeps_5` | 5 sweeps instead of 10 | 0.4784 | 1.146 m | 63 | 0.7228 |
| `sweeps_1` | single sweep only | 0.3992 | 1.249 m | 74 | 0.6330 |
| `point_drop_50pct` | 10 sweeps, 50% random point drop | 0.4799 | 1.169 m | 49 | 0.6961 |

Small calibration errors (0.5 to 1.0 deg) barely move AMOTA because nuScenes matches within 2 m, though AMOTP climbs right away. At 2 deg, far objects shift by ~1.5 m and AMOTA drops ~3.7 points. Dropping from 10 sweeps to 1 hurts a lot more (-11.2 pts) than randomly dropping half the points across 10 sweeps (-3.1 pts), since PointPillars leans heavily on multi-sweep accumulation on nuScenes.

## Things I ran into (honest notes)

- **Python pre/post-processing is still the real bottleneck.** TensorRT runs the network in ~5.5 to 7.1 ms, but offline voxelization (~144 ms) and Shapely rotated NMS (~151 ms) are still in Python. Until voxelization and decoding move to C++/CUDA (with pinned host memory), end-to-end wall time is not real-time yet.
- **Cross-class NMS looked better visually but hurt AMOTA.** Looking at `CAM_FRONT`, PointPillars sometimes puts both a `truck` and a `car` box on the same box-truck. Adding cross-class BEV NMS (`IoU > 0.5`) fixed the double box in the video, but dropped `mini_train` AMOTA from 0.5109 to 0.4820 (and raised IDS from 54 to 65) because nuScenes scores every class separately. I kept it off by default (`cross_class_nms_thr=0.0`) and left it as a flag for cleaner renders.
- **TF32 tripped up my first ONNX parity check.** On the A6000, ONNX Runtime CUDA uses TF32 by default, which gave ~4e-2 error against PyTorch FP32 until I turned TF32 off on both sides (`use_tf32=0`). After that, PFE diff dropped to `0.0` and head outputs to ~`1e-5`.
- **TensorRT 11 removed `BuilderFlag.FP16`.** TensorRT 11 uses strongly-typed networks instead of the old weak-typing FP16 flag, so I wrapped the PyTorch modules to run weights/compute in FP16 with FP32 I/O boundaries (`HalfComputeWrapper`) and built with `STRONGLY_TYPED`. FP16 boxes stayed within 0.05 to 1.16 cm of FP32 and kept the same AMOTA (0.5111 vs 0.5109).
- **Mini split only & no ROS 2 yet.** I only ran `v1.0-mini` (10 scenes) due to disk space, and I haven't wrapped `velotrack_core` in a ROS 2 node yet.

## Build and run

### C++17 core + unit tests (CPU only)

Needs CMake >= 3.22 and a C++17 compiler. Eigen 3.4 and GoogleTest are used from the system if present, otherwise CMake downloads them into `build/`.

```bash
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure   # 51 tests

# Debug + ASan/UBSan
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DVELOTRACK_SANITIZE=ON
cmake --build build-asan && ctest --test-dir build-asan --output-on-failure
```

### Optional C++17 TensorRT + CUDA build

```bash
cmake -S . -B build-trt -G Ninja \
  -DVELOTRACK_BUILD_TRT=ON \
  -DVELOTRACK_BUILD_TESTS=OFF \
  -DTENSORRT_INCLUDE_DIR=/path/to/trt_include \
  -DTENSORRT_LIB_DIR=/path/to/trt_lib
cmake --build build-trt
./build-trt/velotrack_bench_trt build/engines/pfe_fp16.engine build/engines/rpn_head_fp16.engine --pillars 16000 --iters 50
```

### Offline nuScenes evaluation, export, and demo

Put the OpenMMLab PointPillars nuScenes weights (`hv_pointpillars_secfpn_sbn-all_4x8_2x_nus-3d`) at `weights/pointpillars_nus.pth` (gitignored), then:

```bash
# PointPillars + C++ tracker + TrackingEval
python python/run_detector.py --dataroot /path/to/nuscenes --eval-set mini_train
python python/run_nuscenes.py --dataroot /path/to/nuscenes --eval-set mini_train \
  --mode detections_json --detections-json build/nuscenes_eval/detections_mini_train.json --min-birth-score 0.25

# ONNX export -> TensorRT FP16 build -> 3-backend benchmark
python python/export_onnx.py
python python/build_trt_engines.py
python python/benchmark_backends.py

# Render CAM_FRONT overlays (add --show-gt to draw nuScenes GT in white) or demo GIF
python python/render_cam_front.py --scene scene-0061 --max-frames 10 --show-gt
python python/make_demo_gif.py --scene scene-0061 --fps 4

# Stress tests
python python/stress_test.py --eval-set mini_train
```

## Layout

```
cpp/include/velotrack/   types, geometry, kalman_filter, hungarian, tracker, projection, trt_engine, pointpillars_trt
cpp/src/                 C++ implementations + scatter_kernel.cu
tools/                   velotrack_track_csv (offline CLI), velotrack_bench_trt (C++ TRT bench)
tests/                   GoogleTest unit tests + CLI end-to-end tests
python/                  PointPillars, nuScenes runner, ONNX/TRT scripts, benchmarks, stress tests, renderers
docs/                    demo_scene0061.gif
.github/workflows/       GitHub Actions CI (gcc Release, clang Release, gcc Debug + ASan/UBSan)
```
