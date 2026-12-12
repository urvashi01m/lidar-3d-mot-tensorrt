# velotrack-rt
Real-time 3D LiDAR detection and multi-object tracking in C++17, TensorRT, and ROS 2 on nuScenes.

## Status

| Phase | Component | State |
|---|---|---|
| 1 | Core C++17 geometry (rotated BEV IoU, 3D IoU/GIoU) | done |
| 1 | 3D constant-velocity Kalman filter (Eigen) | done |
| 1 | Hungarian assignment + gated association | done |
| 1 | Tracker lifecycle (Tentative / Confirmed / coasting / deletion) | done |
| 2 | nuScenes-mini offline eval (AMOTA/AMOTP/IDS), ONNX -> TensorRT FP16 | planned |
| 3 | ROS 2 Jazzy node, camera projection, stress tests | planned |

## Build & test

Requirements: CMake >= 3.22, a C++17 compiler. Eigen 3.4 and GoogleTest are used from the
system if installed, otherwise downloaded automatically by CMake (no root needed).

```bash
cmake -S . -B build -G Ninja          # or omit -G Ninja to use Make
cmake --build build
ctest --test-dir build --output-on-failure

# Debug build with AddressSanitizer + UndefinedBehaviorSanitizer
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DVELOTRACK_SANITIZE=ON
cmake --build build-asan && ctest --test-dir build-asan
```

## Layout

```
cpp/include/velotrack/   public headers (types, geometry, kalman_filter, hungarian, tracker)
cpp/src/                 implementations -> static library velotrack_core
tests/                   GoogleTest unit tests, one executable per module
```
