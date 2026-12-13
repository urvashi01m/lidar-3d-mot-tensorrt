cmake_minimum_required(VERSION 3.22)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()
project(velotrack_rt VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Prefer a system Eigen; otherwise download it (header-only, no root needed).
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
  message(STATUS "System Eigen3 not found - fetching Eigen 3.4.0")
  include(FetchContent)
  FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz)
  set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
  set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(eigen)
endif()

# AddressSanitizer + UndefinedBehaviorSanitizer (debug aid; used in CI).
option(VELOTRACK_SANITIZE "Build with ASan + UBSan" OFF)
if(VELOTRACK_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

# Core library: geometry + Kalman filter + Hungarian + tracker (no ROS/CUDA deps).
add_library(velotrack_core STATIC
  cpp/src/geometry.cpp
  cpp/src/kalman_filter.cpp
  cpp/src/hungarian.cpp
  cpp/src/tracker.cpp
  cpp/src/projection.cpp
)
target_include_directories(velotrack_core PUBLIC cpp/include)
target_link_libraries(velotrack_core PUBLIC Eigen3::Eigen)
target_compile_options(velotrack_core PRIVATE -Wall -Wextra -Wpedantic)

option(VELOTRACK_BUILD_TESTS "Build unit tests" ON)
if(VELOTRACK_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# Offline CLI used by the nuScenes evaluation scripts (python/).
add_executable(velotrack_track_csv tools/track_csv.cpp)
target_link_libraries(velotrack_track_csv PRIVATE velotrack_core)
target_compile_options(velotrack_track_csv PRIVATE -Wall -Wextra -Wpedantic)

# Optional C++17 TensorRT (enqueueV3) + CUDA scatter wrapper. Kept OFF by default so
# CPU-only machines and GitHub Actions CI build without CUDA/TensorRT.
option(VELOTRACK_BUILD_TRT "Build TensorRT C++ inference wrapper (requires CUDA + TensorRT)" OFF)
if(VELOTRACK_BUILD_TRT)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(TENSORRT_INCLUDE_DIR "" CACHE PATH "Path containing NvInfer.h")
  set(TENSORRT_LIB_DIR "" CACHE PATH "Path containing libnvinfer.so*")

  find_path(TRT_INC NvInfer.h HINTS "${TENSORRT_INCLUDE_DIR}" /usr/include /usr/include/x86_64-linux-gnu REQUIRED)
  find_library(TRT_LIB NAMES nvinfer libnvinfer.so.11 libnvinfer.so.10
               HINTS "${TENSORRT_LIB_DIR}" /usr/lib/x86_64-linux-gnu REQUIRED)

  add_library(velotrack_trt STATIC
    cpp/src/trt_engine.cpp
    cpp/src/pointpillars_trt.cpp
    cpp/src/scatter_kernel.cu
  )
  target_include_directories(velotrack_trt PUBLIC cpp/include)
  target_include_directories(velotrack_trt SYSTEM PUBLIC "${TRT_INC}")
  target_link_libraries(velotrack_trt PUBLIC CUDA::cudart "${TRT_LIB}")
  set_target_properties(velotrack_trt PROPERTIES CUDA_ARCHITECTURES "86;75;89")
  target_compile_options(velotrack_trt PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)

  add_executable(velotrack_bench_trt tools/bench_trt.cpp)
  target_link_libraries(velotrack_bench_trt PRIVATE velotrack_trt)
  # Embed RPATH when linking against a non-system TensorRT lib dir (e.g., conda pip wheel).
  if(TENSORRT_LIB_DIR)
    set_target_properties(velotrack_bench_trt PROPERTIES BUILD_RPATH "${TENSORRT_LIB_DIR}")
  endif()
endif()
