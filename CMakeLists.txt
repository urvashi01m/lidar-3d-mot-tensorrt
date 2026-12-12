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

# Core library: geometry + Kalman filter + Hungarian + tracker (no ROS/CUDA deps).
add_library(velotrack_core INTERFACE)
target_include_directories(velotrack_core INTERFACE cpp/include)
target_link_libraries(velotrack_core INTERFACE Eigen3::Eigen)
target_compile_options(velotrack_core INTERFACE -Wall -Wextra -Wpedantic)
# As .cpp files are added in later steps, switch to a normal library via
# target_sources() (see cpp/CMakeLists.txt once it exists).

option(VELOTRACK_BUILD_TESTS "Build unit tests" ON)
if(VELOTRACK_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
