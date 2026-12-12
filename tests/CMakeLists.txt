include(FetchContent)
find_package(GTest QUIET)
if(NOT GTest_FOUND)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()
include(GoogleTest)

# Test sources get added here step by step, e.g.:
#   add_executable(test_types test_types.cpp)
#   target_link_libraries(test_types PRIVATE velotrack_core GTest::gtest_main)
#   gtest_discover_tests(test_types)
