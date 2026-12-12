include(FetchContent)
find_package(GTest QUIET)
if(NOT GTest_FOUND)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()
include(GoogleTest)

# One executable per module keeps failures easy to localize.
function(velotrack_add_test name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE velotrack_core GTest::gtest_main)
  gtest_discover_tests(${name})
endfunction()

velotrack_add_test(test_types)
velotrack_add_test(test_geometry)
velotrack_add_test(test_kalman_filter)
velotrack_add_test(test_hungarian)
velotrack_add_test(test_tracker)
