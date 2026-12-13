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
velotrack_add_test(test_projection)

# End-to-end tests of the CLI. No shell wrappers: the repo path contains a space, and a
# failing wrapper would make the WILL_FAIL test pass for the wrong reason.
# Smoke: track 0 must survive the empty frame 2 and be reported in frame 3; the ghost
# (Tentative after warm-up) must not be reported.
add_test(NAME track_csv_smoke
  COMMAND velotrack_track_csv ${CMAKE_CURRENT_SOURCE_DIR}/data_track_csv_smoke.txt -)
set_tests_properties(track_csv_smoke PROPERTIES
  PASS_REGULAR_EXPRESSION "\n3,0,[^\n]*\n$"
  FAIL_REGULAR_EXPRESSION "50\\.0000")
# Malformed input must be rejected with a parse error (checked by message, not exit code).
add_test(NAME track_csv_rejects_garbage
  COMMAND velotrack_track_csv ${CMAKE_CURRENT_SOURCE_DIR}/data_track_csv_garbage.txt -)
set_tests_properties(track_csv_rejects_garbage PROPERTIES
  PASS_REGULAR_EXPRESSION "error: malformed record at line 1")
