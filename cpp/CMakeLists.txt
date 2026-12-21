cmake_minimum_required(VERSION 3.16)

# Standalone build of the wildfire rescue detector (C++).
#
# Needs the Neat Library (CMake package `SimaNeat`), OpenCV 4 and nlohmann_json. On a Modalix
# DevKit with the Neat Library installed these are found natively. To cross-compile from a Neat SDK
# container, pass the bundled toolchain file and point SYSROOT at the Modalix sysroot:
#
#   SYSROOT=<modalix-sysroot> CROSS_COMPILE=aarch64-linux-gnu- \
#     cmake -S cpp -B build -DCMAKE_TOOLCHAIN_FILE=cpp/cmake/toolchains/aarch64-modalix.cmake
#   cmake --build build -j

project(wildfire-rescue-detection LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(CTest)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(SUPPORT_ROOT "${CMAKE_CURRENT_LIST_DIR}/third_party/sima_neat_apps_support")

# --- Dependencies -----------------------------------------------------------------------------
find_package(SimaNeat CONFIG REQUIRED)
if (TARGET SimaNeat::sima_neat_shared)
  set(NEAT_TARGET SimaNeat::sima_neat_shared)
elseif (TARGET SimaNeat::sima_neat)
  set(NEAT_TARGET SimaNeat::sima_neat)
else()
  message(FATAL_ERROR "SimaNeat package found but it exports no sima_neat target")
endif()
find_package(nlohmann_json REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(OPENCV REQUIRED IMPORTED_TARGET opencv4)

# --- Vendored runtime helpers from the sima-neat/apps support library (Apache-2.0) ------------
add_library(fire_rescue_support_runtime STATIC
  "${SUPPORT_ROOT}/support/runtime/asset_utils.cpp"
  "${SUPPORT_ROOT}/support/runtime/config_utils.cpp"
  "${SUPPORT_ROOT}/support/runtime/example_utils.cpp"
)
target_include_directories(fire_rescue_support_runtime PUBLIC "${SUPPORT_ROOT}")
target_link_libraries(fire_rescue_support_runtime
  PUBLIC ${NEAT_TARGET} PkgConfig::OPENCV nlohmann_json::nlohmann_json)

# --- Application ------------------------------------------------------------------------------
add_library(fire_rescue_lib STATIC "${CMAKE_CURRENT_LIST_DIR}/utils/tracker.cpp")
target_include_directories(fire_rescue_lib PUBLIC "${CMAKE_CURRENT_LIST_DIR}")
target_link_libraries(fire_rescue_lib PUBLIC fire_rescue_support_runtime)

add_executable(yolo26-fire-rescue "${CMAKE_CURRENT_LIST_DIR}/main.cpp")
target_link_libraries(yolo26-fire-rescue PRIVATE fire_rescue_lib)
# Default --config, relative to the directory the binary is started from (the repository root).
target_compile_definitions(yolo26-fire-rescue PRIVATE FIRE_RESCUE_DEFAULT_CONFIG="configs/config.yaml")

# --- Unit test (no model, device or network) --------------------------------------------------
if (BUILD_TESTING)
  add_library(fire_rescue_support_testing STATIC
    "${SUPPORT_ROOT}/support/testing/test_checks.cpp"
    "${SUPPORT_ROOT}/support/testing/test_process.cpp"
  )
  target_include_directories(fire_rescue_support_testing PUBLIC "${SUPPORT_ROOT}")
  target_link_libraries(fire_rescue_support_testing PUBLIC PkgConfig::OPENCV)

  add_executable(yolo26-fire-rescue_unit_test "${REPO_ROOT}/tests/cpp/test_unit.cpp")
  target_link_libraries(yolo26-fire-rescue_unit_test PRIVATE fire_rescue_lib fire_rescue_support_testing)

  add_test(NAME yolo26-fire-rescue.unit
           COMMAND yolo26-fire-rescue_unit_test $<TARGET_FILE:yolo26-fire-rescue>)
  set_tests_properties(yolo26-fire-rescue.unit PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "unit"
    WORKING_DIRECTORY "${REPO_ROOT}"
    ENVIRONMENT "SIMANEAT_APPS_TEST_OUTPUT_DIR=${CMAKE_BINARY_DIR}/test-output")
endif()
