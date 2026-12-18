# SPDX-License-Identifier: Unlicense

cmake_minimum_required(VERSION 3.22)
project(NeoNSingleGpuHeatDiffusion LANGUAGES CXX)

find_package(NeoN CONFIG REQUIRED)
if(NOT Kokkos_ENABLE_CUDA OR NOT NeoN_WITH_GINKGO OR NOT GINKGO_BUILD_CUDA)
  message(FATAL_ERROR "This example requires NeoN with CUDA-enabled Kokkos and Ginkgo.")
endif()

set(CMAKE_CXX_EXTENSIONS OFF)

add_library(singleGpuHeatSolver STATIC solver.cpp)
target_compile_features(singleGpuHeatSolver PUBLIC cxx_std_20)
target_link_libraries(singleGpuHeatSolver PUBLIC NeoN::NeoN)

add_executable(forwardSim forwardSim.cpp)
target_link_libraries(forwardSim PRIVATE singleGpuHeatSolver)

add_executable(dualSim dualSim.cpp)
target_link_libraries(dualSim PRIVATE singleGpuHeatSolver)

add_executable(benchmark benchmark.cpp)
target_link_libraries(benchmark PRIVATE singleGpuHeatSolver)
