# SPDX-License-Identifier: Unlicense

cmake_minimum_required(VERSION 3.22)
project(NeoNMultiGpuHeatDiffusion LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
find_package(NeoN CONFIG REQUIRED)
get_target_property(neon_definitions NeoN::NeoN_public_api INTERFACE_COMPILE_DEFINITIONS)
if(NOT Kokkos_ENABLE_CUDA OR NOT NeoN_WITH_GINKGO OR NOT GINKGO_BUILD_CUDA OR
   NOT GINKGO_BUILD_MPI OR NOT "NF_WITH_MPI_SUPPORT=1" IN_LIST neon_definitions)
  message(FATAL_ERROR "This example requires NeoN and Ginkgo with CUDA and MPI support.")
endif()

add_library(multiGpuHeatSolver STATIC solver.cpp)
target_link_libraries(multiGpuHeatSolver PUBLIC NeoN::NeoN)
target_compile_features(multiGpuHeatSolver PUBLIC cxx_std_20)

foreach(driver IN ITEMS forwardSim dualSim benchmark)
  add_executable(${driver} ${driver}.cpp)
  target_link_libraries(${driver} PRIVATE multiGpuHeatSolver)
endforeach()
