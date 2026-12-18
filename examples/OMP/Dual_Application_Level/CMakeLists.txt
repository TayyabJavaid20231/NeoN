# SPDX-License-Identifier: Unlicense
# SPDX-FileCopyrightText: 2026 NeoN authors

cmake_minimum_required(VERSION 3.22)
project(NeoNOpenMPApplicationWidth LANGUAGES CXX)

find_package(NeoN CONFIG REQUIRED)
if(NOT NeoN_WITH_GINKGO OR NOT GINKGO_BUILD_OMP OR NOT Kokkos_ENABLE_OPENMP)
  message(FATAL_ERROR "This example requires NeoN with OpenMP-enabled Kokkos and Ginkgo")
endif()
find_package(OpenMP REQUIRED COMPONENTS CXX)

set(AD_WIDTH 1 CACHE STRING "Number of derivative slots for the diffusion application")
add_executable(dualApplicationLevel main.cpp)
neon_enable_ad(dualApplicationLevel ${AD_WIDTH})
target_link_libraries(dualApplicationLevel PRIVATE OpenMP::OpenMP_CXX)

enable_testing()
add_test(NAME dualApplicationLevel COMMAND dualApplicationLevel)
set_tests_properties(dualApplicationLevel PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set_property(TEST dualApplicationLevel PROPERTY ENVIRONMENT_MODIFICATION
               "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:Ginkgo::ginkgo>")
endif()
