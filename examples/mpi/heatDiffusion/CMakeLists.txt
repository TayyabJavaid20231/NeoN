# SPDX-License-Identifier: Unlicense

if(NOT NeoN_WITH_MPI OR NOT NeoN_WITH_GINKGO)
  message(FATAL_ERROR "The MPI heat example requires MPI-enabled NeoN and Ginkgo")
endif()

add_library(mpiHeatSolver STATIC solver.cpp)
target_link_libraries(mpiHeatSolver PUBLIC NeoN::NeoN)
target_compile_features(mpiHeatSolver PUBLIC cxx_std_20)

foreach(driver IN ITEMS forwardSim dualSim benchmark)
  add_executable(${driver} ${driver}.cpp)
  target_link_libraries(${driver} PRIVATE mpiHeatSolver)
endforeach()
