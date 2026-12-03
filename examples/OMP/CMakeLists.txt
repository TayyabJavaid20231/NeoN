# SPDX-License-Identifier: Unlicense

add_library(ompHeatSolver STATIC solver.cpp)
target_link_libraries(ompHeatSolver PUBLIC NeoN::NeoN)

add_executable(forwardSim forwardSim.cpp)
target_link_libraries(forwardSim PRIVATE ompHeatSolver)

add_executable(dualSim dualSim.cpp)
target_link_libraries(dualSim PRIVATE ompHeatSolver)

add_executable(benchmark benchmark.cpp)
target_link_libraries(benchmark PRIVATE ompHeatSolver)
