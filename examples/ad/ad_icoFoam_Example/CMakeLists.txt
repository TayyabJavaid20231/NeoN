# SPDX-FileCopyrightText: 2026 NeoN authors
# SPDX-License-Identifier: Unlicense

add_executable(cavityForward EXCLUDE_FROM_ALL forwardSimulation.cpp)
target_link_libraries(cavityForward PRIVATE NeoN::NeoN NeoN_warnings NeoN_options)

add_executable(cavityDual EXCLUDE_FROM_ALL dualSimulation.cpp)
target_link_libraries(cavityDual PRIVATE NeoN::NeoN NeoN_warnings NeoN_options)
