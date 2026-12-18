# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: Unlicense

foreach(example IN ITEMS forwardSensitivity_withGGL forwardSensitivity_withDualGGL
                         forwardSensitivity_Implicit)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${example}.cpp")
    add_executable(${example} EXCLUDE_FROM_ALL "${example}.cpp")
    target_link_libraries(${example} PRIVATE NeoN::NeoN NeoN_warnings NeoN_options)
  endif()
endforeach()

add_executable(AD_Heat_Diffusion_Implicit EXCLUDE_FROM_ALL AD_2D_Diffusion/AD_Heat_Diffusion_Implicit.cpp)
target_link_libraries(AD_Heat_Diffusion_Implicit PRIVATE NeoN::NeoN NeoN_warnings NeoN_options)
