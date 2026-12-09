# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: Unlicense

add_executable(AD_Heat_Diffusion_Implicit EXCLUDE_FROM_ALL AD_2D_Diffusion/AD_Heat_Diffusion_Implicit.cpp)
target_link_libraries(AD_Heat_Diffusion_Implicit PRIVATE NeoN::NeoN NeoN_warnings NeoN_options)
