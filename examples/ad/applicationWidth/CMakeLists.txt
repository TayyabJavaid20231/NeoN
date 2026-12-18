# SPDX-License-Identifier: Unlicense
# SPDX-FileCopyrightText: 2026 NeoN authors

cmake_minimum_required(VERSION 3.22)
project(NeoNApplicationWidthExample LANGUAGES CXX)

find_package(NeoN CONFIG REQUIRED)
if(NOT NeoN_WITH_GINKGO)
  message(FATAL_ERROR "The implicit diffusion example requires NeoN with Ginkgo")
endif()

set(AD_WIDTH 1 CACHE STRING "Number of derivative slots for the diffusion application")
add_executable(applicationWidth main.cpp)
neon_enable_ad(applicationWidth ${AD_WIDTH})
target_include_directories(applicationWidth PRIVATE ../../OMP/Dual_Application_Level)

enable_testing()
add_test(NAME applicationWidth COMMAND applicationWidth)
