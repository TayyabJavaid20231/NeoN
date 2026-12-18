#!/usr/bin/env bash
# SPDX-License-Identifier: Unlicense

set -euo pipefail

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# RTX 3060 and RTX A5000 both use sm_86. This setting targets bundled Ginkgo.
# NeoN's Kokkos kernels inherit the target from the installed Kokkos package.
NEON_BUILD_DIR="${NEON_BUILD_DIR:-$source_dir/build_gpu_mpi}" NEON_WITH_MPI=ON \
    bash "$source_dir/build_neon.sh" \
    "-DCMAKE_CUDA_ARCHITECTURES=${CUDAARCHS:-86}" "$@"
