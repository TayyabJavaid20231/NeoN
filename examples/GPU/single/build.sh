#!/usr/bin/env bash
# SPDX-License-Identifier: Unlicense

set -eo pipefail

if [[ -z ${CONDA_PREFIX:-} || ${CONDA_DEFAULT_ENV:-} == base ]]; then
    conda_init="$HOME/miniforge3/etc/profile.d/conda.sh"
    if [[ ! -r $conda_init ]]; then
        printf 'Activate the Conda environment with the CUDA toolchain before running this script.\n' >&2
        exit 1
    fi
    source "$conda_init"
    conda activate gpp_gpu
fi

example=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
neon=$(cd -- "$example/../../.." && pwd)
install=${NEON_INSTALL_DIR:-"$neon/build_tmp/install"}
build=${HEAT_BUILD_DIR:-"$example/build"}

if [[ ! -f $install/lib/cmake/NeoN/NeoNConfig.cmake || ! -f $install/lib/cmake/Ginkgo/GinkgoConfig.cmake ]]; then
    printf 'Could not find the NeoN and Ginkgo CMake packages under %s. Set NEON_INSTALL_DIR to the install prefix.\n' "$install" >&2
    exit 1
fi

cmake -S "$example" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_PREFIX_PATH=$install;$CONDA_PREFIX" \
    "-DNeoN_DIR=$install/lib/cmake/NeoN" \
    "-DGinkgo_DIR=$install/lib/cmake/Ginkgo" \
    "$@"
cmake --build "$build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}" \
    --target forwardSim dualSim benchmark
