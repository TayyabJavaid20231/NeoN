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
install=${NEON_INSTALL_DIR:-"$neon/build_gpu_mpi/install"}
build=${HEAT_BUILD_DIR:-"$example/build"}

packages="$install/lib64/cmake"
if [[ ! -f $packages/NeoN/NeoNConfig.cmake ]]; then
    packages="$install/lib/cmake"
fi
if [[ ! -f $packages/NeoN/NeoNConfig.cmake || ! -f $packages/Ginkgo/GinkgoConfig.cmake ]]; then
    printf 'Could not find the NeoN and Ginkgo CMake packages under %s. Set NEON_INSTALL_DIR to the install prefix.\n' \
        "$install" >&2
    exit 1
fi

cmake -S "$example" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_PREFIX_PATH=$install;$CONDA_PREFIX" \
    "-DNeoN_DIR=$packages/NeoN" \
    "-DGinkgo_DIR=$packages/Ginkgo" \
    "$@"
cmake --build "$build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}" \
    --target forwardSim dualSim benchmark
