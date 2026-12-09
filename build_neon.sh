#!/usr/bin/env bash
set -eo pipefail

if [[ -z ${CONDA_PREFIX:-} || ${CONDA_DEFAULT_ENV:-} == base ]]; then
    conda_init="$HOME/miniforge3/etc/profile.d/conda.sh"
    if [[ ! -r $conda_init ]]; then
        echo "Error: Activate the Conda environment containing Kokkos and the build tools before running this script." >&2
        exit 1
    fi
    source "$conda_init"
    conda activate gpp_gpu
fi

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build_dir=${NEON_BUILD_DIR:-"$source_dir/build_tmp"}
# Install NeoN and its pinned Ginkgo together, alongside the Conda environment.
install_dir="$build_dir/install"
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-${SLURM_CPUS_PER_TASK:-4}}

# Use Conda's zstd so cpptrace cannot overwrite it with its bundled copy on install.
cmake_options=()
if [[ -f $CONDA_PREFIX/lib/cmake/zstd/zstdConfig.cmake ]]; then
    cmake_options+=(-DCPPTRACE_USE_EXTERNAL_ZSTD=ON)
fi

# CMake caches the compiler and dependency paths for the original environment.
if [[ -f $build_dir/CMakeCache.txt ]]; then
    cached_prefix=$(sed -n 's/^CMAKE_PREFIX_PATH:[^=]*=//p' "$build_dir/CMakeCache.txt")
    if [[ -n $cached_prefix && $cached_prefix != "$CONDA_PREFIX" ]]; then
        echo "Error: $build_dir was configured for $cached_prefix. Set NEON_BUILD_DIR to a separate directory for $CONDA_PREFIX." >&2
        exit 1
    fi
fi

echo "Building NeoN in $build_dir using Kokkos from $CONDA_PREFIX and NeoN's pinned Ginkgo"
cmake -S "$source_dir" -B "$build_dir" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=develop \
  -DCMAKE_DISABLE_FIND_PACKAGE_Ginkgo=ON \
  -UCMAKE_REQUIRE_FIND_PACKAGE_Ginkgo \
  -DCMAKE_REQUIRE_FIND_PACKAGE_Kokkos=ON \
  -DCMAKE_INSTALL_PREFIX="$install_dir" \
  -DCMAKE_FIND_NO_INSTALL_PREFIX=ON \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
  -DNeoN_WITH_KOKKOS=ON \
  -DNeoN_WITH_GINKGO=ON \
  -DNeoN_USE_PRIVATE_GINKGO=ON \
  -DNeoN_WITH_UMPIRE=ON \
  "-DNeoN_WITH_MPI=${NEON_WITH_MPI:-OFF}" \
  -DNeoN_BUILD_TESTS=OFF \
  -DNeoN_BUILD_BENCHMARKS=OFF \
  -DNeoN_BUILD_PYTHON_BINDINGS=OFF \
  -DNeoN_INSTALL_CMAKE_PACKAGE=ON \
  "${cmake_options[@]}" "$@"

cmake --build "$build_dir" --parallel "$jobs"
cmake --install "$build_dir"

echo "NeoN installed into ${DESTDIR:-}$install_dir."
