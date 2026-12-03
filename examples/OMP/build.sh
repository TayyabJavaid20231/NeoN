#!/usr/bin/env bash
# SPDX-License-Identifier: Unlicense

set -euo pipefail

example=$(cd -- "$(dirname -- "$0")" && pwd)
neon=$(cd -- "$example/../.." && pwd)
cached="$neon/build/_deps"
build="$example/build"
jobs=${JOBS:-2}

for dependency in kokkos ginkgo fmt; do
    if [[ ! -f "$cached/$dependency-src/CMakeLists.txt" ]]; then
        printf 'Missing cached %s sources in %s. Configure the regular NeoN build first.\n' \
            "$dependency" "$cached" >&2
        exit 1
    fi
done

cmake -S "$cached/ginkgo-src" -B "$build/ginkgo" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release '-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG' \
    -DGINKGO_BUILD_OMP=ON -DGINKGO_BUILD_MPI=OFF \
    -DGINKGO_BUILD_CUDA=OFF -DGINKGO_BUILD_HIP=OFF -DGINKGO_BUILD_SYCL=OFF \
    -DGINKGO_BUILD_TESTS=OFF -DGINKGO_BUILD_EXAMPLES=OFF -DGINKGO_BUILD_BENCHMARKS=OFF \
    -DGINKGO_ENABLE_HALF=OFF -DGINKGO_ENABLE_BFLOAT16=OFF -DGINKGO_BUILD_PAPI_SDE=OFF
cmake --build "$build/ginkgo" --target ginkgo --parallel "$jobs"

cmake -S "$cached/kokkos-src" -B "$build/kokkos" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DKokkos_ENABLE_OPENMP=ON -DKokkos_ENABLE_THREADS=OFF -DKokkos_ENABLE_SERIAL=ON \
    -DKokkos_ENABLE_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$build/deps"
cmake --build "$build/kokkos" --target install --parallel "$jobs"

# Use NeoN's own CMake build with a generated source root. The other AD example
# registrations in this checkout refer to missing sources, so leave them out here.
stage="$build/neon-source"
mkdir -p "$stage" "$build/neon/cmake"
for entry in cmake include src pyproject.toml; do
    ln -sfn "$neon/$entry" "$stage/$entry"
done
sed '/add_subdirectory(examples\/ad\/standalone)/d; /add_subdirectory(examples\/ad\/ad_icoFoam_Example)/d' \
    "$neon/CMakeLists.txt" > "$stage/CMakeLists.txt"
printf '\nadd_subdirectory("%s" omp-example)\n' "$example" >> "$stage/CMakeLists.txt"
cp "$neon/build/cmake/CPM_0.38.7.cmake" "$build/neon/cmake/"

cmake -S "$stage" -B "$build/neon" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release '-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG' \
    -DNeoN_WITH_OMP=ON -DNeoN_WITH_THREADS=OFF -DNeoN_WITH_MPI=OFF \
    -DNeoN_WITH_GINKGO=ON -DNeoN_WITH_UMPIRE=OFF -DNeoN_INSTALL_CMAKE_PACKAGE=OFF \
    -DKokkos_DIR="$build/deps/lib/cmake/Kokkos" -DGinkgo_DIR="$build/ginkgo" \
    -DCPM_fmt_SOURCE="$cached/fmt-src"
cmake --build "$build/neon" --target forwardSim dualSim benchmark --parallel "$jobs"
