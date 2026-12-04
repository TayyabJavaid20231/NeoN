#!/usr/bin/env bash
# SPDX-License-Identifier: Unlicense

set -euo pipefail

example=$(cd -- "$(dirname -- "$0")" && pwd)
neon=$(cd -- "$example/../../.." && pwd)
build=${HEAT_BUILD_DIR:-"$example/build"}
mkdir -p -- "$build"
build=$(cd -- "$build" && pwd)
stage="$build/source"

# Skip the unrelated AD examples whose sources are absent in this checkout.
mkdir -p -- "$stage" "$build/neon/cmake"
neon_build=$(cd -- "$build/neon" && pwd -P)
for entry in cmake include src pyproject.toml; do
    ln -sfn -- "$neon/$entry" "$stage/$entry"
done
sed '/add_subdirectory(examples\/ad\/standalone)/d; /add_subdirectory(examples\/ad\/ad_icoFoam_Example)/d' \
    "$neon/CMakeLists.txt" > "$stage/CMakeLists.txt"
printf '\nadd_subdirectory("%s" mpi-heat-example)\n' "$example" >> "$stage/CMakeLists.txt"

cpm="$neon/build/cmake/CPM_0.38.7.cmake"
if [[ -f "$cpm" && ! -f "$neon_build/cmake/${cpm##*/}" ]]; then
    cp -- "$cpm" "$neon_build/cmake/"
fi
args=()
if [[ -f "$neon/build/_deps/fmt-src/CMakeLists.txt" ]]; then
    args+=("-DCPM_fmt_SOURCE=$neon/build/_deps/fmt-src")
fi

cmake -S "$stage" -B "$neon_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DNeoN_WITH_MPI=ON -DNeoN_WITH_GINKGO=ON \
    -DNeoN_WITH_UMPIRE=OFF -DNeoN_BUILD_TESTS=OFF -DNeoN_INSTALL_CMAKE_PACKAGE=OFF \
    "${args[@]}" "$@"
cmake --build "$neon_build" --parallel 4 --target forwardSim dualSim benchmark
