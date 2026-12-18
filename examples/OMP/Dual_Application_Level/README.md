# OpenMP with application-selected AD width

This example assembles and solves steady heat diffusion through NeoN's
`CPUExecutor` with Kokkos OpenMP and Ginkgo OpenMP. It checks both thread counts
and verifies the temperature derivatives analytically. The first derivative
slot is for thermal conductivity. Additional slots differentiate the heat
source. The [diffusion implementation](diffusion.hpp) lives in this directory
and is also used by the serial example.

## Set up the paths

Run all commands below from `examples/OMP/Dual_Application_Level` in the same
shell.

```bash
neon_root="$(cd ../../.. && pwd)"
omp_deps="$neon_root/examples/OMP/build"
neon_build="$neon_root/build/omp-ad-core"
neon_install="$neon_root/build/omp-ad-install"
```

The commands use the OpenMP Kokkos and Ginkgo builds already under
`examples/OMP/build`. If you use other builds of
these dependencies, point `Kokkos_DIR` and `Ginkgo_DIR` at their CMake package
directories. Both dependencies must have been built with OpenMP enabled
(`Kokkos_ENABLE_OPENMP=ON` and `GINKGO_BUILD_OMP=ON`). Use a Kokkos build
with OpenMP as the default host execution space, as in the repository's OMP
build with `Kokkos_ENABLE_THREADS=OFF`.

## Build and install NeoN once

Skip this step if NeoN is already installed at `$neon_install` with these
OpenMP dependencies and application-selected AD support.

The commands also reuse the cached CPM script and fmt sources under the root
`build/` directory, as the existing OpenMP build does.

```bash
mkdir -p "$neon_build/cmake"
cp "$neon_root/build/cmake/CPM_0.38.7.cmake" "$neon_build/cmake/"

cmake -S "$neon_root" -B "$neon_build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DNeoN_BUILD_DEFAULT_AD=OFF \
  -DNeoN_WITH_OMP=ON -DNeoN_WITH_THREADS=OFF -DNeoN_WITH_MPI=OFF \
  -DNeoN_WITH_GINKGO=ON -DNeoN_WITH_UMPIRE=OFF \
  -DKokkos_DIR="$omp_deps/deps/lib/cmake/Kokkos" \
  -DGinkgo_DIR="$omp_deps/ginkgo" \
  -DCPM_fmt_SOURCE="$neon_root/build/_deps/fmt-src" \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
  -DCMAKE_INSTALL_PREFIX="$neon_install"
cmake --build "$neon_build" --parallel 2
cmake --install "$neon_build"
```

## Build and run the application

`AD_WIDTH` selects the number of derivative slots at application build time.
`OMP_NUM_THREADS` selects the number of OpenMP threads at runtime.

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release -DAD_WIDTH=4 \
  -DCMAKE_PREFIX_PATH="$neon_install" \
  -DKokkos_DIR="$omp_deps/deps/lib/cmake/Kokkos" \
  -DGinkgo_DIR="$omp_deps/ginkgo"
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
LD_LIBRARY_PATH="$omp_deps/ginkgo/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  OMP_NUM_THREADS=4 ./build/dualApplicationLevel
```

To switch to one slot, reconfigure and rebuild just the application.

```bash
cmake -S . -B build -DAD_WIDTH=1
cmake --build build --parallel 2
LD_LIBRARY_PATH="$omp_deps/ginkgo/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  OMP_NUM_THREADS=4 ./build/dualApplicationLevel
```
