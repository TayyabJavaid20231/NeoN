# Application-selected derivative width

This standalone application solves steady heat diffusion with zero boundary
temperatures and a uniform heat source. It checks the sensitivity to thermal
conductivity and uses any additional slots for directions in the heat source.
It exercises boundary and Gauss scheme selection, matrix assembly, and the
implicit tangent solve.

The serial driver uses the [shared diffusion implementation](../../OMP/Dual_Application_Level/diffusion.hpp).

## Build NeoN once

Run these commands from the NeoN repository root. Omit the build and install
steps if you already have an installation with `neon_enable_ad`.

```sh
cmake -S . -B build/core -DCMAKE_BUILD_TYPE=Release \
  -DNeoN_WITH_GINKGO=ON -DNeoN_BUILD_DEFAULT_AD=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/ad-install"
cmake --build build/core --parallel
cmake --install build/core
```

## Build and run the application

```sh
cmake -S examples/ad/applicationWidth -B build/diffusion-ad1 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/build/ad-install" -DAD_WIDTH=1
cmake --build build/diffusion-ad1 --parallel
ctest --test-dir build/diffusion-ad1 --output-on-failure
./build/diffusion-ad1/applicationWidth

cmake -S examples/ad/applicationWidth -B build/diffusion-ad4 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/build/ad-install" -DAD_WIDTH=4
cmake --build build/diffusion-ad4 --parallel
ctest --test-dir build/diffusion-ad4 --output-on-failure
./build/diffusion-ad4/applicationWidth
```

In your own CMake project, use `find_package(NeoN CONFIG REQUIRED)`, create
the executable, and call `neon_enable_ad(yourExecutable, 4)`. Use
`NeoN::ad::ScalarFor<NEON_APPLICATION_AD_WIDTH>` as the active value type and
`NeoN::ad::DesignVariables<NeoN::scalar, Active::nDeriv>` to seed it, where
`Active` is your alias for that type. Keep code that constructs or passes
active fields under the same application width. The default `NeoN::ad::Scalar`
alias continues to refer to the optional precompiled width.
