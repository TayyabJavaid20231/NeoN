# NeoN build problems and fixes

Run `./build_neon.sh` from the NeoN directory. The script activates `gpp_gpu` when needed, reuses `build_tmp`, and installs into `build_tmp/install`.

| Problem | Fix |
| --- | --- |
| The Ginkgo in `gpp_gpu` reports version `2.0.0`, but its newer API is missing methods this NeoN checkout uses, including `Dense::compute_norm2`. | Build NeoN’s pinned Ginkgo commit `6a3abf8c92` with CUDA enabled. Give its shared libraries NeoN-specific runtime names so the loader selects the bundled build. |
| The pinned Ginkgo hit Thrust and NVCC errors with CUDA 13. NVCC also recorded relative paths that made four CUDA files rebuild on every run. | Apply the [upstream backports](cmake/patches/ginkgo_cuda_13.patch) for Thrust, NVCC, and generated-file dependency paths. |
| The installed Kokkos omitted the flag needed for NeoN’s `std::span` calls in CUDA device code. | Pass `--expt-relaxed-constexpr` on the NVCC path and treat invalid host calls from device code as errors. |
| NVCC rejected extended lambdas inside private solver and source-term methods. | Move the CUDA kernels into helpers outside the classes. |
| The installed CMake package needed a discoverable `fmt` dependency. | Install `fmt` through its own CMake package export. |

Both Ginkgo builds have CUDA enabled. NeoN links the pinned copy under `build_tmp/install/lib` and uses Kokkos from `gpp_gpu`. The build, incremental rerun, and CPU reference smoke test passed. GPU execution remains unverified.
