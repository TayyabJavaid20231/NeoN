# MPI heat diffusion and conductivity fitting

The case follows the [OpenMP example](../../OMP/README.md) and solves steady
heat diffusion on a unit square.

$$
-\nabla\cdot(k\nabla T)=Q.
$$

| Setting | Forward and inverse case | Benchmark |
| --- | --- | --- |
| Global mesh | 32 × 32 cells | 128 × 128 cells |
| Heat source \(Q\) | 20 | 20 |
| Fixed temperature at left wall | 1 | 1 |
| Fixed temperature at right, bottom, and top | 0 | 0 |
| Reference or benchmark conductivity | 5 | 5 |
| Initial inverse conductivity | 1.244741 | |
| Threads per rank | 1 | 1 |

Every rank owns an equal-width strip along \(x\). Choose a rank count that
divides the global \(n_x\) evenly. All runs use NeoN's `SerialExecutor` and
Ginkgo CG. One rank uses NeoN's local solver path. With two or more ranks,
the strip interfaces are processor patches and NeoN assembles and solves
the distributed system. Assembly uses `Gauss linear uncorrected` and adds
the cell-integrated source \(QV\) to the RHS. The shared solver checks the
original equations and, for the dual pass, the tangent residuals.

## Build and fit

Run these commands from this example directory. The build needs CMake,
Ninja, an MPI C++ toolchain, and NeoN's dependencies. Kokkos needs Serial
support and Ginkgo needs its Reference executor and MPI enabled. Use the same
MPI implementation for Ginkgo, NeoN, and the launcher.

```bash
bash build.sh
bash run.sh fit 4
```

The build stages NeoN under `build/` and compiles with one job. The staging
step skips the unrelated AD example targets with missing sources in this
checkout. Pass dependency locations such as `-DGinkgo_DIR=/path/to/Ginkgo`
as arguments to `build.sh`. Set `HEAT_BUILD_DIR` for both scripts to use a
different build location.

- `forwardSim.cpp` runs the passive solve at \(k=5\). Rank 0 writes the global
  cell-centred temperatures to `results/reference.csv` in row-major order
  and records the grid, source, and wall temperatures in `results/case.txt`.
- `dualSim.cpp` reads that case and uses `Dual(k, 0)` to compute
  \(\partial T/\partial k\). It minimizes
  \(\frac{1}{2N}\sum_i (T_i-T_{i,\mathrm{ref}})^2\). The loss, gradient, and
  Gauss–Newton curvature are reduced across all ranks. The update is in
  \(\log k\) to keep conductivity positive. Armijo backtracking uses passive
  solves for trial steps. The fit stops when the loss reaches \(10^{-10}\).
- Rank 0 writes `results/history.csv`, `results/fit.csv` (including
  \(\partial T/\partial k\) at every cell), and `results/summary.csv`.

The reference file is independent of the decomposition. For example,
`bash run.sh fit 4 8` creates it on four ranks and fits on eight ranks.
With the default case in double precision, that run recovered
\(k=4.99999998\) in six dual evaluations.
The launcher waits 25 seconds between the executables and the inverse driver
waits 250 ms between fitting iterations. Set `HEAT_COOLDOWN_SECONDS` to
change the inter-launch cooldown.

## Benchmark

```bash
bash run.sh benchmark
```

Leave a 25-second cooldown before starting the sweep after a fit.

`benchmark.cpp` runs one passive solve and one seeded dual solve on the same
global mesh for each of 1, 2, 4, and 8 ranks. The dual solve runs one forward
evaluation, including its tangent solves, with no conductivity fitting.
Each pass starts with its own mesh and solver. The timer starts after an MPI
barrier and covers assembly, solving, and the residual check. Rank 0 records
the slowest rank's elapsed time in milliseconds for each pass. The launcher
saves the four rows in `results/benchmark.csv`.

Run `python3 plotBenchmark.py` with Matplotlib installed to plot the passive
and dual times against the MPI rank count. The plot is saved to
`results/benchmark.png`.

The benchmark waits 5 seconds between the passive and active passes and the
launcher waits 25 seconds between rank counts. The timers exclude the
cooldowns, MPI startup, and mesh construction. The number of tangent solves
per active pass follows NeoN's configured derivative capacity.
