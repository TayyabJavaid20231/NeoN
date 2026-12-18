# OpenMP heat diffusion and conductivity fitting

See [Dual_Application_Level](Dual_Application_Level/README.md) to choose the
derivative width when compiling an OpenMP application.

This example follows the [steady diffusion notebook](../python/AD_2D_Steady_Diffusion.ipynb).
It solves \(-\nabla\cdot(k\nabla T)=Q\) on a \(32\times32\) unit-square mesh.
The left side is held at \(T=1\) and the other three sides at \(T=0\).
The default heat source is \(Q=20\).

- `forwardSim.cpp` runs a passive solve at the known conductivity \(k=5\).
  It writes `results/reference.csv` and the mesh and boundary settings in
  `results/case.txt`. Edit this file to change the physical problem.
- `dualSim.cpp` loads those observations, seeds `NeoN::ad::Scalar(k, 0)`, and
  fits \(k\) using half the mean squared temperature error. It updates \(\log k\)
  with Armijo backtracking and uses passive solves for trial steps. Edit this
  file to change the initial guess, fitting controls, or cooldowns.
- `solver.cpp` assembles the same implicit finite-volume equation for either
  value type and calls NeoN's solver overload. The dual overload solves the
  primal and tangent equations with scalar Ginkgo CG. The original equation
  residual is checked for the primal and every derivative slot.

Both programs set their thread counts in `main()` and default to four threads.
Kokkos OpenMP runs NeoN's assembly and tangent RHS kernels. The programs check
the actual Ginkgo OpenMP team size before solving.

## Build and run

From this directory, using the existing checkout's dependency sources under
`NeoN/build/_deps` and its cached CPM script, run the following.

```bash
bash build.sh
./build/neon/bin/forwardSim && ./build/neon/bin/dualSim
```

The build uses CMake, Ninja, and an OpenMP-capable C++ compiler. It builds Kokkos,
Ginkgo, and NeoN under this example's `build/` directory. Its generated NeoN source
root skips unrelated AD example registrations that currently reference missing
sources in the checkout. The default build uses two compiler jobs. The two
executables run as single processes with OpenMP and need no MPI launcher.

`dualSim` waits two seconds before starting its OpenMP work and 250 ms between
fitting iterations. It writes `results/history.csv` for the loss and derivatives,
`results/fit.csv` for the final temperature and cell sensitivities, and
`results/summary.csv` for the fitted conductivity and convergence status.

## Benchmark passive and active passes

Run the following from this directory. The plotter requires Python and
Matplotlib.

```bash
bash build.sh
bash benchmark.sh
python3 plotBenchmark.py
```

The sweep starts a fresh process for each of 1, 2, 4, and 8 OpenMP threads. Each
process runs the same heat problem at \(k=5\) on a \(128\times128\) mesh. It does
one passive pass and one dual pass seeded in the conductivity direction. The
dual pass computes sensitivities without fitting \(k\) or reading a reference
field. It uses the derivative capacity configured in NeoN's build.

The timer measures each `solver.solve()` call, including assembly, Ginkgo CG,
and the residual check. Runtime startup, mesh construction, and the two-second
cooldowns between passes and processes are outside the timed sections. Each
pass gets a fresh mesh and solver so neither reuses the other's geometry cache.
The sweep defaults to `OMP_PROC_BIND=spread` and `OMP_PLACES=cores`. It prints
the timings and saves `results/benchmark.csv`. The plot is saved to
`results/benchmark.png`.
