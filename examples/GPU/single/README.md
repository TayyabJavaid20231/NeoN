# Single-GPU heat diffusion and conductivity fitting

The [diffusion case](../../test_diffusion.md) solves
`-∇·(k∇T) = Q` on a unit square with `Q = 20`, left-wall temperature 1,
and zero temperature at the other three walls. The fit uses a 32 × 32 mesh.

The shared solver uses NeoN's `GPUExecutor` for assembly and Ginkgo CUDA CG
for the linear solves. It accepts both passive scalars and NeoN dual scalars.
For dual inputs, NeoN uses scalar CG for the primal and tangent equations and
checks the residual of each equation. Each process selects CUDA device 0 in
its visible device list. The fitting driver evaluates the objective and
writes its results on the host.

| Executable | Work and output |
| --- | --- |
| `forwardSim` | Runs the passive solve at `k = 5` and writes `results/reference.csv` and `results/case.txt`. |
| `dualSim` | Reads those files and fits `k` from 1.244741 using the dual sensitivities and Gauss–Newton updates in `log(k)`. It uses passive solves for line-search trials and writes `results/history.csv`, `results/fit.csv`, and `results/summary.csv`. |
| `benchmark` | Times one passive solve and one seeded dual solve at `k = 5` on a 128 × 128 mesh. It prints a CSV header and one data row. It needs no reference files and performs zero fitting iterations. |

The benchmark starts each pass with a fresh mesh and solver. The wall-clock
times include assembly, CG, residual checks, and copying the solution to the
host. They exclude CUDA runtime startup and mesh and solver construction.

## Build

From `examples/GPU/single`, build against the installed CUDA-enabled NeoN.

```bash
bash build.sh
```

The script uses `build_tmp/install` and activates `gpp_gpu` from the default
Miniforge installation when needed. The installed Kokkos supplies the
`sm_86` target for the RTX 3060. Set `NEON_INSTALL_DIR` to select another NeoN
installation or `HEAT_BUILD_DIR` to change the example's build directory.
Arguments to `build.sh` are forwarded to CMake's configure step.

## Run on Slurm

Submit from `examples/GPU/single`. The default job runs `forwardSim`,
`dualSim`, and `benchmark` in order on one GPU. Pass an executable name to
run just that program.

```bash
sbatch run.sh
sbatch run.sh benchmark
```

`dualSim` needs the reference files from a completed `forwardSim` run in
the same `results/` directory. If you built with `HEAT_BUILD_DIR`, set it
when submitting, too. On a partition with mixed GPU models, use Slurm's
`--gpus` option with the cluster's RTX 3060 type to select that model.
