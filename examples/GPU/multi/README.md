# Multi-GPU heat diffusion and conductivity fitting

Each MPI rank owns a strip of the unit-square mesh and uses one GPU. The
local solver and drivers use NeoN's CUDA executor and Ginkgo's distributed
CUDA solver. Cell coordinates in the output come from the global grid. The
global mesh width must be divisible by the number of ranks.

| Executable | Work and output |
| --- | --- |
| `forwardSim` | Runs the passive solve at `k = 5` on a 32 × 32 mesh and writes `results/reference.csv` and `results/case.txt`. |
| `dualSim` | Fits conductivity against that reference using dual sensitivities and writes `results/history.csv`, `results/fit.csv`, and `results/summary.csv`. |
| `benchmark` | Times one passive solve and one seeded dual solve on a 128 × 128 mesh. It prints `ranks,passive_ms,active_ms` values to the Slurm log. Each time is the maximum across ranks. Both passes use fixed conductivity, with zero fitting iterations. |

## Build

From `examples/GPU/multi`, with the same Open MPI environment used to build
NeoN, run `bash build.sh`. The script uses `build_gpu_mpi/install` and writes
the executables to `build/`. Use `NEON_INSTALL_DIR` to select a different
install prefix or `HEAT_BUILD_DIR` to change the example's build directory.
Set the same `HEAT_BUILD_DIR` when submitting if you changed it.

## Run on Slurm

Submit from `examples/GPU/multi` on the shared filesystem. The default job
requests two nodes in `pc-gpu-3060` with one GPU and one rank on each.
CUDA device 0 is the GPU visible to each rank. MPI exchanges stage through
host buffers, and rank 0 writes the CSV files to the shared `results/` directory.

```bash
sbatch run.sh
sbatch run.sh forwardSim
```

The first command runs `forwardSim` followed by `dualSim`. Pass either
executable name to run it by itself. `dualSim` needs the output from an
earlier `forwardSim`.

The shared `gpu` partition currently limits each job to one node.

## Two-GPU benchmark

From `examples/GPU/multi`, submit with `sbatch benchmark.sh`. The job uses
the two RTX 3060s on `ant10` and `ant11` in `pc-gpu-3060`, with one rank per
GPU. It runs one passive and one active pass on the same 128 × 128 case,
prints the timings in the Slurm log, and saves one row to `results/benchmark.csv`.
