# Lid-driven cavity, passive or active

`lidDrivenCavity.hpp` provides `cavityExample::simulate<T>()`. It uses NeoN's
finite-volume operators and implicit linear solver without changing core code.
`forwardSimulation.cpp` calls it with passive `NeoN::scalar` values.

From this directory:

```bash
cmake -S ../../.. -B ../../../build -DNeoN_WITH_GINKGO=ON
cmake --build ../../../build --target cavityForward --parallel 1
KOKKOS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../../../build/bin/cavityForward
```

Compile with one job to limit load. The driver pauses for 500 ms every 25 steps;
increase this using `--cooldown-ms 2000` if desired. A small trial is:

```bash
KOKKOS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../../../build/bin/cavityForward --cells 8 --steps 20 --write-every 5
```

The default case is a unit square, initially stationary fluid, a top lid moving
right at speed 1, no-slip walls, kinematic viscosity 0.01 (Re = 100), a 32 x 32
mesh, dt = 0.01, and 1000 physical steps. Pressure is kinematic pressure with
zero normal gradient on walls and a reference in cell 0. The lid starts at t = 0;
its boundary velocity is prescribed even though the initial interior is at rest.

The mesh has exactly one cell through z, of thickness `1/nx` (the x cell width),
so the default mesh is 32 x 32 x 1 with depth 0.03125. The existing generator's
`nz = 1` path creates four x/y wall patches and no z-direction flux faces; this
is a two-dimensional flow with w = 0, without front/back no-slip walls. VTK
output represents the same thin, single-cell layer rather than a unit-depth slab.

The method uses implicit Euler/BDF1, implicit upwind convection and orthogonal
Gauss diffusion, followed by two PISO pressure corrections per step. Pressure
fluxes use the same orthogonal face-normal gradient as the pressure Laplacian.
The reported Courant number uses cell velocities and dx/dy. This is a transient
forward calculation; reaching the requested last step does not assert steady
state or mesh/time-step independence.

Options: `--cells N`, `--steps N`, `--dt DT`, `--nu NU`, `--lid-speed U`,
`--correctors N`, `--write-every N`, `--output PATH`, `--cooldown-ms N`.
Use `--help` for defaults. Output defaults to `./results/forwardSim/` relative
to the run directory.

Set the default write interval near the top of `forwardSimulation.cpp`:

```cpp
constexpr int writeEvery = 100;
```

Recompile after editing that value. Alternatively, override it at runtime with
`--write-every 25`. Zero writes only the final step; negative values are rejected.
The final step is always written, even if it is not a multiple of the interval.
Names contain the physical time-step index, padded to six digits:

- `step_000100.csv`, `step_000200.csv`, ...: cell x/y/z coordinates, velocity,
  pressure, flux divergence and the physical step/time.
- `step_000100.vtk`, `step_000200.vtk`, ...: cell velocity, pressure and flux
  divergence for ParaView. Open these as a file series to view the evolution.
- `summary.csv`: configuration, depth, write interval and final diagnostics.

The default writes steps 100, 200, ..., 1000. No initial-state file is written.
Rerunning overwrites matching snapshot names and the summary; other files,
including snapshots at different step numbers from earlier runs, are retained.
Use a new `--output PATH` for separate runs. Console reporting every 100 steps
is independent of the file write interval.

## Calling the function

Initialize NeoN once before calling; destroy returned vectors before finalizing.
The returned vectors own their data and remain valid after the local mesh is gone.

```cpp
#include "lidDrivenCavity.hpp"
#include "NeoN/core/initialization.hpp"

int main(int argc, char** argv)
{
    NeoN::initialize(argc, argv);
    {
        cavityExample::Config config;
        auto passive = cavityExample::simulate<NeoN::scalar>(config, 0.01, 1.0);

        using D = NeoN::ad::Scalar;
        auto active = cavityExample::simulate<D>(config, D(0.01, 0), D(1));
        // active.velocity.view()[cell][component].value() / .deriv(0)
        // active.pressure.view()[cell].value() / .deriv(0)
    }
    NeoN::finalize();
}
```

The active call seeds viscosity in derivative slot 0. All solution and old-time
values retain their dual components; each implicit solve uses NeoN's existing
primal/tangent solver. The executable also compiles this active interface, but
its normal run executes only the passive simulation and writes passive output.
Both calls use SerialExecutor and one MPI rank. Use the configured `ad::Scalar`
derivative count; arbitrary uninstantiated dual types are not supported here.

An optional fifth argument, `SnapshotCallback<T>`, receives read-only references
to the current typed fields after each completed time step. The driver filters
these callbacks using its write interval. No field copies occur for skipped
steps, and the simulation header contains no file I/O. Callback references are
valid only during that callback; copy any data that must outlive it. The original
four-argument calls, including the optional progress callback, remain supported.

Geometry, time steps and iteration counts stay passive and fixed. Active values
differentiate this discrete forward calculation, including the chosen upwind/
temporal-correction branches. They do not differentiate the stopping time or
establish convergence to a fully coupled steady sensitivity. No nonlinear
limiter, turbulence model, adaptive time step or multi-rank AD is used.

## Dual lid-speed fitting driver (2026-11-28)

`dualSimulation.cpp` builds as `cavityDual` and reuses `simulate<ad::Scalar>()`
from the existing `lidDrivenCavity.hpp` without modifying that solver. It fits
the constant lid speed applied from t = 0, rather than an initial interior
velocity or a time-varying lid history. Each forward evaluation starts from rest.

From this directory, using the completed passive run in `results/forwardSim`:

```bash
cmake -S ../../.. -B ../../../build -DNeoN_WITH_GINKGO=ON
cmake --build ../../../build --target cavityDual --parallel 1
KOKKOS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../../../build/bin/cavityDual
```

Settings are near the top of `dualSimulation.cpp` in `Options`: initial lid speed
0.5, learning rate 1, loss tolerance 1e-8, at most 30 active evaluations, a
2000 ms cooldown before each evaluation, and 500 ms pauses every 25 physical
steps. Use `--help` for runtime overrides, for example:

```bash
KOKKOS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../../../build/bin/cavityDual --initial-lid-speed 0.6 --max-iterations 20 \
  --learning-rate 2 --loss-tolerance 1e-8 --cooldown-ms 5000
```

The reference loader reads cell counts, final step/time, dt, viscosity and PISO
corrector count from `summary.csv`. It selects `step_<final_step>.csv`, rather
than the highest filename that could belong to an older run. Cell indices,
coordinates and snapshot times must match the current solver. Geometry remains
defined in `lidDrivenCavity.hpp`; the CSV coordinates are checked directly, so
stale depth/Re metadata from manually edited forward drivers is not used.
Changing that geometry requires a matching forward reference. Saved reference
files are opened only for reading; the output directory must differ from it.

The dimensionless objective is

```text
L = sum_cells( ||(U - U_ref)/velocityScale||^2
             + pressureWeight*((p - p_ref)/pressureScale)^2 ) / (2*nCells)
```

Both scales and `pressureWeight` default to 1. Pressure uses the solver's existing
cell-0 gauge. `--pressure-weight 0` selects velocity-only fitting. The loss stays
dual while comparing against passive reference fields; `loss.deriv(0)` drives
gradient descent. Bounded Armijo backtracking evaluates passive candidate runs
and reduces the learning rate when necessary. Slot 0 is seeded only for lid
speed; viscosity, geometry, dt and physical iteration counts remain passive.
The optimizer and line-search decisions are outside AD.

Output defaults to `results/dualSim/`:

- `history.csv`: each active evaluation's lid speed, total/velocity/pressure
  losses and dLoss/dLid.
- `iteration_000001.csv`, ...: final physical-step velocity/pressure primals,
  du/dLid, dv/dLid, dw/dLid, dp/dLid, reference values and coordinates.
- `summary.csv`: final evaluated parameter/loss, convergence flag and stop reason.
- `gradient_check.csv`: written when `--check-gradient` compares the first active
  field/loss derivatives with two central finite-difference passive runs.

Run `python3 plot_dual_history.py` to plot total/velocity/pressure losses and
fitted lid speed side by side, saved as `results/dualSim/history.png`.
Use `--reference-speed 1` to add a known target speed, or `--show` to also open
the plot. The title reports the final fitted speed without asserting convergence.
The script requires Matplotlib; an optional positional argument selects another
history CSV and `--output PATH` selects a different image path.

The iteration limit includes the first active evaluation. No unevaluated
parameter update is reported at the limit. Reaching the limit is a normal stop
with `converged=0`; malformed inputs, failed solves or exhausted backtracking
return a nonzero exit code. Matching output names are overwritten on reruns;
other files are retained, and the summary identifies the final evaluated iterate.
Use `--output PATH` to keep distinct fits. This fits the saved finite-time result;
it does not extend a trajectory until steady state or differentiate the outer
optimization's stopping decisions.

Only this driver, its CMake registration and README are added/updated for this
feature. The incremental workspace-root source patch is
`ad-cavity-dual-2026-11-28.patch`; existing core and cavity-solver code is preserved.

Validation on 2026-11-28 used the current CPUExecutor solver, one CPU core and
8-second work / 12-second cooldown cycles for the build and full-size check:

- A 4 x 4, twelve-step case fitted lid speed 1 from 0.5 in eleven active
  evaluations using learning rate 5, reducing loss from 0.01338 to 2.94e-9.
  The largest normalized field derivative error against central differences
  was 5.95e-12.
- On the existing 32 x 32, 1000-step, final-time-1 reference, a limited check
  with two active evaluations reduced loss from 0.0530761 to 0.000164637.
  A rejected rate-5 trial backtracked successfully to rate 2.5. The largest
  normalized field derivative error was 3.43e-9. These check outputs are in
  `results/dualSim`; the check stopped at its two-iteration limit, so it is not
  a completed tolerance-based fit of the full-size case.
- Checks covered loss/gradient reconstruction from saved fields, both stopping
  conditions, finite values, geometry-mismatch rejection and protection against
  using the reference directory as output. Reference input hashes and the
  existing solver/forward source files were unchanged.

## Validation and change record for the original forward example

Validated on 2026-11-27 with the existing double-precision build and three AD
derivative slots. Both template interfaces compiled and linked. Passive runs:

- 4 x 4, three steps, stationary lid: velocity, pressure and divergence stayed zero.
- 8 x 8, twenty steps, moving lid: nonzero recirculating flow and max flux divergence
  approximately 5.2e-14.
- Original unit-depth 32 x 32 run, 1000 steps, final time 10: max flux divergence
  approximately 6.1e-13 and max cell Courant number 0.286.

No active simulation or finite-difference gradient comparison was run in this
validation. Compilation checks the active interface; numerical AD validation of
a complete cavity objective remains a separate check before optimization use.

Changes are limited to this example's header, driver, CMake file and README,
plus one `add_subdirectory` line in NeoN's root CMake file. BDF1 history copying
is local because the core `rotateOldTimes` helper lacks active instantiations.
No core numerical files were changed. The workspace-root
`ad-cavity-example-2026-11-27.patch` contains these source changes only;
generated results are not part of the patch.

The subsequent output/depth update changes only `lidDrivenCavity.hpp`,
`forwardSimulation.cpp` and this README. It adds the optional typed snapshot
callback, a one-cell-width z depth, configurable periodic writes, step-numbered
files and the `results/forwardSim` default. The core PDE operators and solvers
are unchanged. Its incremental workspace-root patch is
`ad-cavity-output-2026-11-27.patch`, to apply after the original example patch.

Validation of the output/depth update: both passive and active interfaces rebuilt
and linked. A 4 x 4 run with interval 2 and five steps wrote exactly steps 2, 4
and 5; interval 0 wrote only the final step. Negative intervals were rejected.
The default one-cell-depth run wrote ten CSV/VTK pairs at steps 100 through
1000 under `results/forwardSim/`, with final max divergence 6.1e-13 and cell
Courant number 0.286. Checks covered snapshot counts, step/time metadata, field
sizes, finite values, z coordinates, zero w velocity and VTK layer dimensions.
Build and default run used one core, low priority and 8-second work / 12-second
cooldown cycles. Active numerical/gradient validation remains separate.
