# Forward-mode AD examples

## Standalone Thomas solve

Builds with a plain host compiler; no Kokkos, CMake or MPI required.

```
g++ -std=c++20 -Ishim -I../../../include forwardSensitivity.cpp -o forwardSensitivity
./forwardSensitivity
```

Exit status is 0 if every AD gradient matches its central-difference reference.

`shim/Kokkos_Core.hpp` is a minimal stand-in used only by the command above, so
that the AD primitives can be verified without a full NeoN build. A normal NeoN
build resolves `<Kokkos_Core.hpp>` to the real header.

## Thomas, Gauss-Green Laplacian, and finite differences

`forwardSensitivity_withGGL.cpp` solves the same 64-cell diffusion problem as
`forwardSensitivity.cpp`, with design variables `nu`, `sourceStrength`, and
`inletValue`. It compares cell solutions and derivatives, the volume-averaged
solution (J1), and the outlet flux (J2).

Build and run from the **NeoN repository root**:

```sh
cmake -S . -B build -DNeoN_WITH_GINKGO=ON -DNeoN_AD_N_DERIVATIVES=3
cmake --build build --target forwardSensitivity_withGGL -j 4
./build/bin/forwardSensitivity_withGGL
```

This example links the real NeoN, Kokkos, and Ginkgo libraries. The derivative
capacity must be at least three; a larger capacity also works. The executable
uses `SerialExecutor` and is excluded from the default build.

The comparison table reports Thomas AD, GGL AD, central FD of the Thomas solve,
and central FD of the GGL solve. Each FD reference independently perturbs a
design variable and solves the corresponding scalar problem again.

The GGL route assembles the scalar implicit `Gauss linear uncorrected`
Laplacian and solves it with Ginkgo CG. Sensitivities use the implicit function
theorem: the explicit dual Laplacian evaluates parameter derivatives at fixed
cell values, including active diffusivity and prescribed boundary values. Each
derivative direction then needs a scalar tangent solve with the same matrix;
the source derivative enters its right-hand side. This exercises the explicit
AD kernel without requiring implicit dual matrix assembly or differentiation
through Ginkgo iterations.

The program checks the true residual after each linear solve and compares both
functionals and every cell's value and sensitivities. Exit status is zero only
when all comparisons pass. Exceptions and failed comparisons return nonzero.


## 2D implicit heat-conductivity inversion

`AD_2D_Diffusion/AD_Heat_Diffusion_Implicit.cpp` creates a passive reference solution on a
32-by-32 unit square, then estimates one uniform conductivity using active
primitives and NeoN's implicit dual solver. The nondimensional problem is
`-div(k grad(T)) = 20`, with temperature 1 on the left and 0 on the other sides.
The known source is essential: without it, constant conductivity cannot be
identified from these steady Dirichlet temperature data.

The reference conductivity is 2. A reproducible random initial guess in
[0.5, 4] uses seed 42. Gradient descent updates `theta = log(k)` to preserve
positive conductivity, with a bounded Armijo line search. The objective is
`sum((T - T_reference)^2) / (2 * number_of_cells)`. Optimization stops when the
loss is at most the configured tolerance (normally 1e-10), or after 100 updates.
Every primal and tangent solve is checked using the true algebraic residual.
The initial loss gradient is checked against central differences and the
independent identity `dT/dtheta = -(T - T_harmonic)`, where `T_harmonic` is a
passive solve with the same boundary temperatures and zero source.

Build and run from the NeoN root:

```sh
cmake -S . -B build -DNeoN_WITH_GINKGO=ON -DNeoN_AD_N_DERIVATIVES=3
cmake --build build --target AD_Heat_Diffusion_Implicit -j 4
./build/bin/AD_Heat_Diffusion_Implicit
```

Alternatively, build and run from the `AD_2D_Diffusion` folder:

```sh
cmake -S ../../../.. -B ../../../../build -DNeoN_WITH_GINKGO=ON -DNeoN_AD_N_DERIVATIVES=3
cmake --build ../../../../build --target AD_Heat_Diffusion_Implicit -j 4
../../../../build/bin/AD_Heat_Diffusion_Implicit
```

Each run deletes and recreates the output directory, including any previous
animation files inside it. Omitting the argument uses `results` in the current
working directory. Current/ancestor directories and symlink outputs are rejected. The example
uses the serial executor and requires at least one configured derivative slot.
No Enzyme installation is required.

Outputs are ordinary CSV files:

- `parameters.csv`: mesh, reference/initial conductivity, boundary/source values,
  random seed, and optimization limits.
- `reference.csv`: cell indices, coordinates, reference and harmonic temperatures.
- `gradient_check.csv`: initial AD, finite-difference, and analytic checks.
- `history.csv`: conductivity, loss, both loss gradients, and previous learning
  rate for each active iterate.
- `active_0000.csv`, `active_0001.csv`, ...: every active iterate, including the
  initial and final fields, with temperature errors and `dT/dk`, `dT/dlog(k)`.
- `summary.csv`: convergence flag, number of updates, final conductivity and loss.

An active iterate is a fully solved steady problem at one candidate conductivity;
CG iterations and rejected passive line-search trials are not output frames.
The process returns 0 on convergence, 2 on the optimization iteration limit, and
1 on failed verification, solver, input, or output operations.

### Animate the 2D heat results

From `AD_2D_Diffusion`, run:

```sh
python3 animate_heat_diffusion.py
```

This reads the script's `results/` directory and writes
`results/heat_diffusion.gif`. The left panel shows the fixed passive reference;
the right panel evolves through every saved optimization iterate and displays
its iteration number, conductivity, and loss. Both panels use one fixed
color scale for the entire animation. Frames show optimization progress, not
physical time. Rendering is headless and works on a cluster without a display.

Dependencies are NumPy, Matplotlib, and Pillow:

```sh
python3 -m pip install numpy matplotlib pillow
```

Examples with another results directory, slower playback, or MP4 output:

```sh
python3 animate_heat_diffusion.py /path/to/results --fps 1
python3 animate_heat_diffusion.py --output results/heat_diffusion.mp4
```

MP4 output additionally requires `ffmpeg` on `PATH`; GIF output does not.
