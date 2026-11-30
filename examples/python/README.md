# Steady 2D diffusion with native dual AD

Open `AD_2D_Steady_Diffusion.ipynb`. It contains the mathematics, a domain diagram,
separate setup/container/assembly/solve blocks, a passive reference, forward-mode
dual sensitivities, an inverse fit of uniform positive conductivity, and a final
side-by-side animation. The reference remains fixed in every animation frame.
“Inverse” here means parameter fitting with forward-mode dual AD.

Start Jupyter in this folder. The first notebook section gives the full isolated
environment and CMake setup. In particular, build with Ginkgo and Python bindings
enabled, then build the `_neon` target with one job. Use a fresh virtual environment
and Matplotlib >= 3.9 to avoid mixing the system plotting packages with a newer
IPython. NumPy, Matplotlib, Pillow and Jupyter are the runtime Python dependencies.
The notebook also checks the source-tree `../../build/bindings` package location.

The case is `-div(k grad(T)) = 20` on the unit square, with fixed temperature 1 on
the left and 0 on the other three patches. A known nonzero source makes uniform
conductivity identifiable; the source-free Dirichlet problem alone does not.
The 16 x 16 default uses a serial executor, one native thread, and configurable
cooldowns between optimization iterations. The mesh, source and boundaries stay
passive. There is no time integration, database or reverse-mode tape.

The passive and dual calculations use the existing NeoN Laplacian and linear
solver. The dual solve implements `A*T_k = b_k - A_k*T`, including conductivity
derivatives of the Dirichlet RHS. Finite differences and a constant-conductivity
analytic identity independently check those derivatives before fitting starts.
The optimizer uses gradient descent in `log(k)` with backtracking and a bounded
logarithmic step. Stops are reported as loss tolerance or maximum iterations.

Outputs are in `results/steady_diffusion_2d_ad/`:

- `reference.csv`, `history.csv`, `summary.json`, `gradient_check.json`;
- `solutions.npz`, containing every recorded stationary field and its sensitivity;
- `domain.png`, `reference.png`, `optimization_history.png`;
- `inverse_iterations.gif`, also embedded in the executed notebook.

The animation represents optimization iterations, not physical time. Reruns
overwrite these named artifacts without deleting unrelated results. Native
resources are released before the final animation; restart the kernel before
running the entire notebook again after NeoN finalization.

The supporting changes expose 2D mesh creation, fixed-value boundary helpers,
configured `DualScalar`/dual containers, direct Laplacian assembly, native linear
systems and primal/tangent residuals through the existing Python module. They
also update passive DSL function-pointer template arguments to the generalized
C++ signatures. No numerical-core formulas or existing C++ examples are changed.
Only the scalar diffusion path is demonstrated; MPI AD and other active Python
operators are not claimed by this notebook.

Reference: [upstream steady diffusion example](https://github.com/exasim-project/NeoN/blob/develop/examples/python/steady_diffusion.py).
The incremental source patch is `ad-python-steady-diffusion-2026-11-29.patch` in
the workspace root.

## Validation and build state (2026-11-29)

All 15 code cells were executed with native NeoN; the notebook contains the
resulting plots and GIF. The 16 x 16 case recovered `k = 4.99974282297` from
an initial value of `1.24474062822`, for reference `k = 5`, in six active
evaluations. Final loss was `3.65358e-11`, below the `1e-10` tolerance.
The maximum field derivative error against central differences was `9.49e-9`;
against the constant-conductivity identity it was `3.28e-13`.

The new native dual-diffusion checks and targeted existing Python tests passed:
75 tests covering serial/CPU execution, AD arithmetic, the source-free and
source-driven diffusion tangents, existing DSL construction and containers.
The exported archive, notebook format and six-frame GIF were also checked.

Validation used one CPU core, low priority and 4-second work / 20-second cooldown
cycles. Python dependencies were installed into an isolated temporary environment;
the original C++ build's Python-binding flag is restored to OFF after validation,
with the compiled Python extension retained. Follow the notebook's setup commands
to configure future Python rebuilds against your own permanent virtual environment.
The temporary test environment inherited system plotting packages and emitted an
unused Axes3D-projection warning; all 2D figures and animation rendered correctly.
The fresh virtual environment recommended above avoids that mixed-package setup.
