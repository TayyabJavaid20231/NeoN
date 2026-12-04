# Policy for distributed forward-mode dual solves

## Scope

Extend `NeoN::la::Solver::solve()` so an assembled distributed `LinearSystem`
with dual coefficients and fields can use the existing passive MPI solver.
Keep the derivative equations in NeoN and use Ginkgo for scalar distributed
matrix-vector products and linear solves. Apply the design to the existing
scalar and vector dual overloads, independent of how an application assembles
its equations. [Solve overloads](../../include/NeoN/linearAlgebra/solver.hpp#L123)

## Solve sequence

Write $A_0$, $b_0$, and $x_0$ for the primal matrix, RHS, and solution.
For derivative slot $k$, write $A_k=\partial A/\partial p_k$,
$b_k=\partial b/\partial p_k$, and $x_k=\partial x/\partial p_k$.
Each rank owns the same rows throughout these operations.

In `applyDistributedSlot()`, slot `-1` selects the primal matrix $A_0$.
Slot `k` selects the derivative matrix $A_k=\partial A/\partial p_k$,
with slot `0` selecting the first derivative.
[Slot extraction](../../include/NeoN/linearAlgebra/distributedMatrixApply.hpp#L49)

1. **Extract a distributed passive system.** Extract the primal values of the
   local CSR block, the off-rank COO block, the assembled RHS, and the initial
   guess. Retain the input sparsity, row ordering, face-to-matrix addressing,
   and boundary data used by the passive backend. Copy the input system's
   rank-local `commPattern()` to the extracted passive system once. Systems
   created through `createEmptyLinearSystem<Dual>(mesh)` already have this
   pattern. The extracted system uses the same communicator, local row indices,
   and remote global column indices. [System construction](../../include/NeoN/linearAlgebra/linearSystem.hpp#L373)
   · [Pattern assignment](../../include/NeoN/linearAlgebra/linearSystem.hpp#L429)
2. **Solve the primal equation.** Call the existing passive `solve()` overload
   for $A_0x_0=b_0$. The copied pattern selects its MPI path. Keep the
   converged $x_0$ available for every derivative slot. Store the owned values
   in the primal component of the dual output. [Passive dispatch](../../include/NeoN/linearAlgebra/solver.hpp#L123)
3. **Form one tangent RHS per derivative slot.** Extract $A_k$ from the
   derivatives of both matrix blocks. Use Ginkgo's distributed `apply()` to
   compute $A_kx_0$, using the original distribution. Ginkgo exchanges the
   remote entries of $x_0$ needed by the COO block. Form the local tangent
   RHS $b_k-A_kx_0$ using the derivative of the assembled RHS, including its
   boundary terms. [Distributed tangent RHS](../../include/NeoN/linearAlgebra/solver.hpp#L448)
   · [Ginkgo matrix adapter](../../src/linearAlgebra/ginkgo/ginkgoDistributed.cpp#L105)
4. **Solve the tangent equation with the same $A_0$.** Use the new RHS with
   the extracted passive system and call the existing passive `solve()` for
   $A_0x_k=b_k-A_kx_0$. Use the matching input derivative slot as an initial
   guess and write the owned solution entries back into that slot. Preserve the
   `SolverStats` order of primal first, followed by tangents in slot order.
   Reuse here means retaining the same $A_0$ values, sparsity, and communication
   pattern. The passive backend owns solver and preconditioner construction.
   [Scalar dual solve](../../include/NeoN/linearAlgebra/solver.hpp#L137)

## Distributed matrix apply and MPI invariants

- Put Ginkgo-specific construction in the Ginkgo adapter. Expose a distributed
  matrix-vector apply that the tangent RHS builder and residual checker can
  both use. Reuse the adapter's distributed matrix and vector views so the
  selected executor and MPI buffer handling follow the passive path. Surface
  unsupported backend or matrix combinations before starting the solve.
  [Ginkgo distributed vectors](../../src/linearAlgebra/ginkgo/ginkgoDistributed.cpp#L22)
  · [Ginkgo distributed apply](../../src/linearAlgebra/ginkgo/ginkgoDistributed.cpp#L701)
- Give $A_0$ stable coefficient storage and use separate work storage for
  $A_k$. The current adapter views local CSR values and updates cached
  off-rank COO values in place. Give the tangent product its own mutable cache.
  Reuse index maps only while the communicator, row ownership, and remote
  column layout match. Retain the underlying arrays for the lifetime of every
  Ginkgo view. [Matrix views and cache](../../src/linearAlgebra/ginkgo/ginkgoDistributed.cpp#L119)
- Preserve the vector overloads' two matrix formats. For a shared coefficient
  matrix, apply the scalar operator to all three vector columns. For
  componentwise coefficients, use the matching coefficient and vector component
  for each product. For transform boundaries, use each component's effective
  operator $A-\operatorname{diag}(D_c)$ and include the derivative of the
  diagonal correction in the tangent RHS and residual. Use a consistent
  component solve path across ranks, with zero corrections on ranks where
  appropriate. Transform-boundary vector solves require at least one owned
  row per rank. [Vector dual solve](../../include/NeoN/linearAlgebra/solver.hpp#L244)
  · [Distributed vector backend](../../src/linearAlgebra/ginkgo/ginkgoDistributed.cpp#L552)
- Use one collective schedule across the solve communicator. Every participant
  must agree on distributed dispatch, the derivative slot order, and any
  convergence or failure decision that changes control flow. A rank with a
  zero local derivative contribution still participates in that slot. For
  partitions with a rank that owns cells and has no processor faces, pass
  `true` for the final `distributed` argument of `BoundaryMesh` when building
  the partition. This includes that rank in global row numbering and MPI
  addressing with zero interface counts. Mesh setup uses `MPI_COMM_WORLD`.
  [Boundary mesh constructor](../../include/NeoN/mesh/unstructured/boundaryMesh.hpp#L57)
  · [Global row numbering](../../src/mesh/unstructured/unstructuredMesh.cpp#L19)
  · [Communication pattern creation](../../src/mesh/unstructured/distributedUnstructuredMesh.cpp#L471)
- Keep the input dual coefficients and RHS available for residual evaluation.
  Use the existing local dual path for systems with an empty communication
  pattern, including builds compiled with MPI. Supply valid distribution
  metadata for both extracted systems and the tangent product.

## Residual and application requirements

Extend `dsl::residualReport()` to check the original assembled equations using
the same distributed products. Compute the local rows of

$$
r_0=A_0x_0-b_0,\qquad r_k=A_0x_k+A_kx_0-b_k.
$$

Include off-rank terms and any component diagonal corrections in both residuals.
Preserve the current per-slot normalization
$\lVert r_k\rVert_\infty/(1+\lVert b_k\rVert_\infty)$ by reducing the residual
and RHS maxima across the solve communicator before dividing. Propagate
nonfinite-value checks across ranks so every participant can use the same
report. Ginkgo's solve statistics describe the systems passed to it. The
original-system residual checks the assembled primal and tangent equations.
[Residual report](../../include/NeoN/dsl/convergence.hpp#L115)

Applications supply derivatives of the assembled matrix and RHS, including
processor-face coefficients and physical boundary contributions. The existing
processor volume boundary exchanges active scalar, vector, and tensor
values. Active scalar and vector surface fields use the existing surface
processor boundary behavior. Verify active interface handling for each new
application operator that uses neighbor values.
[Volume registrations](../../src/finiteVolume/cellCentred/boundary/volume/processor.cpp#L93)
· [Surface registrations](../../src/finiteVolume/cellCentred/boundary/surface/processor.cpp#L74)

## Build and runtime requirements

- Build NeoN with `NeoN_WITH_MPI=ON` and `NeoN_WITH_GINKGO=ON`. A separately
  installed Ginkgo must have `GINKGO_BUILD_MPI=ON` and use the same MPI
  implementation as NeoN. Use `Ginkgo` in the solver settings to select the
  existing passive distributed solver.
- All participants must use compatible builds, with the same scalar precision,
  `NeoN_AD_N_DERIVATIVES`, and solver settings. Active volume halo exchange
  transfers the whole dual value, so the communicated type and its layout must
  match on both ranks.
- Reconstruct the assembled system and its solver when the mesh partition,
  communicator, or sparsity changes because the passive backend caches MPI
  addressing. Coefficient updates on the same layout can reuse the solver.

## Implementation and verification order

1. Enable the scalar path first. Use a manufactured distributed system with
   $A_k=0$ and a nonzero $b_k$ to verify metadata propagation and reuse of the
   passive solves.
2. Exercise the distributed product with a manufactured system that places a
   nonzero derivative coefficient in an off-rank column and uses a nonzero
   remote primal value. Choose known $x_0$ and $x_k$, assemble
   $b_0=A_0x_0$ and $b_k=A_0x_k+A_kx_0$, and compare the recovered solutions
   and global residuals to those values. Use an uneven partition and multiple
   slots, including one with no local derivative contribution on a rank.
3. Verify equivalent serial and MPI results within solver tolerances. Include a
   distributed central finite-difference comparison using the existing passive
   solver and a repeated solve with new coefficients on the same topology to
   exercise cache reuse.
4. Cover shared and componentwise vector matrices and the transform-boundary
   correction. For each enabled finite-volume application path, verify an active
   interface case end to end. Register the MPI cases with NeoN's existing
   `MPI_SIZE` test harness. [MPI tests](../../test/distributed/CMakeLists.txt)

The `dualSolve` test runs on three CPU ranks. On a heat-sensitive machine,
build with one compiler job and leave a cooldown between test launches. Run
these commands from the NeoN source directory after configuring `build`.

```bash
cmake --build build --parallel 1 --target neon_test_dualSolve
sleep 25
KOKKOS_NUM_THREADS=1 OMP_NUM_THREADS=1 ctest --test-dir build -R '^dualSolve$' --output-on-failure
```

In this checkout, three standalone AD targets reference absent sources
(`forwardSensitivity_withGGL.cpp`, `forwardSensitivity_withDualGGL.cpp`, and
`forwardSensitivity_Implicit.cpp`). Restore those sources for a normal fresh
configuration, or omit the standalone AD examples in an isolated test build.
[Standalone AD targets](../ad/standalone/CMakeLists.txt)
