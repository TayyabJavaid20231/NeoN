# Using the primal/tangent convergence helper

Reviewed 2026-11-27. This describes the caller-driven helpers in
`include/NeoN/dsl/convergence.hpp`; it does not change existing SIMPLE/PIMPLE
stopping rules or turn the passive example applications into active solvers.

## What the report measures

For a newly assembled original system, `dsl::residualReport(system, x)` computes

```text
R = A_CSR x - diagCmpt * x - b
```

The component correction is included only when present. Products with vector
unknowns are componentwise where appropriate, matching the effective LA solve.
All arithmetic retains the complete dual, so derivative slot q contains

```text
R'_q = A'_q x + A x'_q - diagCmpt'_q * x - diagCmpt * x'_q - b'_q.
```

The coefficients and RHS must be reassembled from the **updated active state**:
otherwise their derivatives omit current state dependence or use stale values.
The helper cannot infer whether a supplied system is fresh or relaxed.

`relativeNorms[0]` is the primal report. The remaining entries are the derivative
slots. Each entry is the maximum absolute residual over cells and vector
components, divided by `1 +` the corresponding maximum absolute RHS entry.
These are not the backend Krylov residual norms, and tolerances should be chosen
for this normalization and the equation's units/scales.

`converged(primalTolerance, tangentTolerance)` requires the primal entry and
**every** derivative entry to meet their respective tolerances. All entries are
validated even if an earlier entry is unconverged. Nonfinite or negative report
entries throw rather than hiding a later invalid tangent behind an earlier
unconverged primal.

## One nonlinear equation

The intended ordering for one outer iteration is:

1. Save any previous nonlinear iterate as a full-dual deep copy. This is distinct
   from the old physical-time fields.
2. Assemble the equation at the current iterate, apply the configured matrix
   relaxation and its matching RHS correction, then apply the solve's reference
   and cell constraints in their existing order.
3. Call the existing dual `la::Solver::solve`. If field relaxation is configured,
   apply it using the saved full-dual iterate in the same position as the passive
   algorithm.
4. Correct boundary conditions and update all dependent active fields.
5. Reassemble the original **unrelaxed** equation at that updated state, include
   its complete RHS and the corresponding reference/cell constraints, and obtain
   the primal/tangent report. Use a separate monitoring system if assembly would
   overwrite a matrix still needed by the algorithm.

Application-specific callbacks supply these operations:

```cpp
auto result = NeoN::dsl::iterateToConvergence(
    [&] { performOneOuterIteration(); },
    [&] {
        auto original = assembleOriginalConstrainedEquationAtCurrentState();
        return NeoN::dsl::residualReport(original, u.internalVector());
    },
    maxOuterIterations,
    primalTolerance,
    tangentTolerance
);
```

The two long callback names above are application functions, not added NeoN
APIs. The working nonlinear [example](../test/finiteVolume/cellCentred/operator/adRegistered.cpp)
uses the same pattern for `(1 + u) u = p`, including matrix or
field relaxation and sensitivities in all configured slots.

`iterateToConvergence` checks after each complete outer iteration and throws if
the iteration limit is exhausted. It does not reset derivatives, advance time,
or differentiate the number of iterations selected by the stopping condition.
For a transient problem, keep `t`, `dt` and physical old-time fields fixed during
the inner nonlinear iteration; rotate old times only at the physical time-step
boundary. Supported old-time storage already preserves complete dual values.

## Pressure/velocity coupling

The integration point is the end of a complete outer corrector, after pressure
and velocity updates, field relaxation, flux corrections and boundary updates.
Re-evaluate at the final updated state after any additional `*Final` pass too.

The review found these concrete API distinctions:

- `NeoFOAM::PDE::linearSystem()` after `solve()` can contain matrix relaxation
  and reference/constraint modifications. It is not automatically an original
  nonlinear residual system.
- `PDE::solve(rhs)` and the RHS-taking `solveWith` save and then restore the owned
  RHS. For momentum calls with `-grad(p)`, the stored matrix is retained for HbyA,
  while the pressure-gradient RHS has been removed again. Monitoring that stored
  system directly omits part of the momentum equation.
- `PDE::assemble()` gives raw, unrelaxed expression assembly. It does not apply
  the reference and cell constraints registered for `solveImpl`. Monitoring
  assembly must apply the corresponding original-equation constraints explicitly.
  A separate RHS also needs to be assembled. Reassembling through a PDE can mutate
  its owned system, so monitor only after consumers finish or use independent
  expression/system storage.
- `neoPimpleFoam` feeds linear-solver initial/final statistics into
  `PimpleControl::ResidualMap`. Its pressure statistic is taken from the first
  pressure solve, and its velocity statistic reduces backend component entries.
  Those values do not evaluate the updated coupled governing equations or provide
  separate primal/tangent stopping tolerances.

For an active incompressible application, evaluate **original momentum and
continuity**, along with any required gauge/constraint conditions. A small
pressure-correction linear-solve residual alone does not certify convergence of
the complete coupled equations. Refresh fluxes and any active transport
coefficients/boundary contexts used by those governing residuals.

One callback must require every monitored equation and every slot to converge.
When returning a single `ResidualReport`, take a slotwise maximum of independently
normalized, finite equation reports with matching derivative-slot counts. Validate
all equation reports before that reduction: a maximum or short-circuited boolean
check can otherwise hide a NaN from another equation. Do not concatenate reports;
only entry zero is interpreted as primal. Do not report only the momentum or only
the pressure-correction equation as convergence of the coupled problem.

Adding automatic application wiring would require selecting those governing
residuals and preserving the application's corrector/final-pass ordering. It is
not supplied by converting the existing linear-statistics map, and this review
does not change the passive SIMPLE/PIMPLE algorithms or their numerical formulas.

## Verification and scope

Focused checks cover an already-converged primal with unconverged tangents,
all derivative slots, matrix and field relaxation at factors 0.35/0.7/1, and
original residual evaluation with component-diagonal corrections. Additional
checks ensure an invalid late tangent norm is rejected even when the primal
residual is still large. The existing component-correction test and configured
active constraints tests remain relevant when constructing a monitoring system.

This is local single-rank monitoring. Distributed/off-rank systems remain
rejected. CPU checks with one worker do not validate distributed reductions,
GPU behavior, arbitrary nonlinear convergence, every boundary configuration or
a complete turbulent active Navier–Stokes application. Reaching a fixed outer
iteration limit without meeting the original primal/tangent tolerances does not
establish the sensitivity of a converged governing solution.
