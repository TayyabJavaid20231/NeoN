# AD capability expansion — 2026-11-22

Updated **2026-11-27** after implementation, staged validation and convergence-helper review.
This report replaces the earlier registered/deferred checklist. It records implemented
capabilities separately from tested coverage and the deliberately excluded paths.

The expansion extends existing types and numerical formulas. It does not make every
NeoN or NeoFOAM application differentiable. Earlier dual-solver, vector-diffusion and
heat-example work is reused; those changes retain their separate tracking artifacts.

## Implemented capabilities

| Area | Implementation and supported scope |
| --- | --- |
| Primitives | `TensorT<T>`/`SymmTensorT<T>`, converting constructors, mixed component arithmetic, scaling, contractions and existing stress helpers support dual components. `Vec3`, `Tensor` and `SymmTensor` remain passive aliases. |
| Containers | Configured active scalar/vector/tensor instantiations cover the added `Vector` arithmetic, copies, packing and `take` operations. `Array`, `View`, `Field`, `BoundaryData`, `SegmentedVector`, database and old-time storage were already generic; their existing algorithms were reused. |
| Fields and boundaries | Active field/boundary registrations include calculated, fixed-value/gradient, extrapolated and empty combinations as applicable, plus active scalar/vector inletOutlet, slip and symmetry support. See `boundary.hpp` for exact registrations; tensor slip/symmetry transforms are not claimed. |
| Boundary contexts | Typed active field references can be stored without narrowing. Active scalar/vector inletOutlet uses the active flux's primal sign and preserves derivatives through the selected inlet/interior expression; passive flux lookup remains available. |
| Gradients | `GaussGreenGradT<ComponentType>`, typed factories and DSL `grad` support active scalar → active vector and active vector → active tensor. `CellLimitedGradT<ComponentType>` adds active limited gradients; `CellLimitedGrad` remains the passive alias. |
| Face gradients | Existing uncorrected/corrected reconstruction and generalized `limitedCorrected` (runtime scheme `limited`) retain active scalar/vector intermediates and limiter derivatives. |
| Interpolation | Linear, upwind and linearUpwind accept the registered passive/active scalar face-flux combinations for active scalar/vector fields. Linear interpolation also supports active tensors. Geometry-based weights and piecewise constant upwind selection weights remain passive. |
| Convection | Gauss and bounded divergence carry active face fluxes through explicit/implicit kernels, factories, metadata and face/cell assembly. Active fields also retain the existing passive-flux combinations. |
| Diffusion | The existing scalar-coefficient Gauss–Green Laplacian supports active scalar and vector fields, active/passive diffusivity and shared/componentwise vector matrix assembly. Component-diagonal transform-boundary corrections and active scalar pressure face-flux correction storage are retained. This is isotropic scalar-coefficient diffusion. |
| Sources and surface integration | Active source terms support registered scalar/vector fields and passive/active scalar source coefficients; explicit Su/Sp and implicit Sp retain their existing formulas. Generic surface integration and explicit DSL `div(flux)` preserve configured active scalar/vector flux values. |
| Native time paths | Active scalar/vector BDF1/BDF2 assembly, full-dual physical histories and native forwardEuler/backwardEuler/steadyState registrations are retained. `ddtFluxCorr` and its boundary helpers now carry active history and limiter values. Time and step size remain passive. |
| DSL coefficients | `TypedCoeff<T>`/`CoeffFor<ValueType>` extend through operator mixins, spatial/temporal wrappers, expression scaling and applicable kernels. `Coeff` remains the passive alias. The explicit Ddt scaling exception is preserved, as described below. |
| Default optimization (review item 1) | Active expressions bypass Div/Laplacian fusion at compile time and retain separate operators, including expressions without a fusion candidate. Existing passive optimizer behavior is preserved. The fused kernels themselves are not generalized for AD. |
| LA support | Existing implicit dual solves and generalized packing/residual utilities support scalar systems, shared scalar-component matrices with vector RHS, and componentwise vector matrices. Active momentum diagonal/rAU/HbyA helpers preserve the passive segregated formulas. |
| Relaxation (review item 2) | Matrix helpers use scalar-component/`Vec3T` arithmetic and the agreed branch policy. Existing full-dual field snapshots/relaxation are reused. Matching matrix/RHS changes, component corrections and existing passive ordering are preserved. |
| Nonlinear monitoring | `dsl::residualReport` and caller-driven `iterateToConvergence` check original primal and all tangent equations. The report validator checks every slot, including invalid late tangent norms. Integration requires an application callback; existing SIMPLE/PIMPLE controllers are not automatically replaced. |
| Tensor inverse placeholders (review item 3) | Active `TensorT`/`SymmTensorT` `inv()` returns the same constant identity as the passive placeholder, with zero derivatives. A mathematical tensor inverse was deliberately not introduced. |
| NeoFOAM segregated coupling (review item 5) | PDE matrix defaults, active references/constraints and scheme metadata are generalized. Pressure/velocity helpers cover rAU, HbyA, rAtU, consistent corrections, predicted/corrected flux and velocity updates with active components. Existing exported passive functions forward to the typed implementations. |

Use `NeoN::ad::Scalar`, `ad::Vec3`, `ad::Tensor` and `ad::SymmTensor` from the
matching `NeoN/ad/*.hpp` headers. `ad::Vec3` is `Vec3T<ad::Scalar>`. Out-of-line
code is instantiated for `NeoN_AD_N_DERIVATIVES` configured at build time;
a different `Dual<scalar,N>` requires matching instantiations.

## Branches, bounding and limiter derivatives

The policy agreed on 2026-11-26 is implemented:

- Select a branch using primal values, then differentiate the selected expression,
  including its limiter coefficients, bounds and ratios. Limiter weights are not
  automatically frozen.
- `NeoN::abs`, `min`, `max` and `clamp` accept the supported dual/passive arguments.
  Equal-primal `min`/`max` select the **first** argument with its complete dual;
  `clamp` retains its input at either bound. Scalar `abs(0)` has zero tangent.
- Active `mag(Vec3T<T>)` returns zero tangent at the zero vector. The generic dual
  square-root derivative is unchanged. This is not a regularization of all tensor
  norms or other singular mathematical operations.
- Cell-limiter extrema gather candidates per cell in stable order: the center
  first, then ordered internal-face neighbors and boundary candidates. Selection
  preserves the complete winning dual instead of reducing derivative components
  independently. This avoids dual atomic min/max winner races in that path.
- `stopGradient` on a dual value is explicit: it preserves the primal and zeros every derivative.
  Freezing a solution-dependent limiter this way is an approximation to the
  differentiated limited calculation.

These conventions define behavior at switches; they do not assert a unique classical
derivative exists there. Existing thresholds and stabilization constants are retained;
no smoothing or new denominator regularization is added. Finite-difference comparisons
apply away from switches. Multi-worker race behavior has not been validated.

## Active inputs and coefficient lifetime

Convection retains both terms of `(flux * field)' = flux' * field + flux * field'`.
A flux computed from an active velocity remains active even though face geometry is
passive. Existing default `FluxType=scalar` calls remain available.

Active inputs require a result/unknown type that can retain their derivatives. The
registered active-flux paths use active transported fields; a passive `VolumeField`
is not automatically promoted by an active argument. Do not extract a primal scalar
to force an active physical value through a passive API.

A typed DSL coefficient can hold an active value, borrow an active coefficient-vector
view, or borrow a passive scalar-vector view and promote entries during indexed access.
No temporary converted vector is retained. These views and boundary-context references
are non-owning: referenced fields/storage must outlive all operator/expression uses.
Use indexed coefficient access for an active coefficient backed by a passive view;
its native active `view()` is deliberately unavailable for that representation.

Multiplying two field-backed DSL coefficient views remains explicitly unsupported,
as in the previous passive API. Type generalization does not remove that restriction
or change which numerical operators consume their scaling coefficient.

## Implicit solves, relaxation and convergence

The existing dual solve differentiates each assembled linear solve implicitly:

```text
A0 x0 = b0
A0 x'_q = b'_q - A'_q x0
```

Effective component diagonals and their derivatives are included when transform
boundary corrections are present. Shared scalar matrices with vector RHS and
componentwise vector matrices remain segregated/component solves, not full block
systems. The backend still solves passive systems; it does not differentiate its
Krylov iteration path.

Fixed user-configured relaxation factors remain passive. Full-dual nonlinear iterates
are retained across outer iterations, separately from physical old-time fields.
Matrix relaxation preserves the existing CSR-based dominance rule and source correction:

```text
(Ak + Rk) candidate = bk + Rk uk
```

Field relaxation retains `u_next = u_previous + beta * (candidate - u_previous)`
where configured. Matrix relaxation is not automatically replaced by field relaxation.
For transform boundaries, the effective diagonal is `D_CSR - diagCmpt[c]`; derivatives
of that correction are carried through the solve and residual evaluation. The passive
shared-CSR relaxation rule is preserved rather than redesigned as a per-component
or block dominance rule.

A converged linear solve or primal solution alone does not establish converged
sensitivities. Update boundaries and dependent active fields, reassemble the original
**unrelaxed** constrained equations at the updated state, then check the primal and
every derivative slot. `residualReport` includes component-diagonal corrections and
uses maximum norms normalized per slot by `1 +` the matching RHS maximum norm.
`iterateToConvergence` throws on iteration exhaustion; invalid report norms are rejected.

The caller must provide the original-equation assembly. A stored NeoFOAM PDE system
may be relaxed, and `solve(rhs)` restores away the additional RHS used in the solve.
`PDE::assemble()` does not apply the reference/cell constraints registered for
`solveImpl`. Monitoring must reconstruct the complete original RHS and constraints
without corrupting a cached matrix still needed by the algorithm.

For coupled flow, require original momentum, continuity and relevant gauge/constraint
conditions to converge after all corrections and any final pass. Existing PIMPLE
linear-statistics maps are not this check. See the reviewed
[convergence usage guide](ad-convergence-usage.md) for ordering, report combination and
the callback contract. Automatic active SIMPLE/PIMPLE application wiring and a new
nonlinear Jacobian solver are not supplied by this expansion.

## Explicit Ddt compatibility

**The existing explicit `DdtOperator` omission of its stored operator-scaling
coefficient is preserved for both passive and active evaluation.** Implicit BDF1/BDF2
already apply that coefficient. No explicit-scaling correction or passive numerical
behavior change was made as part of the AD work. A regression checks this intentional
compatibility exception; active DSL scaling support must not be interpreted as fixing it.

## Assumptions, skipped paths and remaining limitations

- **MPI AD (review item 4): deferred.** Existing off-rank/distributed dual-solve
  rejection is retained. Local solves in an MPI-enabled build are distinct from a
  distributed mesh solve. Distributed tangent RHS/halo assembly, global differentiated
  reductions and distributed convergence monitoring are not implemented/validated.
- **Fused active kernels: excluded.** `GaussGreenDivLaplacian` and
  `gaussGreenDdtDivLaplacian` retain passive assumptions and their existing boundary
  formulas. Use the separate active operators; the default active optimizer bypasses
  the unsupported fusion.
- **Geometry, time and time-step inputs: passive by agreement.** Material, source,
  boundary and flow-parameter sensitivities are conditional on fixed geometry and a
  prescribed time schedule. Active transient fields and their physical histories
  still evolve with derivatives. Parameter-dependent mesh adaptation, adaptive time
  selection or observation-time changes are outside the differentiated path, even
  when the named design variable is a material/flow parameter.
- **External time integration: deferred.** SUNDIALS/Runge–Kutta adapters are outside
  the validated active path; native registered time paths remain available.
- **Full tensor/block solves: deferred.** Tensor primitives do not provide block
  coupling. Scalar-coefficient diffusion support does not imply anisotropic tensor
  conductivity discretization, which is a separate operator capability.
- **Tensor inverse: a placeholder.** Tensor/symmetric-tensor `inv(T)=I` has zero
  tangents for arbitrary input. Scalar reciprocal and componentwise vector reciprocal
  retain their existing mathematical behavior; no tensor inverse derivative is claimed.
- **Complete applications: not claimed.** Generalized segregated helpers and their
  manufactured test do not establish a fully active turbulent Navier–Stokes solver.
  OpenFOAM conversion/output, turbulence APIs, all boundary combinations and automatic
  outer-loop sensitivity stopping are not all generalized or validated.
- **Coverage is finite.** No GPU, distributed AD, multi-worker stress testing, single
  precision or alternate derivative-capacity validation was performed. Limited face-
  gradient FD checks use 1D geometry, so they do not establish non-orthogonal/skewed 3D
  limiter accuracy. Field-backed DSL coefficient views have focused storage/access checks,
  not FD coverage for every operator combination. The coupled test uses the existing cubic
  fixture. Passive numerical formulas are retained; differentiability of every nonlinear
  problem is not guaranteed.

## Validation completed on 2026-11-27

The existing Release/double-precision build used derivative capacity **3**, Ginkgo,
and Kokkos Serial/Threads. MPI compilation was enabled; runs were single-rank and
used one worker. Builds/tests were serialized on one pinned CPU core at low priority,
with 8-second work/12-second rest intervals for longer commands, 45-second cooldowns
before test batches and 20-second gaps between suites.

| Check | Recorded result and coverage |
| --- | --- |
| `adOperators` | **23,236 assertions / 8 cases passed.** Sources, surface integration, passive-flux transport, interpolation, gradients/face gradients, manufactured BDF history/source solves, runtime forwardEuler, tensor/container preservation and active reference/fixed-value constraints. |
| `adRegistered` | Latest focused run: **5,938 assertions / 10 cases passed.** Active-flux explicit/implicit divergence with face/cell assembly, active expression scaling and coefficient-view checks, limited gradients, branch/zero conventions, tensor identity placeholders, full-dual relaxation, all-slot original residuals, an already-converged primal with unconverged tangents, invalid late tangent norms, BDF flux histories and inletOutlet selection. |
| Selected NeoN regressions | **19/19 suites passed** in the staged run listed below. The later helper-only review rebuilt/reran `adRegistered`; unrelated suites were not repeated after that focused change. |
| `vectorDiffusion` within that run | Active/passive diffusivity, face/cell assembly and configured derivative slots; fixed-value, fixed-gradient, slip and symmetry cases; shared/component matrix comparison. This does not validate every coupled-flow transform-boundary combination. |
| NeoFOAM active coupling | `neofoam_test_adPressureVelocityCoupling`: **10 assertions / 1 case passed.** Manufactured momentum solve, rAU/HbyA, pressure solve, corrected face flux and velocity; primal agreement and finite, nonzero FD sensitivity with relative AD/FD tolerance `2e-5`. One physical parameter is seeded. |
| NeoFOAM passive regressions | `neofoam_test_pressureVelocityCoupling`: **718 assertions / 1 case passed**; `neofoam_test_momentum`: **24 assertions / 1 case passed** against the existing OpenFOAM reference behavior. |

The 19 selected NeoN suites were:

```text
adRegistered adOperators coeff optimizer relaxation constraints ddtOperator
cellLimitedGrad laplacianOperator vectorDiffusion gaussGreenDiv boundedDiv
gaussGreenDivLaplacian sourceTerm dual vec3 tensor symmTensor ginkgo
```

The later NeoFOAM test correction fixed a missing dictionary brace and strengthened
the FD check; no additional solver/core formula changes were required. The convergence
review fixed report validation so an earlier unconverged norm cannot hide a later
nonfinite/negative tangent norm.

Persistent evidence is beside the repositories in
`ad-checkpoint-2026-11-26/`: `STATE.md`, validation result JSON files, combined build/test
logs and per-suite logs, including the later convergence-review log. Historical test
results are not presented as a fresh full-suite run after every later edit. This
capability-document update did not run builds/tests or change numerical code.

## Entry points and change tracking

Useful implementation entry points:

- `include/NeoN/core/primitives/{dual,vec3,tensor,symmTensor}.hpp` — primitive rules.
- `include/NeoN/dsl/{coeff,operator,spatialOperator,temporalOperator,expression,optimizer,solver,convergence}.hpp` — typed assembly, scaling, optimization and iteration helpers.
- `include/NeoN/finiteVolume/cellCentred/` and matching `src/` — typed operators,
  interpolation, face gradients, histories and boundary contexts/registrations.
- `include/NeoN/linearAlgebra/` — existing dual solve and generalized matrix utilities.
- Sibling `NeoFOAM/include/NeoFOAM/datastructures/pde.hpp`,
  `compatibility/fvSchemes.hpp`, and `algorithms/pressureVelocityCoupling.{hpp,tpp}`,
  plus its matching `.cpp` — segregated active coupling and passive forwarding APIs.
- `test/finiteVolume/cellCentred/operator/{adOperators,adRegistered,vectorDiffusion}.cpp`
  and sibling `NeoFOAM/test/adPressureVelocityCoupling.cpp` — focused AD checks.

The earlier `ad-expansion-2026-11-22.patch` and the 2026-11-26 limiter/relaxation,
tensor-placeholder, coupled-scope and active-input planning patches remain historical
artifacts in the workspace root (beside `NeoN/` and `NeoFOAM/`). Their old deferred
wording describes the planning stage, not the current capability status.

The saved `ad-checkpoint-2026-11-26/working-tree.patch` is **cumulative**: it includes
earlier uncommitted work and must not be reversed as though it isolated this expansion.
The later `neofoam-coupling-validation-2026-11-27.patch` and
`ad-convergence-review-2026-11-27.patch` record their respective focused follow-ups.
`ad-capability-documentation-2026-11-27.patch` records this documentation-only update.

The consolidated feature-scoped artifact is
`ad-registered-implementation-2026-11-27.patch`, with separate NeoN/NeoFOAM patches,
a file/hash manifest and before/after source archives. It combines the registered
implementation and its later validation, convergence and documentation follow-ups;
it excludes earlier example/configuration/backend changes and generated outputs.

The first temporary pre-implementation snapshot was lost during interruption.
The recorded baseline was reconstructed from repository HEADs, historical patches,
saved documents and conservative reversals of the registered additions in overlapping
files. Earlier primitive traits, Vec3T/tensor support, TypedCoeff and active diffusion
foundations are preserved. **The reconstructed baseline is not certified as a byte-for-
byte recovery of the original 2026-11-26 working tree.** Per-file provenance and safe
check commands are in `ad-registered-implementation-2026-11-27.README.md` and its
manifest. The before/after archives make the exact patch endpoints inspectable.

Packaging checks cover forward application, reverse application and exact file hashes
in separate file trees; they are not additional numerical test runs. Existing working
source files were not rolled back. The consolidated patch includes the focused follow-
ups, so they must not be applied again on top of it. Historical artifact path prefixes
differ; use the matching working directory/strip count and check reverse application
before any rollback. No commits, staging or resets were performed during the staged work.
