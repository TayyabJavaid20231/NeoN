# Automatic differentiation in NeoN

Status: **experimental**, forward mode only.

## Scope of this branch

This branch establishes the forward-mode vertical slice: declare design
variables, propagate derivatives through ordinary arithmetic, read exact
sensitivities. It is deliberately the smallest complete path from user
declaration to verified gradient.

**In scope:** scalar and small-array design variables (model coefficients,
operating conditions, parameterisation coefficients).

**Out of scope, deliberately:**

- *Mesh coordinates.* Geometric quantities (`mesh.V()`, `mesh.Sf()`, face
  distances, non-orthogonality corrections) remain plain `NeoN::scalar`. Any
  attempt to differentiate through mesh metrics is therefore a compile error
  rather than a silently wrong sensitivity. This also keeps the Jacobian
  sparsity pattern fixed and leaves the skewness corrections passive.
- *Reverse mode.* Needed once `n_alpha` reaches `O(n_face)` or `O(n_cell)`. The
  registry contract is written to be mode-agnostic so `gradient()` keeps its
  signature when sensitivities start coming from an adjoint sweep.

## Why forward mode, and why not a tape

Forward mode costs one primal evaluation per design variable and requires no
history. Reverse mode costs one per functional but must traverse the primal
backwards.

Tape-based AD (CoDiPack, dco, Adept) records an execution trace at scalar-
operation granularity. On GPU this fails on five independent counts: unbounded
dynamic allocation in device code; tape size of order 10^9 entries for a single
LES timestep; a global append cursor that serialises thread writes; a reverse
sweep of random-access atomics; and an active type whose layout breaks
coalescing and downstream `double*` interfaces.

`Dual<T, N>` avoids all of these by fixing `N` at compile time: the type is
trivially copyable, has no pointers, and allocates nothing.

## Layout note

`Dual` is Array-of-Struct. For `N <= ~4` this is generally the better device
choice since a cell's derivatives are consumed with its value. For larger `N`,
Struct-of-Array with a hidden derivative dimension (cf. Sacado's Kokkos View
support) should be **measured before committing** — coalescing behaviour of the
derivative dimension is where most GPU AD attempts quietly lose 5-10x.

## Explicit Gauss Laplacian

The explicit `Gauss linear uncorrected` path supports `NeoN::ad::Scalar` for
`phi`, with either `scalar` or the same dual type for the surface diffusion
coefficient `gamma`. Mesh geometry and the DSL operator multiplier stay passive.
Use a dual-valued `phi` even when only `gamma` is active; initialize passive
values with `D(value)` and seed an active direction with `D(value, slot)`.

```cpp
using D = NeoN::ad::Scalar;
// phi is VolumeField<D>; gamma is SurfaceField<D> or SurfaceField<scalar>.
phi.correctBoundaryConditions();
auto lap = NeoN::dsl::exp::laplacian(gamma, phi);
lap.read(NeoN::TokenList({
    std::string("Gauss"), std::string("linear"), std::string("uncorrected")
}));
NeoN::Vector<D> source(phi.exec(), phi.mesh().nCells(), NeoN::zero<D>());
lap.explicitOperation(source);
auto host = source.copyToHost();
// host.view()[i].value() is the primal; .deriv(slot) is its directional derivative.
```

The factory table belongs to the full `<FieldValueType, AssemblyType, CoeffType>`
specialization. Selecting `"Gauss"` at runtime chooses a scheme within that
typed table. The explicit wrapper creates only the same-type strategy and does
not require a scalar-matrix strategy.

The optional default AD build uses `NeoN_AD_N_DERIVATIVES`, which defaults to 3
to match the three design variables in `forwardSensitivity.cpp`. To change
the width of that precompiled AD build, configure and rebuild:

```sh
cmake -S . -B build -DNeoN_AD_N_DERIVATIVES=8
cmake --build build
```

`NeoN::ad::Scalar` aliases `Dual<NeoN::scalar, NeoN::ad::nDerivatives>`. Use it
with `DesignVariables<NeoN::scalar, NeoN::ad::nDerivatives>` so field values and
registered design variables share the same type. Capacity is an upper bound:
a case may declare fewer variables, leaving the remaining derivative slots
zero.

### Application-selected width

After `find_package(NeoN CONFIG REQUIRED)`, call `neon_enable_ad(mySolver, 8)`
for an application target that already exists. The helper links NeoN and
provides `NEON_APPLICATION_AD_WIDTH` to that target. Use that width for both
the active scalar and the design variable registry.

```cpp
using D = NeoN::ad::ScalarFor<NEON_APPLICATION_AD_WIDTH>;
NeoN::ad::DesignVariables<NeoN::scalar, D::nDeriv> variables;
```

The helper reuses the precompiled AD code when the requested width matches the
library's default. Otherwise it compiles the active instantiations for the
requested width into the application build. The same implementation sources
supply containers, linear algebra, boundary conditions, finite-volume schemes,
and time integrators. The helper links the AD object files directly so schemes
used by name are included. Mesh code, executors, sparsity, and the passive
linear solver backend come from the compiled library.

With `-DNeoN_BUILD_DEFAULT_AD=OFF`, the library ships only the passive
instantiations. The installed package still ships the sources needed for
application-selected AD. The existing in-tree AD examples, tests, and Python
bindings use the default AD build.

`N` remains fixed for the application build. All MPI ranks in a run must use
the same width and scalar precision because active halo exchange transfers the
full value. For a CUDA installation that compiles Kokkos using the CMake CUDA
language, enable CUDA in the application project before calling the helper.

See [applicationWidth](../examples/ad/applicationWidth/README.md) for a complete
implicit diffusion example, including builds at two widths from one install.

Implicit AD assembly and corrected AD schemes remain unsupported; distributed
AD and GPU execution have not been verified.

The primitive traits now use struct specializations, so `one<D>()`, `zero<D>()`,
and `inv(D)` need no registration macro. Typed DSL coefficients are available as
`dsl::TypedCoeff<T>`; `dsl::Coeff` aliases the scalar specialization for existing
operators. Differentiating a DSL multiplier would also require carrying its
type through the operator mixin and type-erased DSL interfaces.

## Differentiability audit — not yet done

Comparisons on `Dual` act on the primal only, so a branch taken on a comparison
is not differentiated. The following need an explicit decision (frozen vs.
smoothed) before results are trusted:

- upwind and linearUpwind switching
- the limited-corrected `snGrad` limiter
- `min`/`max` in limiters
- `sqrt` near zero (`ROOTVSMALL` guards)
- wall functions

## Verification

`examples/ad/standalone/forwardSensitivity.cpp` solves 1D steady diffusion and
compares AD gradients against central finite differences for three design
variables and two functionals.

```
cd examples/ad/standalone
g++ -std=c++20 -Ishim -I../../../include forwardSensitivity.cpp -o forwardSensitivity
./forwardSensitivity
```

The `shim/` directory contains a minimal stand-in for `Kokkos_Core.hpp` so the
example builds with no Kokkos installation. It is never on the include path of a
normal NeoN build.

The Laplacian regression in
`test/finiteVolume/cellCentred/operator/laplacianOperator.cpp` checks primal
values against a scalar reference and an analytic interior result, and checks
both field and diffusion-coefficient derivatives against central differences
in every configured derivative slot, using the design-variable registry.
It also covers passive gamma, boundary contributions, scaling, accumulation,
copying, and both constructor and `read()` scheme selection.

Unit tests: `test/core/primitives/dual.cpp`, including the shared-leaf diamond
case — one design variable reaching the functional by two paths. Getting the
accumulation wrong there yields a partial gradient that looks entirely
plausible, which is why it is tested explicitly.

Finite differences are only a first-line check; they share the primal code path
and cannot detect an error common to both. Once reverse mode exists, the
tangent-adjoint dot-product identity

    <J_bar, J_dot> = <alpha_bar, alpha_dot>

holds to machine precision and should become the primary test, applied operator
by operator. Note it holds only where the primal is genuinely differentiable —
the switches listed above will break it at switching points.

## Next steps

1. Extend explicit AD to corrected schemes and verify distributed and GPU paths.
2. Add implicit assembly and solver sensitivities using the implicit function
   theorem with the existing linear solver.
3. Carry active DSL multipliers through the operator interfaces when needed.
