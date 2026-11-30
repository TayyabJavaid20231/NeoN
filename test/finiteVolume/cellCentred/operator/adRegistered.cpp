// SPDX-FileCopyrightText: 2026 NeoN authors
// SPDX-License-Identifier: MIT
#include "catch2_common.hpp"
#include "../../../dsl/common.hpp"
#include "NeoN/dsl/convergence.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/ddtFluxCorr.hpp"
#include "NeoN/ad/tensor.hpp"
#include "NeoN/ad/symmTensor.hpp"
#include <cmath>
#include <limits>

namespace
{
namespace fv = NeoN::finiteVolume::cellCentred;
using NeoN::scalar;
using D = NeoN::ad::Scalar;
using V = NeoN::ad::Vec3;
void near(scalar a, scalar b)
{
    REQUIRE(std::isfinite(a));
    REQUIRE(std::abs(a - b) < scalar(2e-6) * std::max(scalar(1), std::abs(b)));
}

template<typename T>
T fieldValue(NeoN::ScalarComponentType<T> p, scalar x)
{
    auto y = p * p * x * x + scalar(0.7) * p * x + scalar(0.2);
    if constexpr (NeoN::detail::isVec3T<T>) return {y, -2 * y, 3 * y};
    else
        return y;
}

template<typename T>
NeoN::Vector<T> evaluate(
    const NeoN::Executor& exec,
    NeoN::ScalarComponentType<T> p,
    std::string op,
    std::string scheme,
    bool implicit,
    bool cell
)
{
    using C = NeoN::ScalarComponentType<T>;
    auto mesh = NeoN::create1DUniformMesh(exec, 7);
    std::vector<fv::VolumeBoundary<T>> bcs;
    for (NeoN::localIdx patch = 0; patch < 2; ++patch)
        bcs.emplace_back(
            mesh,
            NeoN::Dictionary {
                {"type", std::string("fixedValue")}, {"fixedValue", fieldValue<T>(p, scalar(patch))}
            },
            patch
        );
    fv::VolumeField<T> phi(exec, "phi", mesh, bcs);
    auto x = phi.internalVector().view();
    NeoN::parallelFor(
        exec, {0, mesh.nCells()}, NEON_LAMBDA(NeoN::localIdx i) {
            x[i] = fieldValue<T>(p, (scalar(i) + scalar(0.5)) / 7);
        }
    );
    phi.correctBoundaryConditions();
    NeoN::Vector<T> out(exec, mesh.nCells(), NeoN::zero<T>());
    if (op == "limited")
    {
        fv::SurfaceField<T> result(
            exec, "snGrad", mesh, fv::createCalculatedBCs<fv::SurfaceBoundary<T>>(mesh)
        );
        fv::FaceNormalGradient<T> gradient(
            exec, mesh, NeoN::TokenList {std::string("limited"), scalar(0.4)}
        );
        gradient.faceNormalGrad(phi, result);
        return result.internalVector().copyToHost();
    }
    if (op == "cellLimited")
    {
        fv::CellLimitedGradT<C> gradient(
            exec, mesh, NeoN::TokenList {std::string("Gauss"), std::string("linear"), scalar(1)}
        );
        if constexpr (NeoN::detail::isVec3T<T>)
        {
            fv::VolumeField<NeoN::TensorT<C>> g(
                exec,
                "grad",
                mesh,
                fv::createCalculatedBCs<fv::VolumeBoundary<NeoN::TensorT<C>>>(mesh)
            );
            gradient.gradTensor(phi, g, NeoN::dsl::CoeffFor<T>(p));
            const auto gv = g.internalVector().view();
            auto o = out.view();
            NeoN::parallelFor(
                exec, out.range(), NEON_LAMBDA(NeoN::localIdx i) {
                    o[i] = T(gv[i](0, 0), gv[i](1, 0), gv[i](2, 0));
                }
            );
        }
        else
        {
            NeoN::Vector<NeoN::Vec3T<C>> g(exec, mesh.nCells());
            gradient.grad(phi, NeoN::dsl::CoeffFor<T>(p), g);
            const auto gv = g.view();
            auto o = out.view();
            NeoN::parallelFor(
                exec, out.range(), NEON_LAMBDA(NeoN::localIdx i) { o[i] = gv[i][0]; }
            );
        }
        return out.copyToHost();
    }
    fv::SurfaceField<C> flux(
        exec, "flux", mesh, fv::createCalculatedBCs<fv::SurfaceBoundary<C>>(mesh)
    );
    NeoN::fill(flux.internalVector(), p);
    NeoN::fill(flux.boundaryData().value(), p);
    fv::BoundaryContext context;
    context.insert("flux", flux);
    REQUIRE(context.template hasSurfaceField<C>("flux"));
    const auto input =
        scheme == "bounded"
            ? NeoN::TokenList {std::string("bounded"), std::string("Gauss"), std::string("upwind")}
            : NeoN::TokenList {std::string("Gauss"), scheme};
    std::shared_ptr<NeoN::la::MeshIterationStrategy> strategy =
        std::make_shared<NeoN::la::FaceBasedIterator>();
    if (cell) strategy = std::make_shared<NeoN::la::CellBasedIterator>();
    auto system = NeoN::la::createEmptyLinearSystem<C, T>(mesh, strategy);
    if (op == "div")
    {
        auto term = implicit ? NeoN::dsl::imp::div(flux, phi) : NeoN::dsl::exp::div(flux, phi);
        term.read(input);
        auto scaled = p * term;
        if (implicit)
        {
            scaled.implicitOperation(system);
            NeoN::la::computeResidual(system.matrix(), system.rhs(), phi.internalVector(), out);
        }
        else
            scaled.explicitOperation(out);
    }
    else
    {
        fv::VolumeField<C> coeff(
            exec, "c", mesh, fv::createCalculatedBCs<fv::VolumeBoundary<C>>(mesh)
        );
        NeoN::fill(coeff.internalVector(), C(2));
        auto term = NeoN::dsl::imp::source(coeff, phi);
        NeoN::dsl::Expression<T> eq = p * NeoN::dsl::Expression<T>(term);
        auto optimized = NeoN::dsl::optimize(eq);
        optimized.assemble(scalar(0), scalar(1), system);
        NeoN::la::computeResidual(system.matrix(), system.rhs(), phi.internalVector(), out);
    }
    return out.copyToHost();
}

template<typename A, typename P>
void check(const NeoN::Executor& exec, std::string op, std::string scheme, bool implicit, bool cell)
{
    const scalar p = scalar(1.37), h = scalar(1e-5);
    const auto active = evaluate<A>(exec, D(p, 0), op, scheme, implicit, cell);
    const auto primal = evaluate<P>(exec, p, op, scheme, implicit, cell);
    const auto plus = evaluate<P>(exec, p + h, op, scheme, implicit, cell);
    const auto minus = evaluate<P>(exec, p - h, op, scheme, implicit, cell);
    for (NeoN::localIdx i = 0; i < active.size(); ++i)
    {
        if constexpr (NeoN::detail::isVec3T<A>)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                near(active.view()[i][c].value(), primal.view()[i][c]);
                near(
                    active.view()[i][c].deriv(0), (plus.view()[i][c] - minus.view()[i][c]) / (2 * h)
                );
            }
        }
        else
        {
            near(active.view()[i].value(), primal.view()[i]);
            near(active.view()[i].deriv(0), (plus.view()[i] - minus.view()[i]) / (2 * h));
        }
    }
}
}

TEST_CASE("Registered active flux and DSL scaling", "[ad]")
{
    auto [name, exec] = GENERATE(allAvailableExecutor());
    auto scheme = GENERATE(
        std::string("linear"),
        std::string("upwind"),
        std::string("linearUpwind"),
        std::string("bounded")
    );
    bool implicit = GENERATE(false, true), cell = GENERATE(false, true);
    CAPTURE(name, scheme, implicit, cell);
    check<D, scalar>(exec, "div", scheme, implicit, cell);
    check<V, NeoN::Vec3>(exec, "div", scheme, implicit, cell);
    check<D, scalar>(exec, "source", scheme, implicit, cell);
}

TEST_CASE("Registered limited gradients", "[ad]")
{
    auto [name, exec] = GENERATE(allAvailableExecutor());
    auto op = GENERATE(std::string("cellLimited"), std::string("limited"));
    CAPTURE(name, op);
    check<D, scalar>(exec, op, "linear", false, false);
    check<V, NeoN::Vec3>(exec, op, "linear", false, false);
}

TEST_CASE("Dual branch conventions and constant tensor inverse placeholders", "[ad]")
{
    D a(2, 0), b(2);
    b.deriv(0) = 7;
    near(NeoN::min(a, b).deriv(0), 1);
    near(NeoN::max(a, b).deriv(0), 1);
    near(NeoN::clamp(a, D(2), D(3)).deriv(0), 1);
    near(NeoN::min(a, scalar(2)).deriv(0), 1);
    near(NeoN::min(scalar(2), a).deriv(0), 0);
    near(NeoN::max(a, scalar(2)).deriv(0), 1);
    near(NeoN::max(scalar(2), a).deriv(0), 0);
    near(NeoN::clamp(a, scalar(1), scalar(2)).deriv(0), 1);
    near(NeoN::abs(D(0, 0)).deriv(0), 0);
    near(NeoN::stopGradient(a).deriv(0), 0);
    const auto norm = NeoN::mag(V(D(0, 0), D(0), D(0)));
    near(norm.value(), 0);
    near(norm.deriv(0), 0);
    const auto t = NeoN::inv(NeoN::ad::Tensor(a));
    const auto s = NeoN::inv(NeoN::ad::SymmTensor(a));
    for (size_t r = 0; r < 3; ++r)
        for (size_t c = 0; c < 3; ++c)
        {
            near(t(r, c).value(), r == c ? 1 : 0);
            near(s(r, c).value(), r == c ? 1 : 0);
            for (int slot = 0; slot < D::nDeriv; ++slot)
            {
                near(t(r, c).deriv(slot), 0);
                near(s(r, c).deriv(slot), 0);
            }
        }
}

TEST_CASE("Typed coefficient views preserve passive and active storage", "[ad]")
{
    NeoN::Vector<scalar> passive(NeoN::SerialExecutor {}, 2, scalar(3));
    NeoN::Vector<D> active(NeoN::SerialExecutor {}, 2, D(4, 0));
    NeoN::dsl::CoeffFor<D> c = NeoN::dsl::Coeff(passive);
    c *= D(2, 0);
    near(c[0].value(), 6);
    near(c[0].deriv(0), 3);
    NeoN::dsl::CoeffFor<D> d(active);
    d *= D(2, 0);
    near(d[0].value(), 8);
    near(d[0].deriv(0), 6);
}

TEST_CASE("Relaxed nonlinear solves converge primal and all tangent equations", "[ad]")
{
    auto [name, exec] = GENERATE(allAvailableExecutor());
    auto alpha = GENERATE(scalar(0.35), scalar(0.7), scalar(1));
    bool matrixRelaxation = GENERATE(false, true);
    bool primalAlreadyConverged = GENERATE(false, true);
    CAPTURE(name, alpha, matrixRelaxation, primalAlreadyConverged);
    auto mesh = NeoN::createSingleCellMesh(exec);
    fv::VolumeField<D> phi(exec, "u", mesh, fv::createCalculatedBCs<fv::VolumeBoundary<D>>(mesh));
    const scalar exactPrimal = (std::sqrt(scalar(13)) - 1) / 2;
    NeoN::fill(phi.internalVector(), D(primalAlreadyConverged ? exactPrimal : scalar(2)));
    D p(3, 0);
    for (int slot = 1; slot < D::nDeriv; ++slot)
        p.deriv(slot) = scalar(slot + 1);
    NeoN::la::Solver solver(
        exec,
        NeoN::Dictionary {
            {"solver", std::string("Ginkgo")},
            {"type", std::string("solver::Cg")},
            {"criteria",
             NeoN::Dictionary {{"iteration", 30}, {"relative_residual_norm", scalar(1e-13)}}}
        }
    );
    auto assemble = [&]
    {
        auto ls = NeoN::la::createEmptyLinearSystem<D>(mesh);
        const auto u = phi.internalVector().view();
        auto a = ls.matrix().values().view(), b = ls.rhs().view();
        NeoN::parallelFor(
            exec, {0, 1}, NEON_LAMBDA(NeoN::localIdx i) {
                a[i] = D(1) + u[i];
                b[i] = p;
            }
        );
        return ls;
    };
    if (primalAlreadyConverged)
    {
        const auto initial = NeoN::dsl::residualReport(assemble(), phi.internalVector());
        REQUIRE(initial.relativeNorms[0] <= scalar(1e-10));
        REQUIRE_FALSE(initial.converged(scalar(1e-10), scalar(1e-10)));
    }
    auto report = NeoN::dsl::iterateToConvergence(
        [&]
        {
            auto previous = NeoN::dsl::fieldRelaxationSnapshot(phi);
            auto system = assemble();
            if (matrixRelaxation) NeoN::dsl::applyMatrixRelaxation(system, phi, alpha);
            solver.solve(system, phi.internalVector());
            if (!matrixRelaxation) NeoN::dsl::applyFieldRelaxation(phi, previous, alpha);
        },
        [&] { return NeoN::dsl::residualReport(assemble(), phi.internalVector()); },
        250,
        scalar(1e-10),
        scalar(1e-10)
    );
    REQUIRE(report.iterations > 0);
    if (primalAlreadyConverged) REQUIRE(report.iterations > 1);
    REQUIRE(report.residual.converged(scalar(1e-10), scalar(1e-10)));
    auto host = phi.internalVector().copyToHost();
    near(host.view()[0].value(), ((std::sqrt(scalar(13)) - 1) / 2));
    for (int slot = 0; slot < D::nDeriv; ++slot)
        near(host.view()[0].deriv(slot), p.deriv(slot) / std::sqrt(scalar(13)));
    REQUIRE_THROWS(
        NeoN::dsl::iterateToConvergence(
            [] {}, [] { return NeoN::dsl::ResidualReport {{scalar(1)}}; }, 2, scalar(0), scalar(0)
        )
    );
}

TEST_CASE("Component boundary corrections retain relaxation sensitivities", "[ad]")
{
    auto [name, exec] = GENERATE(allAvailableExecutor());
    CAPTURE(name);
    auto mesh = NeoN::createSingleCellMesh(exec);
    fv::VolumeField<V> phi(exec, "U", mesh, fv::createCalculatedBCs<fv::VolumeBoundary<V>>(mesh));
    D p(2, 0);
    const V expected(p * p, 2 * p * p, 3 * p * p);
    NeoN::fill(phi.internalVector(), expected);
    auto system = NeoN::la::createEmptyLinearSystem<D, V>(mesh);
    NeoN::fill(system.matrix().values(), 2 * p);
    const V correction(p * scalar(0.1), p * scalar(0.2), p * scalar(0.3));
    NeoN::fill(system.ensureDiagCmpt(), correction);
    NeoN::fill(system.rhs(), (V(2 * p) - correction) * expected);
    REQUIRE(NeoN::dsl::residualReport(system, phi.internalVector()).converged(1e-12, 1e-12));
    NeoN::dsl::applyMatrixRelaxation(system, phi, scalar(0.4));
    NeoN::la::Solver solver(
        exec,
        NeoN::Dictionary {
            {"solver", std::string("Ginkgo")},
            {"type", std::string("solver::Cg")},
            {"criteria",
             NeoN::Dictionary {{"iteration", 30}, {"relative_residual_norm", scalar(1e-13)}}}
        }
    );
    solver.solve(system, phi.internalVector());
    REQUIRE(NeoN::dsl::residualReport(system, phi.internalVector()).converged(1e-10, 1e-10));
    auto host = phi.internalVector().copyToHost();
    for (size_t c = 0; c < 3; ++c)
    {
        near(host.view()[0][c].value(), expected[c].value());
        near(host.view()[0][c].deriv(0), expected[c].deriv(0));
    }
}

namespace
{
template<typename C>
NeoN::Vector<C> temporalFlux(const NeoN::Executor& exec, C p, bool bdf2)
{
    auto mesh = NeoN::create1DUniformMesh(exec, 6);
    NeoN::Database db;
    auto& fields = fv::VectorCollection::instance(db, "temporal");
    using W = NeoN::Vec3T<C>;
    auto& u = fields.template registerVector<fv::VolumeField<W>>(
        CreateVolumeVector<W> {.name = "U", .mesh = mesh, .value = W(C(0)), .timeIndex = 1}
    );
    auto& flux = fields.template registerVector<fv::SurfaceField<C>>(
        CreateSurfaceVector<C> {.name = "flux", .mesh = mesh, .value = C(0), .timeIndex = 1}
    );
    NeoN::fill(fv::oldTime(u).internalVector(), W(p, 2 * p, -p));
    NeoN::fill(fv::oldTime(flux).internalVector(), p * p);
    NeoN::fill(fv::oldTime(flux).boundaryData().value(), p * p);
    if (bdf2)
    {
        NeoN::fill(fv::oldTime(fv::oldTime(u)).internalVector(), W(p * scalar(0.4)));
        NeoN::fill(fv::oldTime(fv::oldTime(flux)).internalVector(), p * p * scalar(0.6));
    }
    return fv::ddtFluxCorr(u, flux, scalar(0.25), bdf2 ? fv::DdtScheme::BDF2 : fv::DdtScheme::BDF1)
        .internalVector()
        .copyToHost();
}
}
TEST_CASE("Temporal flux corrections preserve dual histories and limiter derivatives", "[ad]")
{
    auto [name, exec] = GENERATE(allAvailableExecutor());
    bool bdf2 = GENERATE(false, true);
    CAPTURE(name, bdf2);
    scalar p = scalar(1.37), h = scalar(1e-5);
    auto active = temporalFlux(exec, D(p, 0), bdf2), primal = temporalFlux(exec, D(p), bdf2);
    auto plus = temporalFlux(exec, p + h, bdf2), minus = temporalFlux(exec, p - h, bdf2);
    for (NeoN::localIdx i = 0; i < active.size(); ++i)
    {
        near(active.view()[i].value(), primal.view()[i].value());
        near(active.view()[i].deriv(0), (plus.view()[i] - minus.view()[i]) / (2 * h));
    }
}

TEST_CASE(
    "Temporal DSL coefficients preserve existing explicit behavior and implicit scaling", "[ad]"
)
{
    auto [name, exec] = GENERATE(allAvailableExecutor());
    CAPTURE(name);
    auto mesh = NeoN::createSingleCellMesh(exec);
    NeoN::Database db;
    auto& fields = fv::VectorCollection::instance(db, "timeCoefficient");
    D p(scalar(1.3), 0);
    auto& u = fields.registerVector<fv::VolumeField<D>>(
        CreateVolumeVector<D> {.name = "u", .mesh = mesh, .value = p, .timeIndex = 1}
    );
    NeoN::fill(fv::oldTime(u).internalVector(), p * p);
    NeoN::Vector<D> explicitResult(exec, 1, D(0));
    auto explicitTerm = D(4, 0) * NeoN::dsl::exp::ddt(u);
    explicitTerm.explicitOperation(explicitResult, 0, scalar(0.25));
    const auto volume = mesh.cellVolumes().copyToHost();
    auto host = explicitResult.copyToHost();
    near(host.view()[0].value(), (p.value() - p.value() * p.value()) * 4 * volume.view()[0]);
    near(host.view()[0].deriv(0), (1 - 2 * p.value()) * 4 * volume.view()[0]);
    auto ls = NeoN::la::createEmptyLinearSystem<D>(mesh);
    auto implicitTerm = p * NeoN::dsl::imp::ddt(u);
    implicitTerm.implicitOperation(ls, 0, scalar(0.25));
    const auto a = ls.matrix().values().copyToHost(), b = ls.rhs().copyToHost();
    near(a.view()[0].value(), p.value() * 4 * volume.view()[0]);
    near(a.view()[0].deriv(0), 4 * volume.view()[0]);
    near(b.view()[0].deriv(0), 3 * p.value() * p.value() * 4 * volume.view()[0]);
}

TEST_CASE("Inlet outlet uses active flux primals and retains selected field tangents", "[ad]")
{
    auto [name, exec] = GENERATE(allAvailableExecutor());
    CAPTURE(name);
    auto mesh = NeoN::create1DUniformMesh(exec, 3);
    D inlet(4, 0), interior(2, 0);
    inlet.deriv(0) = 7;
    std::vector<fv::VolumeBoundary<D>> bcs;
    for (NeoN::localIdx patch = 0; patch < mesh.nBoundaries(); ++patch)
    {
        bcs.emplace_back(
            mesh,
            NeoN::Dictionary {{"type", std::string("inletOutlet")}, {"inletValue", inlet}},
            patch
        );
    }
    fv::VolumeField<D> field(exec, "u", mesh, bcs);
    fv::SurfaceField<D> flux(
        exec, "phi", mesh, fv::createCalculatedBCs<fv::SurfaceBoundary<D>>(mesh)
    );
    NeoN::fill(field.internalVector(), interior);
    fv::BoundaryContext context;
    context.insert("phi", flux);
    for (const scalar sign : {scalar(-1), scalar(1), scalar(0)})
    {
        NeoN::fill(flux.boundaryData().value(), D(sign, 0));
        field.correctBoundaryConditions(context);
        const auto boundary = field.boundaryData().value().copyToHost();
        const D expected = sign < 0 ? inlet : interior;
        for (NeoN::localIdx face = 0; face < mesh.nBoundaryFaces(); ++face)
        {
            near(boundary.view()[face].value(), expected.value());
            near(boundary.view()[face].deriv(0), expected.deriv(0));
        }
    }
}


TEST_CASE("Residual reports validate every tangent even before primal convergence", "[ad]")
{
    const scalar invalid = GENERATE(
        std::numeric_limits<scalar>::quiet_NaN(),
        std::numeric_limits<scalar>::infinity(),
        scalar(-1)
    );
    NeoN::dsl::ResidualReport report {std::vector<scalar>(D::nDeriv + 1, scalar(0))};
    report.relativeNorms[0] = scalar(1);
    report.relativeNorms.back() = invalid;
    REQUIRE_THROWS_AS(report.converged(scalar(0.1), scalar(0.1)), NeoN::NeoNException);
    report.relativeNorms.back() = scalar(0);
    REQUIRE_FALSE(report.converged(scalar(0.1), scalar(0.1)));
}
