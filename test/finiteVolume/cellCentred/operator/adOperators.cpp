// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"
#include "NeoN/ad/tensor.hpp"
#include "NeoN/ad/symmTensor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace
{
namespace fvcc = NeoN::finiteVolume::cellCentred;
using NeoN::scalar;
using D = NeoN::ad::Scalar;
using V = NeoN::ad::Vec3;

void close(scalar actual, scalar expected)
{
    const scalar tolerance = scalar(100) * std::sqrt(std::numeric_limits<scalar>::epsilon());
    REQUIRE(std::isfinite(actual));
    REQUIRE(std::abs(actual - expected) <= tolerance * std::max(scalar(1), std::abs(expected)));
}

template<typename T>
void compare(const T& active, const NeoN::Vec3& passive, const NeoN::Vec3& tangent)
{
    for (size_t c = 0; c < 3; ++c)
    {
        close(active[c].value(), passive[c]);
        close(active[c].deriv(0), tangent[c]);
        for (int slot = 1; slot < D::nDeriv; ++slot) close(active[c].deriv(slot), 0);
    }
}

void compare(const D& active, scalar passive, scalar tangent)
{
    close(active.value(), passive);
    close(active.deriv(0), tangent);
    for (int slot = 1; slot < D::nDeriv; ++slot) close(active.deriv(slot), 0);
}

template<typename T>
T profile(NeoN::ScalarComponentType<T> p, scalar x)
{
    const auto base = p * p * x * x + scalar(2) * p * x + scalar(1);
    if constexpr (NeoN::detail::isVec3T<T>) return T(base, scalar(2) * base, -base);
    else return base;
}

template<typename T>
NeoN::Vector<T> spatial(const NeoN::Executor& exec, NeoN::ScalarComponentType<T> p,
                        const std::string& operation, const std::string& scheme, bool cellBased)
{
    constexpr NeoN::localIdx n = 8;
    auto mesh = NeoN::create1DUniformMesh(exec, n);
    std::vector<fvcc::VolumeBoundary<T>> bcs {
        {mesh, NeoN::Dictionary {{"type", std::string("fixedValue")}, {"fixedValue", profile<T>(p, 0)}}, 0},
        {mesh, NeoN::Dictionary {{"type", std::string("fixedValue")}, {"fixedValue", profile<T>(p, 1)}}, 1}
    };
    fvcc::VolumeField<T> phi(exec, "phi", mesh, bcs);
    auto values = phi.internalVector().view();
    NeoN::parallelFor(exec, {0, n}, NEON_LAMBDA(const NeoN::localIdx i) {
        values[i] = profile<T>(p, (scalar(i) + scalar(0.5)) / n);
    });
    phi.correctBoundaryConditions();
    NeoN::Vector<T> result(exec, n, NeoN::zero<T>());
    if (operation == "source")
    {
        using C = NeoN::ScalarComponentType<T>;
        fvcc::VolumeField<C> coeff(exec, "coeff", mesh, fvcc::createCalculatedBCs<fvcc::VolumeBoundary<C>>(mesh));
        NeoN::fill(coeff.internalVector(), p + scalar(3));
        NeoN::dsl::exp::source(coeff, phi).explicitOperation(result);
    }
    else if (operation == "surfaceIntegrate")
    {
        fvcc::SurfaceField<T> flux(exec, "flux", mesh, fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<T>>(mesh));
        NeoN::fill(flux.internalVector(), profile<T>(p, scalar(0.4)));
        NeoN::fill(flux.boundaryData().value(), profile<T>(p, scalar(0.2)));
        NeoN::dsl::exp::div(flux).explicitOperation(result);
    }
    else if (operation == "snGrad")
    {
        fvcc::SurfaceField<T> out(exec, "snGrad", mesh, fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<T>>(mesh));
        fvcc::FaceNormalGradient<T> snGrad(exec, mesh, NeoN::TokenList {scheme});
        snGrad.faceNormalGrad(phi, out);
        return out.internalVector().copyToHost();
    }
    else
    {
        fvcc::SurfaceField<scalar> flux(exec, "flux", mesh, fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh));
        // Non-uniform flux also exercises the bounded continuity correction.
        auto f = flux.internalVector().view();
        NeoN::parallelFor(exec, {0, flux.size()}, NEON_LAMBDA(const NeoN::localIdx i) {
            f[i] = scalar(1) + scalar(i) / n;
        });
        NeoN::fill(flux.boundaryData().value(), scalar(1));
        NeoN::Input input = scheme == "bounded"
            ? NeoN::TokenList {std::string("bounded"), std::string("Gauss"), std::string("upwind")}
            : NeoN::TokenList {std::string("Gauss"), scheme};
        auto div = NeoN::dsl::exp::div(flux, phi);
        div.read(input);
        div.explicitOperation(result);
        if (operation == "implicitDiv")
        {
            using C = NeoN::ScalarComponentType<T>;
            std::shared_ptr<NeoN::la::MeshIterationStrategy> iterator = std::make_shared<NeoN::la::FaceBasedIterator>();
            if (cellBased) iterator = std::make_shared<NeoN::la::CellBasedIterator>();
            auto system = NeoN::la::createEmptyLinearSystem<C, T>(mesh, iterator);
            auto implicit = NeoN::dsl::imp::div(flux, phi);
            implicit.read(input);
            implicit.implicitOperation(system);
            NeoN::la::computeResidual(system.matrix(), system.rhs(), phi.internalVector(), result);
        }
    }
    return result.copyToHost();
}

template<typename Active, typename Passive>
void checkSpatial(const NeoN::Executor& exec, const std::string& operation,
                  const std::string& scheme, bool cellBased)
{
    const scalar p = scalar(1.3);
    const scalar h = std::cbrt(std::numeric_limits<scalar>::epsilon());
    const auto active = spatial<Active>(exec, D(p, 0), operation, scheme, cellBased);
    const auto passive = spatial<Passive>(exec, p, operation, scheme, cellBased);
    const auto plus = spatial<Passive>(exec, p + h, operation, scheme, cellBased);
    const auto minus = spatial<Passive>(exec, p - h, operation, scheme, cellBased);
    for (NeoN::localIdx i = 0; i < active.size(); ++i)
        compare(active.view()[i], passive.view()[i], (plus.view()[i] - minus.view()[i]) / (2 * h));
}
} // namespace

TEST_CASE("Active transport and integration match passive finite differences", "[ad]")
{
    const auto [execName, exec] = GENERATE(allAvailableExecutor());
    const auto operation = GENERATE(std::string("source"), std::string("surfaceIntegrate"),
                                    std::string("div"), std::string("implicitDiv"), std::string("snGrad"));
    const auto scheme = GENERATE(std::string("linear"), std::string("upwind"),
                                std::string("linearUpwind"), std::string("bounded"));
    const bool cellBased = GENERATE(false, true);
    CAPTURE(execName, operation, scheme, cellBased);
    if (operation == "snGrad")
    {
        checkSpatial<D, scalar>(exec, operation, "corrected", cellBased);
        checkSpatial<V, NeoN::Vec3>(exec, operation, "corrected", cellBased);
    }
    else
    {
        checkSpatial<D, scalar>(exec, operation, scheme, cellBased);
        checkSpatial<V, NeoN::Vec3>(exec, operation, scheme, cellBased);
    }
}

TEST_CASE("Active scalar and vector Gauss gradients differentiate a linear field", "[ad]")
{
    const auto [execName, exec] = GENERATE(allAvailableExecutor());
    CAPTURE(execName);
    auto mesh = NeoN::create1DUniformMesh(exec, 8);
    const D p(scalar(1.7), 0);
    auto makeBCs = [&]<typename T>() {
        std::vector<fvcc::VolumeBoundary<T>> bcs;
        for (NeoN::localIdx patch = 0; patch < 2; ++patch)
            bcs.emplace_back(mesh, NeoN::Dictionary {{"type", std::string("fixedValue")},
                {"fixedValue", T(p * scalar(patch))}}, patch);
        return bcs;
    };
    fvcc::VolumeField<D> phi(exec, "phi", mesh, makeBCs.template operator()<D>());
    fvcc::VolumeField<V> u(exec, "U", mesh, makeBCs.template operator()<V>());
    auto a = phi.internalVector().view();
    auto b = u.internalVector().view();
    NeoN::parallelFor(exec, {0, mesh.nCells()}, NEON_LAMBDA(const NeoN::localIdx i) {
        a[i] = p * (scalar(i) + scalar(0.5)) / 8;
        b[i] = V(a[i]);
    });
    phi.correctBoundaryConditions();
    u.correctBoundaryConditions();
    auto op = NeoN::dsl::exp::grad(phi);
    op.read(NeoN::TokenList {std::string("Gauss"), std::string("linear")});
    NeoN::Vector<V> grad(exec, mesh.nCells(), V(D(0)));
    op.explicitOperation(grad);
    fvcc::GaussGreenGradT<D> gradient(exec, mesh);
    auto tensor = gradient.gradTensor(u).internalVector().copyToHost();
    auto host = grad.copyToHost();
    for (NeoN::localIdx i = 0; i < mesh.nCells(); ++i)
    {
        compare(host.view()[i], NeoN::Vec3(p.value(), 0, 0), NeoN::Vec3(1, 0, 0));
        for (size_t row = 0; row < 3; ++row)
            for (size_t col = 0; col < 3; ++col)
                compare(tensor.view()[i](row, col), col == 0 ? p.value() : 0, col == 0 ? 1 : 0);
    }
}

namespace
{
template<typename T>
struct TimeField
{
    const NeoN::UnstructuredMesh& mesh;
    NeoN::Document operator()(NeoN::Database& db)
    {
        NeoN::Field<T> storage(mesh.exec(), NeoN::Vector<T>(mesh.exec(), mesh.nCells()),
            mesh.boundaryMesh().offset());
        fvcc::VolumeField<T> phi(mesh.exec(), "phi", mesh, storage,
            fvcc::createCalculatedBCs<fvcc::VolumeBoundary<T>>(mesh), db, "", "");
        return NeoN::Document({{"name", phi.name}, {"timeIndex", std::int64_t(1)},
            {"iterationIndex", std::int64_t(0)}, {"subCycleIndex", std::int64_t(0)},
            {"field", phi}}, fvcc::validateVectorDoc);
    }
};
}

TEMPLATE_TEST_CASE("Active implicit BDF and source solve a manufactured transient problem",
                   "[ad]", D, V)
{
    using T = TestType;
    const auto [execName, exec] = GENERATE(allAvailableExecutor());
    const auto scheme = GENERATE(std::string("BDF1"), std::string("BDF2"));
    const bool startup = GENERATE(false, true);
    CAPTURE(execName, scheme, startup);
    auto mesh = NeoN::createSingleCellMesh(exec);
    NeoN::Database db;
    auto& collection = fvcc::VectorCollection::instance(db, "adTimeFields");
    auto& phi = collection.template registerVector<fvcc::VolumeField<T>>(TimeField<T> {mesh});
    const D p(scalar(1.3), 0);
    NeoN::fill(fvcc::oldTime(phi).internalVector(), T(p * p));
    if (!startup) NeoN::fill(fvcc::oldTime(fvcc::oldTime(phi)).internalVector(), T(p * p * p));
    fvcc::VolumeField<D> coeff(exec, "coeff", mesh, fvcc::createCalculatedBCs<fvcc::VolumeBoundary<D>>(mesh));
    NeoN::fill(coeff.internalVector(), p);
    auto equation = NeoN::dsl::imp::ddt(phi) + NeoN::dsl::imp::source(coeff, phi);
    equation.read(NeoN::Dictionary {{"ddtSchemes", NeoN::Dictionary {{"ddt(phi)", scheme}}}});
    using C = NeoN::ScalarComponentType<T>;
    auto system = NeoN::la::createEmptyLinearSystem<C, T>(mesh);
    const scalar dt = scalar(0.25);
    equation.assemble(scalar(1), dt, system);
    NeoN::la::Solver solver(exec, NeoN::Dictionary {
        {"solver", std::string("Ginkgo")}, {"type", std::string("solver::Cg")},
        {"criteria", NeoN::Dictionary {{"iteration", 100},
            {"relative_residual_norm", scalar(100) * std::numeric_limits<scalar>::epsilon()}}}
    });
    NeoN::fill(phi.internalVector(), NeoN::zero<T>());
    solver.solve(system, phi.internalVector());
    auto host = phi.internalVector().copyToHost();
    const scalar v = p.value();
    const bool bdf2 = scheme == "BDF2" && !startup;
    const scalar numerator = bdf2 ? 2 * v * v - scalar(0.5) * v * v * v : v * v;
    const scalar numeratorDerivative = bdf2 ? 4 * v - scalar(1.5) * v * v : 2 * v;
    const scalar denominator = (bdf2 ? scalar(1.5) : scalar(1)) + dt * v;
    const scalar expected = numerator / denominator;
    const scalar tangent = (numeratorDerivative * denominator - dt * numerator) / (denominator * denominator);
    if constexpr (NeoN::detail::isVec3T<T>)
        compare(host.view()[0], NeoN::Vec3(expected), NeoN::Vec3(tangent));
    else compare(host.view()[0], expected, tangent);

    // Check the runtime registration and old-time propagation of the existing explicit integrator.
    const NeoN::Dictionary integration {{"type", std::string("forwardEuler")}};
    const NeoN::Dictionary solution;
    NeoN::timeIntegration::TimeIntegration<fvcc::VolumeField<T>> integrator(integration, solution);
    REQUIRE(integrator.explicitIntegration());
    NeoN::fill(phi.internalVector(), T(p));
    NeoN::dsl::Expression<T> explicitEquation(NeoN::dsl::exp::source(phi));
    integrator.solve(explicitEquation, phi, scalar(1), dt);
    host = phi.internalVector().copyToHost();
    if constexpr (NeoN::detail::isVec3T<T>)
        compare(host.view()[0], NeoN::Vec3(v * v - dt * v), NeoN::Vec3(2 * v - dt));
    else compare(host.view()[0], v * v - dt * v, 2 * v - dt);
}

TEST_CASE("Active tensor containers preserve stress derivatives", "[ad]")
{
    const auto [execName, exec] = GENERATE(allAvailableExecutor());
    CAPTURE(execName);
    const NeoN::Tensor passive(2, 3, 1, -1, 4, 2, 5, 1, 6);
    const D p(scalar(1.2), 0);
    const auto tensor = p * passive;
    const auto stress = NeoN::devTwoSymm(tensor);
    const auto passiveStress = NeoN::devTwoSymm(passive);
    NeoN::Vector<NeoN::ad::Tensor> full(exec, 3, tensor);
    NeoN::Vector<NeoN::ad::SymmTensor> symmetric(exec, 3, stress);
    auto fullResult = (full + full) * scalar(0.5);
    auto stressResult = NeoN::take((symmetric + symmetric) * scalar(0.5), {0, 2});
    const auto fullHost = fullResult.copyToHost();
    const auto host = stressResult.copyToHost();
    for (NeoN::localIdx i = 0; i < host.size(); ++i)
        for (size_t row = 0; row < 3; ++row)
            for (size_t col = 0; col < 3; ++col)
            {
                compare(host.view()[i](row, col), p.value() * passiveStress(row, col), passiveStress(row, col));
                compare(fullHost.view()[i](row, col), p.value() * passive(row, col), passive(row, col));
            }
    const auto contracted = tensor & NeoN::Vec3(1, 2, 3);
    compare(contracted, p.value() * (passive & NeoN::Vec3(1, 2, 3)), passive & NeoN::Vec3(1, 2, 3));
    const auto norm = NeoN::mag(stress);
    compare(norm, p.value() * NeoN::mag(passiveStress), NeoN::mag(passiveStress));
}

TEST_CASE("Existing array and segmented containers preserve active components", "[ad]")
{
    const auto [execName, exec] = GENERATE(allAvailableExecutor());
    CAPTURE(execName);
    const D p(scalar(2), 0);
    NeoN::Array<D> array(exec, 4, p * p);
    auto a = array.copyToHost();
    for (NeoN::localIdx i = 0; i < a.size(); ++i) compare(a.view()[i], 4, 4);

    NeoN::Vector<NeoN::localIdx> lengths(exec, std::vector<NeoN::localIdx> {1, 3});
    NeoN::SegmentedVector<V, NeoN::localIdx> segmented(lengths);
    auto data = segmented.view();
    NeoN::parallelFor(exec, {0, 4}, NEON_LAMBDA(const NeoN::localIdx i) {
        data.values[i] = V(p, p * p, p * p * p);
    });
    auto host = segmented.copyToHost();
    REQUIRE(host.numSegments() == 2);
    REQUIRE(host.view().view(1).size() == 3);
    for (NeoN::localIdx i = 0; i < host.size(); ++i)
        compare(host.view().values[i], NeoN::Vec3(2, 4, 8), NeoN::Vec3(1, 4, 12));
    auto packed = NeoN::la::unpackVecValues(segmented.values());
    NeoN::Vector<V> repacked(exec, 4);
    NeoN::la::packVecValues(packed, repacked);
    auto repackedHost = repacked.copyToHost();
    for (NeoN::localIdx i = 0; i < repackedHost.size(); ++i)
        compare(repackedHost.view()[i], NeoN::Vec3(2, 4, 8), NeoN::Vec3(1, 4, 12));
}

TEMPLATE_TEST_CASE("Active reference constraints preserve matrix and prescribed derivatives", "[ad]", D, V)
{
    using T = TestType;
    const auto [execName, exec] = GENERATE(allAvailableExecutor());
    CAPTURE(execName);
    auto mesh = NeoN::createSingleCellMesh(exec);
    auto system = NeoN::la::createEmptyLinearSystem<D, T>(mesh);
    const D p(scalar(1.2), 0);
    NeoN::fill(system.matrix().values(), 2 * p);
    NeoN::fill(system.rhs(), T(p * p));
    NeoN::dsl::Expression<T> expression(exec);
    NeoN::dsl::SetReference<T> reference(0, T(p * p * p));
    expression.assemble(scalar(0), scalar(1), system, {&reference});
    const auto matrix = system.matrix().values().copyToHost();
    const auto rhs = system.rhs().copyToHost();
    compare(matrix.view()[0], 4 * p.value(), 4);
    const scalar v = p.value();
    const scalar expected = v * v + 2 * v * v * v * v;
    const scalar tangent = 2 * v + 8 * v * v * v;
    if constexpr (NeoN::detail::isVec3T<T>)
        compare(rhs.view()[0], NeoN::Vec3(expected), NeoN::Vec3(tangent));
    else
    {
        compare(rhs.view()[0], expected, tangent);
        NeoN::Vector<scalar> mask(exec, 1, scalar(1));
        NeoN::Vector<D> prescribed(exec, 1, p * p);
        NeoN::dsl::FixedValueConstraints<D> fixed(mask.view(), prescribed.view(), 1);
        expression.assemble(scalar(0), scalar(1), system, {&fixed});
        auto constrained = system.rhs().copyToHost();
        compare(constrained.view()[0], 4 * v * v * v, 12 * v * v);
    }
}
