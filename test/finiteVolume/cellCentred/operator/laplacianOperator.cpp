// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"


using NeoN::finiteVolume::cellCentred::SurfaceInterpolation;
using NeoN::finiteVolume::cellCentred::VolumeField;
using NeoN::finiteVolume::cellCentred::SurfaceField;

namespace NeoN
{

template<typename T>
using I = std::initializer_list<T>;

TEMPLATE_TEST_CASE("laplacianOperator fixedValue", "[template]", scalar, Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const NeoN::localIdx nCells = 10;
    auto mesh = create1DUniformMesh(exec, nCells);

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    fill(gamma.internalVector(), 2.0);
    fill(gamma.boundaryData().value(), 2.0);

    auto [boundaryType, firstValue, lastValue] = GENERATE(
        std::tuple<std::string, scalar, scalar> {"fixedValue", 0.5, 10.5},
        std::tuple<std::string, scalar, scalar> {"fixedGradient", -10.0, 10}
    );

    SECTION(boundaryType)
    {
        std::vector<fvcc::VolumeBoundary<TestType>> bcs;
        bcs.push_back(fvcc::VolumeBoundary<TestType>(
            mesh,
            Dictionary(
                {{"type", std::string(boundaryType)}, {boundaryType, firstValue * one<TestType>()}}
            ),
            0
        ));
        bcs.push_back(fvcc::VolumeBoundary<TestType>(
            mesh,
            Dictionary(
                {{"type", std::string(boundaryType)}, {boundaryType, lastValue * one<TestType>()}}
            ),
            1
        ));

        auto phi = fvcc::VolumeField<TestType>(exec, "phi", mesh, bcs);
        parallelFor(
            phi.internalVector(),
            NEON_LAMBDA(const localIdx i) { return scalar(i + 1) * one<TestType>(); }
        );
        phi.correctBoundaryConditions();

        Input input =
            TokenList({std::string("Gauss"), std::string("linear"), std::string("uncorrected")});

        SECTION("Construct from Token" + execName)
        {
            fvcc::LaplacianOperator<TestType> lapOp(
                dsl::Operator::Type::Implicit, gamma, phi, input
            );
        }

        SECTION("explicit laplacian operator for constant field on " + execName)
        {
            dsl::SpatialOperator lapOp = dsl::exp::laplacian(gamma, phi);
            lapOp.read(input);
            Vector<TestType> source(exec, nCells, zero<TestType>());
            lapOp.explicitOperation(source);
            auto sourceHost = source.copyToHost();
            auto sourceV = sourceHost.view();
            for (NeoN::localIdx i = 0; i < nCells; i++)
            {
                // the laplacian of a linear function is 0
                REQUIRE(mag(sourceV[i]) == Catch::Approx(0.0).margin(1e-8));
            }
        }

        auto ls = NeoN::la::createEmptyLinearSystem<TestType>(mesh);

        SECTION("implicit laplacian operator of constant field on " + execName)
        {
            dsl::SpatialOperator lapOp = dsl::imp::laplacian(gamma, phi);
            lapOp.read(input);
            // currently only defined for scalar types
            if constexpr (std::is_same_v<TestType, scalar>)
            {
                lapOp.implicitOperation(ls);
                auto res = Vector<scalar>(phi.internalVector());
                fill(res, 1.0);

                computeResidual(ls.matrix(), ls.rhs(), phi.internalVector(), res);

                auto resHost = res.copyToHost();
                auto resV = resHost.view();
                for (localIdx celli = 0; celli < resV.size(); celli++)
                {
                    // the laplacian of a linear function is 0
                    REQUIRE(resV[celli] == Catch::Approx(0.0).margin(1e-8));
                }
            }
        }

        SECTION("implicit laplacian operator scale" + execName)
        {
            if constexpr (std::is_same_v<TestType, scalar>)
            {
                ls.reset();
                dsl::SpatialOperator lapOp = dsl::imp::laplacian(gamma, phi);
                lapOp.read(input);
                lapOp = dsl::Coeff(-0.5) * lapOp;

                lapOp.implicitOperation(ls);

                auto res = Vector<scalar>(phi.internalVector());
                computeResidual(ls.matrix(), ls.rhs(), phi.internalVector(), res);

                auto resHost = res.copyToHost();
                auto resV = resHost.view();
                for (localIdx celli = 0; celli < resV.size(); celli++)
                {
                    // the laplacian of a linear function is 0
                    REQUIRE(resV[celli] == Catch::Approx(0.0).margin(1e-8));
                }
            }
        }
    }
}

TEMPLATE_TEST_CASE("laplacianOperator boundary contributions are accumulated", "[template]", scalar)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const NeoN::localIdx nCells = 10;
    auto mesh = create1DUniformMesh(exec, nCells);

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    fill(gamma.internalVector(), 1.0);
    fill(gamma.boundaryData().value(), 1.0);

    std::vector<fvcc::VolumeBoundary<TestType>> bcs;
    bcs.push_back(fvcc::VolumeBoundary<TestType>(
        mesh,
        Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", 0.5 * one<TestType>()}}),
        0
    ));
    bcs.push_back(fvcc::VolumeBoundary<TestType>(
        mesh,
        Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", 10.5 * one<TestType>()}}),
        1
    ));

    auto phi = fvcc::VolumeField<TestType>(exec, "phi", mesh, bcs);
    parallelFor(
        phi.internalVector(),
        NEON_LAMBDA(const localIdx i) { return scalar(i + 1) * one<TestType>(); }
    );
    phi.correctBoundaryConditions();

    Input input =
        TokenList({std::string("Gauss"), std::string("linear"), std::string("uncorrected")});

    if constexpr (std::is_same_v<TestType, scalar>)
    {
        SECTION("bValues and bRhs accumulate on repeated calls on " + execName)
        {
            auto ls = la::createEmptyLinearSystem<TestType>(mesh);
            dsl::SpatialOperator lapOp = dsl::imp::laplacian(gamma, phi);
            lapOp.read(input);

            lapOp.implicitOperation(ls);
            auto bValuesFirst = ls.boundaryMatrix().values().copyToHost();
            auto bRhsFirst = ls.boundaryRhs().copyToHost();

            // second call without reset: bValues and bRhs must accumulate, not overwrite
            lapOp.implicitOperation(ls);
            auto bValuesSecond = ls.boundaryMatrix().values().copyToHost();
            auto bRhsSecond = ls.boundaryRhs().copyToHost();

            auto bValuesFirstV = bValuesFirst.view();
            auto bValuesSecondV = bValuesSecond.view();
            auto bRhsFirstV = bRhsFirst.view();
            auto bRhsSecondV = bRhsSecond.view();

            for (localIdx i = 0; i < bValuesFirstV.size(); i++)
            {
                // fixedValue BC: boundary contribution to diagonal is positive (atomic_sub
                // counterpart stored in bValues with matching sign)
                REQUIRE(bValuesFirstV[i] > 0);
                REQUIRE(bValuesSecondV[i] == Catch::Approx(2.0 * bValuesFirstV[i]).margin(1e-8));
            }
            for (localIdx i = 0; i < bRhsFirstV.size(); i++)
            {
                REQUIRE(bRhsFirstV[i] > 0);
                REQUIRE(bRhsSecondV[i] == Catch::Approx(2.0 * bRhsFirstV[i]).margin(1e-8));
            }
        }

        SECTION("removeBoundaryContributions restores interior-only diagonal on " + execName)
        {
            auto ls = la::createEmptyLinearSystem<TestType>(mesh);
            dsl::SpatialOperator lapOp = dsl::imp::laplacian(gamma, phi);
            lapOp.read(input);
            lapOp.implicitOperation(ls);

            auto lsNoBnd = la::removeBoundaryContributions(ls);
            auto diagHost = lsNoBnd.matrix().diag().copyToHost();
            auto diagV = diagHost.view();

            // interior cells have 2 interior face neighbors; boundary cells have 1.
            // after removing boundary contributions, each cell's diagonal reflects only
            // interior face connections — boundary cells should have exactly half the
            // magnitude of interior cells on a uniform 1D mesh.
            for (localIdx i = 1; i < nCells - 1; i++)
            {
                REQUIRE(diagV[i] == Catch::Approx(diagV[1]).margin(1e-8));
            }
            REQUIRE(diagV[0] == Catch::Approx(0.5 * diagV[1]).margin(1e-8));
            REQUIRE(diagV[nCells - 1] == Catch::Approx(0.5 * diagV[1]).margin(1e-8));
        }
    }
}

TEMPLATE_TEST_CASE(
    "Face based and cellbased iteration give same results", "[template]", NeoN::scalar
)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const localIdx nCells = 10;
    auto mesh = create1DUniformMesh(exec, nCells);

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    fill(gamma.internalVector(), 1.0);
    fill(gamma.boundaryData().value(), 1.0);

    auto volumeBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<TestType>>(mesh);
    fvcc::VolumeField<TestType> phi(exec, "phi", mesh, volumeBCs);
    Catch::randomizeVector(phi);
    phi.correctBoundaryConditions();

    Input input =
        TokenList({std::string("Gauss"), std::string("linear"), std::string("uncorrected")});

    auto lsFaceBased = la::createEmptyLinearSystem<TestType>(mesh);

    auto cellIterator = std::make_shared<la::CellBasedIterator>();
    auto lsCellBased = la::createEmptyLinearSystem<TestType>(mesh, cellIterator);

    dsl::SpatialOperator lapOp = dsl::imp::laplacian(gamma, phi);
    lapOp.read(input);
    lapOp.implicitOperation(lsFaceBased);
    lapOp.implicitOperation(lsCellBased);

    REQUIRE_THAT(
        lsFaceBased.matrix().values(), Equals(lsCellBased.matrix().values(), Approx {1e-12})
    );
}

// Implicit slip/symmetry: the scalar-matrix Vec3 Laplacian assembly must populate the linear
// system's per-component diagonal correction (diagCmpt) with γ|S|·coeff·Δ·|n_c|, accumulated per
// cell, rather than touching the shared scalar diagonal. This is the assembly half of the implicit
// transform-BC path (the solver applies it column-by-column).
TEST_CASE("laplacianOperator implicit transform diagCmpt")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    SECTION("implicit slip diagonal correction on " + execName)
    {
        auto mesh = createSingleCellMesh(exec);

        auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
        fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
        const scalar gammaValue = 2.0;
        fill(gamma.internalVector(), gammaValue);
        fill(gamma.boundaryData().value(), gammaValue);

        std::vector<fvcc::VolumeBoundary<Vec3>> bcs;
        for (NeoN::localIdx patchID = 0; patchID < mesh.nBoundaries(); ++patchID)
        {
            bcs.push_back(fvcc::VolumeBoundary<Vec3>(
                mesh, Dictionary({{"type", std::string("slip")}, {"implicit", true}}), patchID
            ));
        }
        auto phi = VolumeField<Vec3>(exec, "phi", mesh, bcs);
        fill(phi.internalVector(), Vec3(1.0, -1.0, 0.5));
        phi.correctBoundaryConditions();

        const scalar coeff = 1.0;
        // GaussGreenLaplacian's constructor consumes interpolation/gradient tokens directly (the
        // DSL strips the leading "Gauss" operator name first), so pass only those two here.
        Input input = TokenList({std::string("linear"), std::string("uncorrected")});
        auto ls = NeoN::la::createEmptyLinearSystem<scalar, Vec3>(mesh);
        fvcc::GaussGreenLaplacian<Vec3, scalar> lapOp(exec, mesh, input);
        lapOp.laplacian(ls, gamma, phi, dsl::Coeff(coeff));

        // the implicit transform path must have lazily allocated diagCmpt, one Vec3 per cell
        REQUIRE(ls.diagCmpt());
        REQUIRE(ls.diagCmpt()->size() == mesh.nCells());

        auto [diagCmptH, nH, magSfH, deltaH, ownerH] = copyToHosts(
            *ls.diagCmpt(),
            mesh.boundaryMesh().faceUnitNormals(),
            mesh.boundaryMesh().faceAreas(),
            mesh.boundaryMesh().deltaCoeffs(),
            mesh.boundaryMesh().faceOwners()
        );

        // expected: per cell, sum over its boundary faces of γ|S|·coeff·Δ·|n_c|
        std::vector<Vec3> expected(static_cast<size_t>(mesh.nCells()), Vec3(0.0, 0.0, 0.0));
        for (NeoN::localIdx f = 0; f < mesh.nBoundaryFaces(); ++f)
        {
            const auto own = static_cast<size_t>(ownerH.view()[f]);
            const auto n = nH.view()[f];
            const scalar w = gammaValue * magSfH.view()[f] * coeff * deltaH.view()[f];
            expected[own][0] += w * std::abs(n[0]);
            expected[own][1] += w * std::abs(n[1]);
            expected[own][2] += w * std::abs(n[2]);
        }

        auto diagV = diagCmptH.view();
        for (NeoN::localIdx c = 0; c < mesh.nCells(); ++c)
        {
            for (auto d = 0u; d < 3; ++d)
            {
                REQUIRE(diagV[c][d] == Catch::Approx(expected[static_cast<size_t>(c)][d]));
            }
        }
        // no face on this mesh has a z-normal, so the z-component must be exactly zero
        REQUIRE(diagV[0][2] == Catch::Approx(0.0));
    }
}

namespace
{

template<typename PhiType, typename GammaType>
Vector<PhiType> explicitQuadraticLaplacian(
    const Executor& exec, PhiType amplitude, GammaType diffusivity, bool constructWithInput
)
{
    // GeometryScheme releases mesh centres after caching its coefficients.
    auto mesh = create1DUniformMesh(exec, 10);
    fvcc::SurfaceField<GammaType> gamma(
        exec, "gamma", mesh, fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<GammaType>>(mesh)
    );
    auto gammaV = gamma.internalVector().view();
    auto gammaB = gamma.boundaryData().value().view();
    const auto faceCenters = mesh.faceCenters().view();
    const auto boundaryCenters = mesh.boundaryMesh().faceCenters().view();
    parallelFor(exec, {0, mesh.nInternalFaces()}, NEON_LAMBDA(const localIdx i) {
        gammaV[i] = diffusivity * (1.0 + faceCenters[i][0]);
    });
    parallelFor(exec, {0, mesh.nBoundaryFaces()}, NEON_LAMBDA(const localIdx i) {
        gammaB[i] = diffusivity * (1.0 + boundaryCenters[i][0]);
    });

    std::vector<fvcc::VolumeBoundary<PhiType>> bcs;
    bcs.emplace_back(
        mesh, Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", PhiType(0)}}), 0
    );
    bcs.emplace_back(
        mesh, Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", amplitude}}), 1
    );
    fvcc::VolumeField<PhiType> phi(exec, "phi", mesh, bcs);
    auto phiV = phi.internalVector().view();
    const auto cellCenters = mesh.cellCenters().view();
    parallelFor(exec, {0, mesh.nCells()}, NEON_LAMBDA(const localIdx i) {
        const auto x = cellCenters[i][0];
        phiV[i] = amplitude * x * x;
    });
    phi.correctBoundaryConditions();

    Input input = TokenList({std::string("Gauss"), std::string("linear"), std::string("uncorrected")});
    auto lapOp = constructWithInput
                   ? dsl::SpatialOperator<PhiType>(fvcc::LaplacianOperator<PhiType, GammaType>(
                         dsl::Operator::Type::Explicit, gamma, phi, input
                     ))
                   : dsl::exp::laplacian(gamma, phi);
    if (!constructWithInput) lapOp.read(input);
    // Scaling copies the operator and exercises clone() with the full type tuple.
    auto scaled = scalar(-0.5) * lapOp;
    Vector<PhiType> source(exec, mesh.nCells(), PhiType(1));
    scaled.explicitOperation(source);
    scaled.explicitOperation(source);
    return source.copyToHost();
}

} // namespace

TEST_CASE("explicit Laplacian differentiates phi and gamma", "[AD][laplacian]")
{
    using D = ad::Scalar;
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const bool constructWithInput = GENERATE(false, true);
    INFO(execName);
    constexpr localIdx nCells = 10;
    constexpr scalar amplitude = 3.0;
    constexpr scalar diffusivity = 2.0;
    constexpr scalar step = 1e-5;

    ad::DesignVariables<scalar, D::nDeriv> variables;
    D activeAmplitude(amplitude);
    D activeDiffusivity(diffusivity);
    for (int slot = 0; slot < D::nDeriv; ++slot)
    {
        auto alpha = variables.declare("alpha" + std::to_string(slot), 0.0);
        activeAmplitude += scalar(slot + 1) * alpha;
        activeDiffusivity += scalar(0.25 * (slot + 1)) * alpha;
    }
    REQUIRE(variables.size() == D::nDeriv);

    auto active = explicitQuadraticLaplacian(
        exec, activeAmplitude, activeDiffusivity, constructWithInput
    );
    auto passiveGamma = explicitQuadraticLaplacian(
        exec, activeAmplitude, diffusivity, constructWithInput
    );
    auto primal = explicitQuadraticLaplacian(exec, amplitude, diffusivity, constructWithInput);
    for (localIdx i = 0; i < nCells; ++i)
    {
        REQUIRE(active.view()[i].value() == Catch::Approx(primal.view()[i]).margin(1e-9));
        REQUIRE(passiveGamma.view()[i].value() == Catch::Approx(primal.view()[i]).margin(1e-9));
        // Away from the half-cell boundary stencil, div((1+x) grad(x*x)) = 2+4*x.
        if (i > 0 && i + 1 < nCells)
        {
            const scalar x = (scalar(i) + 0.5) / scalar(nCells);
            REQUIRE(active.view()[i].value() == Catch::Approx(
                1 - amplitude * diffusivity * (2 + 4 * x)
            ));
        }
    }

    // Exercise every configured slot, including directions beyond the original two.
    for (int slot = 0; slot < D::nDeriv; ++slot)
    {
        INFO("derivative slot " << slot);
        const scalar dAmplitude = activeAmplitude.deriv(slot);
        const scalar dDiffusivity = activeDiffusivity.deriv(slot);
        auto plus = explicitQuadraticLaplacian(
            exec, amplitude + step * dAmplitude, diffusivity + step * dDiffusivity,
            constructWithInput
        );
        auto minus = explicitQuadraticLaplacian(
            exec, amplitude - step * dAmplitude, diffusivity - step * dDiffusivity,
            constructWithInput
        );
        auto phiPlus = explicitQuadraticLaplacian(
            exec, amplitude + step * dAmplitude, diffusivity, constructWithInput
        );
        auto phiMinus = explicitQuadraticLaplacian(
            exec, amplitude - step * dAmplitude, diffusivity, constructWithInput
        );
        for (localIdx i = 0; i < nCells; ++i)
        {
            REQUIRE(variables.gradient(active.view()[i], slot) == Catch::Approx(
                (plus.view()[i] - minus.view()[i]) / (2 * step)
            ).margin(1e-6));
            REQUIRE(variables.gradient(passiveGamma.view()[i], slot) == Catch::Approx(
                (phiPlus.view()[i] - phiMinus.view()[i]) / (2 * step)
            ).margin(1e-6));
        }
    }
}

namespace
{

template<typename T>
auto implicitDiffusionSystem(
    const Executor& exec, T diffusivity, T left, T right,
    bool constructWithInput, bool cellBased
)
{
    auto mesh = create1DUniformMesh(exec, 10);
    fvcc::SurfaceField<T> gamma(
        exec, "gamma", mesh, fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<T>>(mesh)
    );
    fill(gamma.internalVector(), diffusivity);
    fill(gamma.boundaryData().value(), diffusivity);
    std::vector<fvcc::VolumeBoundary<T>> bcs {
        {mesh, Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", left}}), 0},
        {mesh, Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", right}}), 1}
    };
    fvcc::VolumeField<T> phi(exec, "phi", mesh, bcs);
    fill(phi.internalVector(), T(0));
    phi.correctBoundaryConditions();
    Input input = TokenList({std::string("Gauss"), std::string("linear"), std::string("uncorrected")});
    auto lap = constructWithInput
                 ? dsl::SpatialOperator<T>(fvcc::LaplacianOperator<T, T>(
                       dsl::Operator::Type::Implicit, gamma, phi, input
                   ))
                 : dsl::imp::laplacian(gamma, phi);
    if (!constructWithInput) lap.read(input);
    std::shared_ptr<la::MeshIterationStrategy> strategy = std::make_shared<la::FaceBasedIterator>();
    if (cellBased) strategy = std::make_shared<la::CellBasedIterator>();
    auto system = la::createEmptyLinearSystem<T>(mesh, strategy);
    auto scaled = scalar(-1) * lap;
    scaled.implicitOperation(system);
    return system.copyToHost();
}

} // namespace

TEST_CASE("implicit Laplacian assembles dual matrix and RHS", "[AD][laplacian]")
{
    using D = ad::Scalar;
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const bool constructWithInput = GENERATE(false, true);
    const bool cellBased = GENERATE(false, true);
    INFO(execName);
    INFO("constructor input: " << constructWithInput << ", cell-based: " << cellBased);
    D nu(2), left(1), right(3);
    for (int slot = 0; slot < D::nDeriv; ++slot)
    {
        nu.deriv(slot) = scalar(0.25) * (slot + 1);
        left.deriv(slot) = scalar(slot + 1);
        right.deriv(slot) = scalar(-0.5) * (slot + 1);
    }
    auto active = implicitDiffusionSystem(exec, nu, left, right, constructWithInput, cellBased);
    auto primal = implicitDiffusionSystem(
        exec, nu.value(), left.value(), right.value(), constructWithInput, cellBased
    );
    const scalar step = 1e-5;
    for (int slot = 0; slot < D::nDeriv; ++slot)
    {
        INFO("derivative slot " << slot);
        auto plus = implicitDiffusionSystem(
            exec, nu.value() + step * nu.deriv(slot), left.value() + step * left.deriv(slot),
            right.value() + step * right.deriv(slot), constructWithInput, cellBased
        );
        auto minus = implicitDiffusionSystem(
            exec, nu.value() - step * nu.deriv(slot), left.value() - step * left.deriv(slot),
            right.value() - step * right.deriv(slot), constructWithInput, cellBased
        );
        auto check = [&](const Vector<D>& a, const Vector<scalar>& p,
                         const Vector<scalar>& hi, const Vector<scalar>& lo) {
            for (localIdx i = 0; i < a.size(); ++i)
            {
                CHECK(a.view()[i].value() == Catch::Approx(p.view()[i]).margin(1e-9));
                CHECK(a.view()[i].deriv(slot) == Catch::Approx(
                    (hi.view()[i] - lo.view()[i]) / (2 * step)
                ).margin(1e-6));
            }
        };
        check(active.matrix().values(), primal.matrix().values(), plus.matrix().values(), minus.matrix().values());
        check(active.rhs(), primal.rhs(), plus.rhs(), minus.rhs());
        check(active.boundaryMatrix().values(), primal.boundaryMatrix().values(),
              plus.boundaryMatrix().values(), minus.boundaryMatrix().values());
        check(active.boundaryRhs(), primal.boundaryRhs(), plus.boundaryRhs(), minus.boundaryRhs());
    }
}

} // namespace NeoN
