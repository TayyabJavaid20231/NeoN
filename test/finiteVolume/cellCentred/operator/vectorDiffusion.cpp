// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"
#include "NeoN/ad/vec3.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace
{
namespace fvcc = NeoN::finiteVolume::cellCentred;
using NeoN::scalar;
using NeoN::Vec3;
using D = NeoN::ad::Scalar;
using V = NeoN::ad::Vec3;
constexpr NeoN::localIdx nCells = 10;

template<typename FieldType, typename CoeffType, bool Shared = true>
NeoN::Vector<FieldType> solveDiffusion(
    const NeoN::Executor& exec, CoeffType nu, FieldType left, FieldType right,
    FieldType source, const std::string& rightBC, bool cellBased, bool constructorInput
)
{
    using MatrixType = std::conditional_t<Shared, NeoN::ScalarComponentType<FieldType>, FieldType>;
    auto mesh = NeoN::create1DUniformMesh(exec, nCells);
    NeoN::Dictionary rightDict {{"type", rightBC}};
    if (rightBC == "fixedValue") rightDict.insert("fixedValue", right);
    if (rightBC == "fixedGradient") rightDict.insert("fixedGradient", right);
    std::vector<fvcc::VolumeBoundary<FieldType>> bcs {
        {mesh, NeoN::Dictionary {{"type", std::string("fixedValue")}, {"fixedValue", left}}, 0},
        {mesh, rightDict, 1}
    };
    fvcc::VolumeField<FieldType> phi(exec, "U", mesh, bcs);
    NeoN::fill(phi.internalVector(), FieldType(0));
    phi.correctBoundaryConditions();
    fvcc::SurfaceField<CoeffType> gamma(
        exec, "nu", mesh, fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<CoeffType>>(mesh)
    );
    NeoN::fill(gamma.internalVector(), nu);
    NeoN::fill(gamma.boundaryData().value(), nu);
    NeoN::Input input = NeoN::TokenList {
        std::string("Gauss"), std::string("linear"), std::string("uncorrected")
    };
    auto lap = constructorInput
        ? NeoN::dsl::SpatialOperator<FieldType>(fvcc::LaplacianOperator<FieldType, CoeffType>(
              NeoN::dsl::Operator::Type::Implicit, gamma, phi, input
          ))
        : NeoN::dsl::imp::laplacian(gamma, phi);
    if (!constructorInput) lap.read(input);
    auto negativeLap = scalar(-1) * lap; // Also exercise strategy cloning.
    std::shared_ptr<NeoN::la::MeshIterationStrategy> strategy = std::make_shared<NeoN::la::FaceBasedIterator>();
    if (cellBased) strategy = std::make_shared<NeoN::la::CellBasedIterator>();
    auto system = NeoN::la::createEmptyLinearSystem<MatrixType, FieldType>(mesh, strategy);
    negativeLap.implicitOperation(system);
    const auto volumes = mesh.cellVolumes().view();
    auto rhs = system.rhs().view();
    NeoN::parallelFor(exec, {0, nCells}, NEON_LAMBDA(const NeoN::localIdx row) {
        rhs[row] += source * volumes[row];
    });
    const scalar tolerance = std::max(scalar(1e-13), scalar(10) * std::numeric_limits<scalar>::epsilon());
    NeoN::la::Solver solver(exec, NeoN::Dictionary {
        {"solver", std::string("Ginkgo")}, {"type", std::string("solver::Cg")},
        {"criteria", NeoN::Dictionary {{"iteration", 100}, {"relative_residual_norm", tolerance}}}
    });
    solver.solve(system, phi.internalVector());
    return phi.internalVector().copyToHost();
}

Vec3 primal(const V& value)
{
    return {value[0].value(), value[1].value(), value[2].value()};
}

Vec3 derivative(const V& value, int slot)
{
    return {value[0].deriv(slot), value[1].deriv(slot), value[2].deriv(slot)};
}

// Independent discrete 1D solution, including the half-cell Dirichlet stencil.
Vec3 reference(scalar nu, Vec3 left, Vec3 right, Vec3 source, const std::string& rightBC, int row)
{
    const scalar dx = scalar(1) / nCells;
    const scalar x = (scalar(row) + scalar(0.5)) * dx;
    Vec3 result;
    for (int c = 0; c < 3; ++c)
    {
        const bool transform = rightBC == "slip" || rightBC == "symmetry";
        const bool fixedValue = rightBC == "fixedValue" || (transform && c == 0);
        const scalar prescribed = transform ? scalar(0) : right[c];
        result[c] = fixedValue
            ? left[c] * (1 - x) + prescribed * x
                + source[c] / (2 * nu) * (x * (1 - x) + dx * dx / 4)
            : left[c] + prescribed * x
                + source[c] / nu * (x - x * x / 2 + dx * dx / 8);
    }
    return result;
}
}

TEST_CASE("Shared-matrix vector diffusion and AD", "[AD][laplacian][solver]")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const bool cellBased = GENERATE(false, true);
    const bool constructorInput = GENERATE(false, true);
    const bool activeDiffusivity = GENERATE(false, true);
    const std::string rightBC = GENERATE(std::string("fixedValue"), std::string("fixedGradient"),
                                         std::string("slip"), std::string("symmetry"));
    INFO(execName << ", " << rightBC << ", cell-based: " << cellBased);
    D nu(2);
    V left(1, -2, scalar(0.5)), right(scalar(0.1), scalar(-0.3), scalar(0.2));
    V source(scalar(0.4), scalar(-0.2), scalar(0.3));
    for (int slot = 0; slot < D::nDeriv; ++slot)
    {
        if (activeDiffusivity) nu.deriv(slot) = scalar(0.01) * (slot + 1);
        for (int c = 0; c < 3; ++c)
        {
            left[c].deriv(slot) = scalar(0.1) * (slot + 1) * (c + 1);
            right[c].deriv(slot) = scalar(0.05) * (slot + 1) * (3 - c);
            source[c].deriv(slot) = scalar(0.2) * (slot + 1) * (c - 1);
        }
    }
    auto active = activeDiffusivity
        ? solveDiffusion(exec, nu, left, right, source, rightBC, cellBased, constructorInput)
        : solveDiffusion(exec, nu.value(), left, right, source, rightBC, cellBased, constructorInput);
    auto passive = solveDiffusion(exec, nu.value(), primal(left), primal(right), primal(source),
                                  rightBC, cellBased, constructorInput);
    const scalar margin = std::max(scalar(1e-7), scalar(1000) * std::numeric_limits<scalar>::epsilon());
    for (int row = 0; row < nCells; ++row)
    {
        const auto expected = reference(nu.value(), primal(left), primal(right), primal(source), rightBC, row);
        for (int c = 0; c < 3; ++c)
        {
            REQUIRE(passive.view()[row][c] == Catch::Approx(expected[c]).margin(margin));
            REQUIRE(active.view()[row][c].value() == Catch::Approx(expected[c]).margin(margin));
        }
    }
    const scalar h = std::cbrt(std::numeric_limits<scalar>::epsilon());
    for (int slot = 0; slot < D::nDeriv; ++slot)
    {
        auto plus = solveDiffusion(
            exec, nu.value() + h * nu.deriv(slot), primal(left) + h * derivative(left, slot),
            primal(right) + h * derivative(right, slot), primal(source) + h * derivative(source, slot),
            rightBC, cellBased, constructorInput
        );
        auto minus = solveDiffusion(
            exec, nu.value() - h * nu.deriv(slot), primal(left) - h * derivative(left, slot),
            primal(right) - h * derivative(right, slot), primal(source) - h * derivative(source, slot),
            rightBC, cellBased, constructorInput
        );
        for (int row = 0; row < nCells; ++row)
        {
            for (int c = 0; c < 3; ++c)
            {
                REQUIRE(active.view()[row][c].deriv(slot) == Catch::Approx(
                    (plus.view()[row][c] - minus.view()[row][c]) / (2 * h)
                ).margin(margin));
            }
        }
    }
}

TEST_CASE("Component-matrix vector diffusion remains supported", "[AD][laplacian][solver]")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const bool cellBased = GENERATE(false, true);
    INFO(execName);
    D nu(2, 0);
    V left(1, -2, scalar(0.5)), right(scalar(0.1), scalar(-0.3), scalar(0.2));
    V source(scalar(0.4), scalar(-0.2), scalar(0.3));
    auto shared = solveDiffusion(exec, nu, left, right, source, "fixedValue", cellBased, false);
    auto component = solveDiffusion<V, D, false>(exec, nu, left, right, source, "fixedValue", cellBased, true);
    auto passive = solveDiffusion<Vec3, scalar, false>(
        exec, nu.value(), primal(left), primal(right), primal(source), "fixedValue", cellBased, false
    );
    const scalar margin = std::max(scalar(1e-8), scalar(1000) * std::numeric_limits<scalar>::epsilon());
    for (int row = 0; row < nCells; ++row)
    {
        for (int c = 0; c < 3; ++c)
        {
            REQUIRE(component.view()[row][c].value() == Catch::Approx(passive.view()[row][c]).margin(margin));
            for (int slot = 0; slot < D::nDeriv; ++slot)
            {
                REQUIRE(component.view()[row][c].deriv(slot) == Catch::Approx(shared.view()[row][c].deriv(slot)).margin(margin));
            }
        }
    }
}
