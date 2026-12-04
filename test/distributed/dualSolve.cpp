// SPDX-FileCopyrightText: 2026 NeoN authors
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"
#include <catch2/catch_approx.hpp>

#include "NeoN/ad/vec3.hpp"
#include "NeoN/dsl/convergence.hpp"
#include "NeoN/dsl/implicit.hpp"
#include "NeoN/linearAlgebra/solver.hpp"

#include <limits>

namespace
{
using namespace NeoN;
using D = ad::Scalar;
namespace fv = finiteVolume::cellCentred;

constexpr scalar epsilon = std::numeric_limits<scalar>::epsilon();
constexpr scalar solveTolerance = std::max(scalar(1e-12), 8 * epsilon);
constexpr scalar residualTolerance = std::max(scalar(1e-10), 64 * epsilon);
constexpr scalar solutionTolerance = std::max(scalar(1e-9), 512 * epsilon);

const Dictionary solverSettings {
    {"solver", std::string("Ginkgo")}, {"type", std::string("solver::Cg")},
    {"criteria", Dictionary {{"iteration", 100}, {"relative_residual_norm", solveTolerance}}}
};

// Ranks 0 and 1 share a processor patch and own unequal numbers of rows. Rank 2
// owns a disconnected subdomain but participates in the same linear system.
UnstructuredMesh makeAlgebraMesh(const Executor& exec, localIdx rank)
{
    const auto mesh = create1DUniformMesh(exec, rank + 2);
    const auto& base = mesh.boundaryMesh();
    const auto reorder = [&](const auto& data)
    {
        if (rank != 1) return data;
        const auto values = data.view();
        using Field = std::decay_t<decltype(data)>;
        return Field(exec, {values[1], values[0]});
    };
    std::vector<localIdx> neighbours;
    if (rank < 2) neighbours.push_back(1 - rank);
    const auto procPatches = static_cast<localIdx>(neighbours.size());
    BoundaryMesh boundary(
        exec, reorder(base.faceOwners()), reorder(base.faceCenters()),
        reorder(base.ownerCellCenters()), reorder(base.faceNormals()), reorder(base.faceAreas()),
        reorder(base.faceUnitNormals()), reorder(base.delta()), reorder(base.weights()),
        reorder(base.deltaCoeffs()), base.offset(), procPatches, std::move(neighbours), true
    );
    return {exec, mesh.points(), mesh.cellVolumes(), mesh.cellCenters(), mesh.faceNormals(),
            mesh.faceCenters(), mesh.faceAreas(), mesh.faceOwners(), mesh.faceNeighbors(), boundary};
}

D expected(localIdx globalRow, int component)
{
    D result(scalar(globalRow + 1 + component));
    for (int slot = 0; slot < D::nDeriv; ++slot)
    {
        result.deriv(slot) = scalar(2 * globalRow + component + slot + 1) / 4;
    }
    return result;
}

template<typename T>
auto& component(T& value, int c)
{
    if constexpr (NeoN::detail::isVec3T<T>) return value[c];
    else return value;
}

template<typename M, typename V>
void checkAlgebra(const UnstructuredMesh& mesh, bool transform = false)
{
    constexpr int nComponents = NeoN::detail::isVec3T<V> ? 3 : 1;
    auto system = la::createEmptyLinearSystem<M, V>(mesh);
    const auto rank = system.commPattern().env.rank();
    const auto comm = system.commPattern().env.comm();
    const auto offset = mesh.globalOffset();
    CHECK(offset == (rank == 0 ? 0 : (rank == 1 ? 2 : 5)));
    CHECK(system.commPattern().sendCounts.size() == 4);
    const auto& solverExec = mesh.exec();
    const la::Solver solver(solverExec, solverSettings);
    NeoN::Vector<V> x(solverExec, mesh.nCells(), zero<V>());
    const auto rhs = system.rhs().view();
    const auto local = system.matrix().view();
    const auto remote = system.offDiagonalMatrix().view();
    const auto remoteRows = system.offDiagonalMatrix().sparsity()->rowIdxs().view();

    View<V> diagonal {};
    if (transform && rank == 0) diagonal = system.ensureDiagCmpt().view();

    // Reuse the solver with new coefficients, starting with RHS-only derivatives.
    for (const bool activeMatrix : {false, true})
    {
        for (localIdx row = 0; row < mesh.nCells(); ++row)
        {
            rhs[row] = zero<V>();
            for (int c = 0; c < nComponents; ++c)
            {
                for (auto entry = local.sparsity.rowOffs[row];
                     entry < local.sparsity.rowOffs[row + 1]; ++entry)
                {
                    const auto column = local.sparsity.colIdxs[entry];
                    const int matrixComponent = NeoN::detail::isVec3T<M> ? c : 0;
                    const D coefficient(column == row ? scalar(4 + matrixComponent + activeMatrix)
                                                      : scalar(-1));
                    component(local.values[entry], c) = coefficient;
                    component(rhs[row], c) += coefficient * expected(offset + column, c);
                }
                if (!diagonal.empty())
                {
                    D correction(scalar(c + 1) / 8);
                    if (activeMatrix) correction.deriv(0) = scalar(c + 1) / 16;
                    component(diagonal[row], c) = correction;
                    component(rhs[row], c) -= correction * expected(offset + row, c);
                }
            }
        }
        for (localIdx i = 0; i < system.offDiagonalMatrix().values().size(); ++i)
        {
            const auto row = remoteRows[i];
            const auto column = remote.sparsity.colIdxs[i];
            for (int c = 0; c < nComponents; ++c)
            {
                D coefficient(-1);
                if (activeMatrix && rank == 0)
                {
                    const int matrixComponent = NeoN::detail::isVec3T<M> ? c : 0;
                    coefficient.deriv(0) = scalar(matrixComponent + 1) / 8;
                }
                component(remote.values[i], c) = coefficient;
                component(rhs[row], c) += coefficient * expected(column, c);
            }
        }

        const auto stats = solver.solve(system, x);
        CHECK(stats.entries.size() == (D::nDeriv + 1) * nComponents);
        for (localIdx row = 0; row < mesh.nCells(); ++row)
        {
            for (int c = 0; c < nComponents; ++c)
            {
                const auto actual = component(x.view()[row], c);
                const auto reference = expected(offset + row, c);
                CHECK(actual.value() == Catch::Approx(reference.value()).margin(solutionTolerance));
                for (int slot = 0; slot < D::nDeriv; ++slot)
                {
                    CHECK(actual.deriv(slot) == Catch::Approx(reference.deriv(slot)).margin(solutionTolerance));
                }
            }
        }
        CHECK(dsl::residualReport(system, x).converged(residualTolerance, residualTolerance));
    }

    if (rank == 0) component(rhs[0], 0).deriv(0) += 1;
    scalar rhsMax = 0;
    for (localIdx row = 0; row < mesh.nCells(); ++row)
        for (int c = 0; c < nComponents; ++c)
            rhsMax = std::max(rhsMax, std::abs(component(rhs[row], c).deriv(0)));
    mpi::allReduce(rhsMax, mpi::ReduceOp::Max, comm);
    CHECK(dsl::residualReport(system, x).relativeNorms[1]
          == Catch::Approx(1 / (1 + rhsMax)).margin(residualTolerance));
    if (rank == 0) component(rhs[0], 0).deriv(0) = std::numeric_limits<scalar>::quiet_NaN();
    CHECK_THROWS(dsl::residualReport(system, x));
}

template<typename T>
NeoN::Vector<T> solveDiffusion(const UnstructuredMesh& mesh, const mpi::Environment& mpi, T k)
{
    std::vector<fv::VolumeBoundary<T>> boundaries;
    for (localIdx patch = 0; patch < mesh.nBoundaries(); ++patch)
    {
        if (patch < mesh.nBoundaries() - mesh.boundaryMesh().nProcBoundaryPatches())
        {
            const bool hot = patch == 0 && (!mesh.boundaryMesh().isDistributed() || mpi.rank() == 0);
            boundaries.emplace_back(mesh, Dictionary {
                {"type", std::string("fixedValue")}, {"fixedValue", T(hot ? 1 : 0)}
            }, patch);
        }
        else
        {
            boundaries.emplace_back(mesh, Dictionary {{"type", std::string("processor")}}, patch);
        }
    }

    const auto exec = mesh.exec();
    fv::VolumeField<T> temperature(exec, "T", mesh, boundaries);
    auto system = la::createEmptyLinearSystem<T>(mesh);
    // The rank-dependent values (including the active seed) must reach the peer patch.
    fill(temperature.internalVector(), k * T(mpi.rank() + 1));
    temperature.correctBoundaryConditions();
    const auto halo = temperature.boundaryData().value().view();
    for (localIdx patch = 0; patch < mesh.boundaryMesh().nProcBoundaryPatches(); ++patch)
    {
        const auto peerValue = k * T(mesh.boundaryMesh().neighbourRank(patch) + 1);
        const auto received = halo[mesh.nBoundaryFaces() + patch];
        CHECK(la::detail::slotValue(received, -1) == la::detail::slotValue(peerValue, -1));
        if constexpr (std::is_same_v<T, D>) CHECK(received.deriv(0) == peerValue.deriv(0));
    }

    fv::SurfaceField<T> gamma(exec, "k", mesh, fv::createCalculatedBCs<fv::SurfaceBoundary<T>>(mesh));
    fill(gamma.internalVector(), k);
    fill(gamma.boundaryData().value(), k);
    auto laplacian = scalar(-1) * dsl::imp::laplacian(gamma, temperature);
    laplacian.read(TokenList {std::string("Gauss"), std::string("linear"), std::string("uncorrected")});
    laplacian.implicitOperation(system);
    for (localIdx cell = 0; cell < mesh.nCells(); ++cell)
    {
        system.rhs().view()[cell] += T(3 * mesh.cellVolumes().view()[cell]);
    }
    fill(temperature.internalVector(), zero<T>());
    la::Solver(exec, solverSettings).solve(system, temperature.internalVector());
    CHECK(dsl::residualReport(system, temperature.internalVector()).converged(
        residualTolerance, residualTolerance
    ));
    return temperature.internalVector().copyToHost();
}
}

TEST_CASE("Distributed dual algebra reuses the passive solver", "[ad][mpi]")
{
    const NeoN::mpi::Environment mpi;
    REQUIRE(mpi.sizeRank() == 3);
    const auto mesh = makeAlgebraMesh(NeoN::SerialExecutor {}, static_cast<localIdx>(mpi.rank()));
    SECTION("Scalar coefficients") { checkAlgebra<D, D>(mesh); }
    SECTION("Shared vector coefficients") { checkAlgebra<D, ad::Vec3>(mesh); }
    SECTION("Componentwise vector coefficients") { checkAlgebra<ad::Vec3, ad::Vec3>(mesh); }
    SECTION("Transform diagonal on one rank") { checkAlgebra<D, ad::Vec3>(mesh, true); }
}

TEST_CASE("Distributed dual diffusion preserves interface sensitivities", "[ad][mpi]")
{
    const NeoN::mpi::Environment mpi;
    REQUIRE(mpi.sizeRank() == 3);
    const auto mesh = NeoN::create1DUniformMeshPart(NeoN::SerialExecutor {}, 3);
    const scalar k = 2;
    constexpr bool singlePrecision = std::is_same_v<scalar, float>;
    const scalar step = singlePrecision ? scalar(0.02) : scalar(1e-4);
    const scalar differenceTolerance = singlePrecision ? scalar(1e-3) : scalar(1e-7);
    const auto active = solveDiffusion(mesh, mpi, D(k, 0));
    const auto lower = solveDiffusion(mesh, mpi, k - step);
    const auto upper = solveDiffusion(mesh, mpi, k + step);
    const auto wholeMesh = NeoN::create1DUniformMesh(NeoN::SerialExecutor {}, 9);
    const auto serial = solveDiffusion(wholeMesh, mpi, D(k, 0));
    for (localIdx row = 0; row < mesh.nCells(); ++row)
    {
        const auto derivative = (upper.view()[row] - lower.view()[row]) / (2 * step);
        const auto reference = serial.view()[row + mesh.globalOffset()];
        CHECK(active.view()[row].value() == Catch::Approx(reference.value()).margin(solutionTolerance));
        CHECK(active.view()[row].deriv(0) == Catch::Approx(reference.deriv(0)).margin(solutionTolerance));
        CHECK(active.view()[row].deriv(0) == Catch::Approx(derivative).margin(differenceTolerance));
    }
}
