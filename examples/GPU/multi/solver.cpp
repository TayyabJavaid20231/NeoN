// SPDX-License-Identifier: MIT

#include "solver.hpp"

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/mpi/operators.hpp"
#include "NeoN/dsl/convergence.hpp"
#include "NeoN/dsl/implicit.hpp"
#include "NeoN/linearAlgebra/ginkgo.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <memory>
#include <stdexcept>

namespace heat
{
namespace
{
namespace fv = NeoN::finiteVolume::cellCentred;

NeoN::Executor makeExecutor()
{
    const NeoN::Executor exec = NeoN::GPUExecutor {};
    const auto ginkgo = NeoN::la::ginkgo::getGkoExecutor(exec);
    const auto cuda = std::dynamic_pointer_cast<gko::CudaExecutor>(ginkgo);
    if (!cuda || cuda->get_device_id() != 0 || Kokkos::Cuda {}.cuda_device() != 0)
        throw std::runtime_error("Expected Kokkos and Ginkgo to use CUDA device 0 on this rank");
    return exec;
}

std::array<int, 4> neighbours(const Environment& mpi)
{
    const auto rank = static_cast<int>(mpi.rank());
    const auto ranks = static_cast<int>(mpi.sizeRank());
    return {rank > 0 ? rank - 1 : -1, rank + 1 < ranks ? rank + 1 : -1, -1, -1};
}

std::array<localIdx, 4> patchOrder(const Environment& mpi)
{
    const auto peers = neighbours(mpi);
    std::array<localIdx, 4> patches {0, 1, 2, 3};
    std::stable_partition(patches.begin(), patches.end(), [&](localIdx p) { return peers[p] < 0; });
    return patches;
}

NeoN::UnstructuredMesh makeMesh(
    const NeoN::Executor& exec, const Problem& problem, const Environment& mpi
)
{
    const auto ranks = static_cast<localIdx>(mpi.sizeRank());
    if (problem.ny < 2 || problem.nx < ranks || problem.nx % ranks != 0
        || problem.nx > std::numeric_limits<int>::max() / problem.ny
        || !std::isfinite(problem.heatSource)
        || !std::ranges::all_of(problem.boundaryTemperatures, [](scalar t) { return std::isfinite(t); }))
    {
        throw std::invalid_argument("Need a finite 2D heat case and nx divisible by the rank count");
    }

    if (ranks == 1) return NeoN::create2DUniformMesh(exec, problem.nx, problem.ny);

    // Patch reordering and coordinate shifts below access the mesh from the host.
    const auto base = NeoN::create2DUniformMesh(
        NeoN::SerialExecutor {}, problem.nx / ranks, problem.ny, scalar(1) / ranks, 1
    );

    const scalar xOffset = static_cast<scalar>(mpi.rank()) / ranks;
    const auto shift = [xOffset](NeoN::vectorVector values)
    {
        for (auto& point : values.view()) point[0] += xOffset;
        return values;
    };

    const auto& boundary = base.boundaryMesh();
    const auto& oldOffsets = boundary.offset();
    const auto peers = neighbours(mpi);
    const auto patches = patchOrder(mpi);
    std::vector<localIdx> offsets {0};
    std::vector<localIdx> processorNeighbours;
    for (const auto side : patches)
    {
        offsets.push_back(offsets.back() + oldOffsets[side + 1] - oldOffsets[side]);
        if (peers[side] >= 0) processorNeighbours.push_back(static_cast<localIdx>(peers[side]));
    }
    const auto reorder = [&](const auto& data, localIdx internalFaces = 0)
    {
        const auto values = data.view();
        std::vector<typename std::decay_t<decltype(data)>::VectorValueType> ordered;
        ordered.reserve(values.size());
        ordered.insert(ordered.end(), values.begin(), values.begin() + internalFaces);
        for (const auto side : patches)
        {
            ordered.insert(ordered.end(), values.begin() + internalFaces + oldOffsets[side],
                           values.begin() + internalFaces + oldOffsets[side + 1]);
        }
        return std::decay_t<decltype(data)>(exec, std::move(ordered));
    };

    const auto processorPatches = static_cast<localIdx>(processorNeighbours.size());
    NeoN::BoundaryMesh partitionBoundary(
        exec, reorder(boundary.faceOwners()), reorder(shift(boundary.faceCenters())),
        reorder(shift(boundary.ownerCellCenters())), reorder(boundary.faceNormals()),
        reorder(boundary.faceAreas()), reorder(boundary.faceUnitNormals()), reorder(boundary.delta()),
        reorder(boundary.weights()), reorder(boundary.deltaCoeffs()), std::move(offsets),
        processorPatches, std::move(processorNeighbours)
    );
    const auto internalFaces = base.nInternalFaces();
    return {
        exec, shift(base.points()).copyToExecutor(exec), base.cellVolumes().copyToExecutor(exec),
        shift(base.cellCenters()).copyToExecutor(exec),
        reorder(base.faceNormals(), internalFaces), reorder(shift(base.faceCenters()), internalFaces),
        reorder(base.faceAreas(), internalFaces), reorder(base.faceOwners(), internalFaces),
        base.faceNeighbors().copyToExecutor(exec), std::move(partitionBoundary)
    };
}

NeoN::Dictionary settings(const LinearControls& controls)
{
    return {
        {"solver", std::string("Ginkgo")}, {"type", std::string("solver::Cg")},
        {"criteria", NeoN::Dictionary {
            {"iteration", controls.maxIterations}, {"relative_residual_norm", controls.solverTolerance}
        }}
    };
}

scalar primal(scalar value) { return value; }
scalar primal(const Dual& value) { return value.value(); }

localIdx globalCell(const Problem& problem, localIdx cell, localIdx width, localIdx rank)
{
    return (cell / width) * problem.nx + rank * width + cell % width;
}
}

Solver::Solver(const Problem& problem, const LinearControls& controls, const Environment& mpi)
    : problem_(problem), residualTolerance_(controls.residualTolerance), mpi_(mpi),
      exec_(makeExecutor()), mesh_(makeMesh(exec_, problem_, mpi_)),
      linearSolver_(exec_, settings(controls))
{}

localIdx Solver::globalCell(localIdx cell) const
{
    return heat::globalCell(problem_, cell, problem_.nx / static_cast<localIdx>(mpi_.sizeRank()),
                            static_cast<localIdx>(mpi_.rank()));
}

std::vector<scalar> Solver::gather(std::span<const scalar> values) const
{
    if (values.size() != static_cast<std::size_t>(mesh_.nCells()))
        throw std::invalid_argument("Gather requires one value per owned cell");

    const bool root = mpi_.rank() == 0;
    const auto datatype = NeoN::mpi::getType<scalar>();
    const auto localSize = static_cast<int>(mesh_.nCells());
    std::vector<scalar> packed(root ? problem_.nx * problem_.ny : 0);
    if (MPI_Gather(values.data(), localSize, datatype, packed.data(), localSize,
                   datatype, 0, mpi_.comm()) != MPI_SUCCESS)
    {
        throw std::runtime_error("Failed to gather the temperature field");
    }

    std::vector<scalar> ordered(packed.size());
    const auto ranks = static_cast<localIdx>(mpi_.sizeRank());
    if (root)
    {
        for (localIdx rank = 0; rank < ranks; ++rank)
            for (localIdx cell = 0; cell < mesh_.nCells(); ++cell)
                ordered[heat::globalCell(problem_, cell, problem_.nx / ranks, rank)] =
                    packed[rank * mesh_.nCells() + cell];
    }
    return ordered;
}

std::ofstream openOutput(const fs::path& path)
{
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(path);
    output << std::setprecision(std::numeric_limits<scalar>::max_digits10);
    return output;
}

std::array<scalar, 2> cellCentre(const Problem& problem, localIdx cell)
{
    return {(scalar(cell % problem.nx) + scalar(0.5)) / problem.nx,
            (scalar(cell / problem.nx) + scalar(0.5)) / problem.ny};
}

template<typename Value>
Solution<Value> Solver::solve(Value conductivity) const
{
    if (!std::isfinite(primal(conductivity)) || primal(conductivity) <= 0)
        throw std::invalid_argument("Conductivity must be finite and positive");

    std::vector<fv::VolumeBoundary<Value>> boundaries;
    const auto patches = patchOrder(mpi_);
    const auto physicalPatches = mesh_.nBoundaries() - mesh_.boundaryMesh().nProcBoundaryPatches();
    for (localIdx patch = 0; patch < mesh_.nBoundaries(); ++patch)
    {
        if (patch < physicalPatches)
        {
            boundaries.emplace_back(mesh_, NeoN::Dictionary {
                {"type", std::string("fixedValue")},
                {"fixedValue", Value(problem_.boundaryTemperatures[patches[patch]])}
            }, patch);
        }
        else
        {
            boundaries.emplace_back(mesh_, NeoN::Dictionary {{"type", std::string("processor")}}, patch);
        }
    }

    fv::VolumeField<Value> temperature(exec_, "T", mesh_, boundaries);
    NeoN::fill(temperature.internalVector(), Value(0));
    temperature.correctBoundaryConditions();
    fv::SurfaceField<Value> gamma(
        exec_, "k", mesh_, fv::createCalculatedBCs<fv::SurfaceBoundary<Value>>(mesh_)
    );
    NeoN::fill(gamma.internalVector(), conductivity);
    NeoN::fill(gamma.boundaryData().value(), conductivity);

    auto laplacian = scalar(-1) * NeoN::dsl::imp::laplacian(gamma, temperature);
    laplacian.read(NeoN::TokenList {
        std::string("Gauss"), std::string("linear"), std::string("uncorrected")
    });
    auto system = NeoN::la::createEmptyLinearSystem<Value>(mesh_);
    laplacian.implicitOperation(system);
    const auto rhs = system.rhs().view();
    const auto volumes = mesh_.cellVolumes().view();
    const auto heatSource = problem_.heatSource;
    NeoN::parallelFor(
        exec_, {0, mesh_.nCells()},
        NEON_LAMBDA(localIdx cell) { rhs[cell] += Value(heatSource * volumes[cell]); },
        "addHeatSource"
    );

    linearSolver_.solve(system, temperature.internalVector());
    const auto residual = NeoN::dsl::residualReport(system, temperature.internalVector());
    if (!residual.converged(residualTolerance_, residualTolerance_))
        throw std::runtime_error("CG did not reach the heat or tangent equation residual tolerance");
    return {temperature.internalVector().copyToHost(), *std::ranges::max_element(residual.relativeNorms)};
}

template Solution<scalar> Solver::solve(scalar) const;
template Solution<Dual> Solver::solve(Dual) const;
}
