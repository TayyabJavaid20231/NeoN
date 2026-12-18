// SPDX-License-Identifier: MIT

#include "solver.hpp"

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/dsl/convergence.hpp"
#include "NeoN/dsl/implicit.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenLaplacian.hpp"
#include "NeoN/linearAlgebra/ginkgo.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace heat
{
namespace
{
namespace fv = NeoN::finiteVolume::cellCentred;

static_assert(std::is_same_v<NeoN::GPUExecutor::exec, Kokkos::Cuda>);

NeoN::Executor makeExecutor()
{
    const NeoN::Executor exec = NeoN::GPUExecutor {};
    const auto ginkgo = NeoN::la::ginkgo::getGkoExecutor(exec);
    const auto cuda = std::dynamic_pointer_cast<gko::CudaExecutor>(ginkgo);
    if (!cuda || cuda->get_device_id() != cudaDeviceId
        || Kokkos::Cuda {}.cuda_device() != cudaDeviceId)
    {
        throw std::runtime_error(
            "Expected Kokkos and Ginkgo on CUDA device 0, got " + ginkgo->get_description()
        );
    }
    return exec;
}

NeoN::UnstructuredMesh makeMesh(const NeoN::Executor& exec, const Problem& problem)
{
    // A row of the five-point stencil has at most five nonzero entries.
    constexpr localIdx maxCells = std::numeric_limits<localIdx>::max() / 5;
    const bool validTemperatures = std::ranges::all_of(
        problem.boundaryTemperatures, [](scalar temperature) { return std::isfinite(temperature); }
    );
    if (problem.nx < 2 || problem.ny < 2 || problem.nx > maxCells / problem.ny
        || !std::isfinite(problem.heatSource) || !validTemperatures)
    {
        throw std::invalid_argument("Invalid 2D grid, heat source, or boundary temperatures");
    }
    return NeoN::create2DUniformMesh(exec, problem.nx, problem.ny);
}

NeoN::Dictionary settings(const LinearControls& controls)
{
    if (controls.maxIterations <= 0 || !std::isfinite(controls.solverTolerance)
        || controls.solverTolerance <= 0 || !std::isfinite(controls.residualTolerance)
        || controls.residualTolerance <= 0)
    {
        throw std::invalid_argument("CG iteration limit and tolerances must be finite and positive");
    }
    return {
        {"solver", std::string("Ginkgo")}, {"type", std::string("solver::Cg")},
        {"criteria", NeoN::Dictionary {
            {"iteration", controls.maxIterations}, {"relative_residual_norm", controls.solverTolerance}
        }}
    };
}

scalar primal(scalar value) { return value; }
scalar primal(const Dual& value) { return value.value(); }
}

Solver::Solver(const Problem& problem, const LinearControls& controls)
    : problem_(problem), residualTolerance_(controls.residualTolerance), exec_(makeExecutor()),
      mesh_(makeMesh(exec_, problem_)), linearSolver_(exec_, settings(controls))
{}

NeoN::Vector<NeoN::Vec3> Solver::hostCentres() const
{
    const auto& centres = mesh_.cellCenters();
    if (centres.size() != mesh_.nCells())
    {
        throw std::logic_error("Copy the cell centres before solving. Assembly releases them.");
    }
    return centres.copyToHost();
}

template<typename Value>
Solution<Value> Solver::solve(Value conductivity) const
{
    if (!std::isfinite(primal(conductivity)) || primal(conductivity) <= 0)
    {
        throw std::invalid_argument("Conductivity must be finite and positive");
    }

    std::vector<fv::VolumeBoundary<Value>> boundaries;
    for (localIdx patch = 0; patch < mesh_.nBoundaries(); ++patch)
    {
        boundaries.emplace_back(mesh_, NeoN::Dictionary {
            {"type", std::string("fixedValue")},
            {"fixedValue", Value(problem_.boundaryTemperatures[patch])}
        }, patch);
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

    // The dual overload delegates the primal and tangent systems to scalar Ginkgo CG.
    linearSolver_.solve(system, temperature.internalVector());
    const auto residual = NeoN::dsl::residualReport(system, temperature.internalVector());
    if (!residual.converged(residualTolerance_, residualTolerance_))
    {
        throw std::runtime_error(
            "CG failed to converge on the original heat equation or a tangent equation"
        );
    }
    return {
        temperature.internalVector().copyToHost(), *std::ranges::max_element(residual.relativeNorms)
    };
}

template Solution<scalar> Solver::solve(scalar) const;
template Solution<Dual> Solver::solve(Dual) const;

} // namespace heat
