// SPDX-License-Identifier: MIT

#include "solver.hpp"

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/dsl/convergence.hpp"
#include "NeoN/dsl/implicit.hpp"
#include "NeoN/linearAlgebra/ginkgo.hpp"

#include <omp.h>

#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <typeinfo>

namespace
{
namespace fv = NeoN::finiteVolume::cellCentred;
using Clock = std::chrono::steady_clock;
static_assert(NeoN::ad::nDerivatives == 1, "Configure NeoN with NeoN_AD_N_DERIVATIVES=1");

struct Timings
{
    double assembly;
    double solve;
};

double milliseconds(Clock::duration duration)
{
    return std::chrono::duration<double, std::milli>(duration).count();
}

template<typename Value>
Timings timePass(const heat::Problem& problem, const heat::LinearControls& controls,
                 const NeoN::UnstructuredMesh& mesh, const NeoN::la::Solver& solver, Value k,
                 NeoN::Vector<Value>& solution)
{
    const auto& exec = mesh.exec();
    auto system = NeoN::la::createEmptyLinearSystem<Value>(mesh);
    NeoN::fence(exec);
    const auto assemblyStart = Clock::now();

    std::vector<fv::VolumeBoundary<Value>> boundaries;
    for (NeoN::localIdx patch = 0; patch < mesh.nBoundaries(); ++patch)
    {
        boundaries.emplace_back(mesh, NeoN::Dictionary{
            {"type", std::string("fixedValue")},
            {"fixedValue", Value(problem.boundaryTemperatures[patch])}
        }, patch);
    }
    fv::VolumeField<Value> temperature(exec, "T", mesh, boundaries);
    NeoN::fill(temperature.internalVector(), Value(0));
    temperature.correctBoundaryConditions();

    fv::SurfaceField<Value> gamma(
        exec, "k", mesh, fv::createCalculatedBCs<fv::SurfaceBoundary<Value>>(mesh)
    );
    NeoN::fill(gamma.internalVector(), k);
    NeoN::fill(gamma.boundaryData().value(), k);

    auto laplacian = -1.0 * NeoN::dsl::imp::laplacian(gamma, temperature);
    laplacian.read(NeoN::TokenList{
        std::string("Gauss"), std::string("linear"), std::string("uncorrected")
    });
    laplacian.implicitOperation(system);

    const auto rhs = system.rhs().view();
    const auto volumes = mesh.cellVolumes().view();
    const auto source = problem.heatSource;
    NeoN::parallelFor(exec, {0, mesh.nCells()},
        NEON_LAMBDA(NeoN::localIdx cell) { rhs[cell] += Value(source * volumes[cell]); },
        "addHeatSource");
    NeoN::fence(exec);
    const auto solveStart = Clock::now();

    const auto stats = solver.solve(system, solution);
    NeoN::fence(exec);
    const auto solveEnd = Clock::now();

    constexpr std::size_t expectedSolves = std::is_same_v<Value, NeoN::scalar> ? 1 : 2;
    if (stats.entries.size() != expectedSolves)
        throw std::runtime_error("Unexpected number of heat diffusion solver reports");
    const auto residual = NeoN::dsl::residualReport(system, solution);
    if (!residual.converged(controls.residualTolerance, controls.residualTolerance))
        throw std::runtime_error("CG failed to converge on a primal or tangent equation");

    return {milliseconds(solveStart - assemblyStart), milliseconds(solveEnd - solveStart)};
}

void benchmark(int threads)
{
    omp_set_dynamic(0);
    const Kokkos::ScopeGuard runtime(Kokkos::InitializationSettings().set_num_threads(threads));
    const NeoN::Executor exec{NeoN::CPUExecutor{}};
    const auto backend = NeoN::la::ginkgo::getGkoExecutor(exec);
    if (typeid(*backend) != typeid(gko::OmpExecutor) ||
        gko::OmpExecutor::get_num_omp_threads() != threads ||
        Kokkos::OpenMP().concurrency() != threads)
    {
        throw std::runtime_error("Ginkgo or Kokkos did not use the requested OpenMP thread count");
    }

    // Match the heat problem used by the Enzyme benchmark.
    constexpr heat::Problem problem{128, 128, 10.0, {1.0, 0.0, 0.0, 0.0}};
    constexpr heat::LinearControls controls{1000, 1e-12, 1e-9};
    constexpr heat::scalar conductivity = 1.0;
    auto mesh = NeoN::create2DUniformMesh(exec, problem.nx, problem.ny);
    const NeoN::la::Solver solver(exec, NeoN::Dictionary{
        {"solver", std::string("Ginkgo")}, {"type", std::string("solver::Cg")},
        {"criteria", NeoN::Dictionary{
            {"iteration", controls.maxIterations}, {"relative_residual_norm", controls.solverTolerance}
        }}
    });

    // Warm up the geometry and solver before recording either pass.
    {
        NeoN::Vector<heat::scalar> warmup(exec, mesh.nCells(), 0.0);
        timePass(problem, controls, mesh, solver, conductivity, warmup);
    }
    NeoN::Vector<heat::scalar> temperature(exec, mesh.nCells(), 0.0);
    NeoN::Vector<heat::Dual> activeTemperature(exec, mesh.nCells(), heat::Dual(0));
    const auto passive = timePass(problem, controls, mesh, solver, conductivity, temperature);
    const auto active = timePass(problem, controls, mesh, solver, heat::Dual(conductivity, 0), activeTemperature);

    std::cout << std::fixed << std::setprecision(6) << threads << ','
              << passive.assembly << ',' << passive.solve << ',' << passive.assembly + passive.solve << ','
              << active.assembly << ',' << active.solve << ',' << active.assembly + active.solve << '\n';
}
}

int main(int argc, char* argv[])
{
    if (argc != 2)
    {
        std::cerr << "Usage: dual_heat_benchmark OMP_THREADS\n";
        return 2;
    }
    const std::string_view input(argv[1]);
    int threads = 0;
    const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), threads);
    if (error != std::errc{} || end != input.data() + input.size() || threads <= 0)
    {
        std::cerr << "OMP_THREADS must be a positive integer\n";
        return 2;
    }
    try
    {
        benchmark(threads);
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Dual heat benchmark: " << error.what() << '\n';
        return 1;
    }
}
