// SPDX-License-Identifier: MIT

#include "solver.hpp"

#include <Kokkos_Core.hpp>

#include <chrono>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>

namespace
{
template<typename Value>
double timePass(const heat::Problem& problem, Value conductivity)
{
    // Each pass starts with its own mesh and solver, including an empty geometry cache.
    const heat::Solver solver(problem);
    Kokkos::fence();
    const auto start = std::chrono::steady_clock::now();
    [[maybe_unused]] const auto solution = solver.solve(conductivity);
    Kokkos::fence();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
}

int main()
{
    constexpr heat::Problem problem {
        128, 128, heat::diffusionCase.heatSource, heat::diffusionCase.boundaryTemperatures
    };

    try
    {
        const Kokkos::ScopeGuard runtime(
            Kokkos::InitializationSettings().set_device_id(heat::cudaDeviceId)
        );
        const auto passiveMs = timePass(problem, heat::referenceConductivity);
        const auto activeMs = timePass(problem, heat::Dual(heat::referenceConductivity, 0));
        std::cout << "cuda_device,nx,ny,passive_ms,active_ms\n"
                  << std::fixed << std::setprecision(3) << heat::cudaDeviceId << ','
                  << problem.nx << ',' << problem.ny << ',' << passiveMs << ',' << activeMs << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << "benchmark failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
