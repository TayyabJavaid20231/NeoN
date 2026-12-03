// SPDX-License-Identifier: MIT

#include "solver.hpp"

#include <omp.h>

#include <charconv>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace
{
template<typename Value>
double timePass(
    const heat::Problem& problem, const heat::LinearControls& linear, int threads, Value conductivity
)
{
    // Each pass starts with its own mesh and solver, including an empty geometry cache.
    const heat::Solver solver(problem, linear);
    if (solver.openMpThreads() != threads)
    {
        throw std::runtime_error("Ginkgo did not start the requested OpenMP team");
    }

    const auto start = std::chrono::steady_clock::now();
    const auto solution = solver.solve(conductivity);
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start
    ).count();
}
}

int main(int argc, char* argv[])
{
    constexpr heat::Problem problem {256, 256, 20.0, {1.0, 0.0, 0.0, 0.0}};
    constexpr heat::LinearControls linear {4096, 1e-12, 1e-9};
    constexpr heat::scalar conductivity = 5.0;
    constexpr std::chrono::seconds cooldown {2};

    try
    {
        if (argc != 2)
        {
            throw std::invalid_argument("Usage: benchmark THREADS");
        }
        const std::string_view input(argv[1]);
        int threads = 0;
        const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), threads);
        if (error != std::errc {} || end != input.data() + input.size() || threads <= 0)
        {
            throw std::invalid_argument("THREADS must be a positive integer");
        }

        omp_set_dynamic(0);
        //omp_set_num_threads(threads);
        const Kokkos::ScopeGuard runtime(Kokkos::InitializationSettings().set_num_threads(threads));

        const auto passiveMs = timePass(problem, linear, threads, conductivity);
        std::this_thread::sleep_for(cooldown);
        const auto activeMs = timePass(problem, linear, threads, heat::Dual(conductivity, 0));

        std::cout << std::fixed << std::setprecision(3)
                  << threads << ',' << passiveMs << ',' << activeMs << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << "benchmark failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
