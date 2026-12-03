// SPDX-License-Identifier: MIT

#include "solver.hpp"

#include <omp.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace fs = std::filesystem;

int main()
{
    // Boundary order is left, right, bottom, top on the unit square.
    constexpr heat::Problem problem {32, 32, 20.0, {1.0, 0.0, 0.0, 0.0}};
    constexpr heat::scalar referenceConductivity = 5.0;
    constexpr heat::LinearControls linear {4096, 1e-12, 1e-9};
    constexpr int threads = 4;
    const fs::path results = fs::path(__FILE__).parent_path() / "results";

    try
    {
        omp_set_dynamic(0);
        //omp_set_num_threads(threads);
        const Kokkos::ScopeGuard runtime(Kokkos::InitializationSettings().set_num_threads(threads));
        const heat::Solver solver(problem, linear);
        if (solver.openMpThreads() != threads)
        {
            throw std::runtime_error("Ginkgo did not start the requested OpenMP team");
        }
        std::cout << "Ginkgo OmpExecutor (" << threads << " threads)\n";

        const auto reference = solver.solve(referenceConductivity);
        fs::create_directories(results);
        std::ofstream field(results / "reference.csv");
        field.exceptions(std::ios::failbit | std::ios::badbit);
        field << std::setprecision(std::numeric_limits<heat::scalar>::max_digits10);
        field << "x,y,T_reference\n";
        const auto centres = solver.centres().view();
        const auto temperatures = reference.temperature.view();
        for (heat::localIdx cell = 0; cell < reference.temperature.size(); ++cell)
        {
            field << centres[cell][0] << ',' << centres[cell][1] << ',' << temperatures[cell] << '\n';
        }
        field.close();

        // The inverse driver needs the problem definition and observations, independent of k.
        std::ofstream metadata(results / "case.txt");
        metadata.exceptions(std::ios::failbit | std::ios::badbit);
        metadata << std::setprecision(std::numeric_limits<heat::scalar>::max_digits10);
        metadata << problem.nx << ' ' << problem.ny << ' ' << problem.heatSource << '\n';
        for (const auto value : problem.boundaryTemperatures)
        {
            metadata << value << '\n';
        }
        metadata.close();

        std::cout << "Reference at k=" << referenceConductivity << ", residual " << reference.maxResidual
                  << ". Wrote " << results / "reference.csv" << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << "forwardSim failed (" << results << "): " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
