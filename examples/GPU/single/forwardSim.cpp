// SPDX-License-Identifier: MIT

#include "solver.hpp"

#include <Kokkos_Core.hpp>

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

int main()
{
    namespace fs = std::filesystem;
    constexpr auto problem = heat::diffusionCase;
    constexpr int precision = std::numeric_limits<heat::scalar>::max_digits10;
    const fs::path results = "results";

    try
    {
        const Kokkos::ScopeGuard runtime(
            Kokkos::InitializationSettings().set_device_id(heat::cudaDeviceId)
        );
        const heat::Solver solver(problem);
        // Assembly releases the original mesh centres after caching the geometry it needs.
        const auto centres = solver.hostCentres();
        const auto reference = solver.solve(heat::referenceConductivity);

        fs::create_directories(results);
        std::ofstream field(results / "reference.csv");
        field.exceptions(std::ios::failbit | std::ios::badbit);
        field << std::setprecision(precision) << "x,y,T_reference\n";
        const auto points = centres.view();
        const auto temperatures = reference.temperature.view();
        for (heat::localIdx cell = 0; cell < reference.temperature.size(); ++cell)
        {
            field << points[cell][0] << ',' << points[cell][1] << ',' << temperatures[cell] << '\n';
        }
        field.close();

        std::ofstream metadata(results / "case.txt");
        metadata.exceptions(std::ios::failbit | std::ios::badbit);
        metadata << std::setprecision(precision);
        metadata << problem.nx << ' ' << problem.ny << ' ' << problem.heatSource << '\n';
        for (const auto value : problem.boundaryTemperatures)
        {
            metadata << value << '\n';
        }
        metadata.close();

        std::cout << "Reference on CUDA device " << heat::cudaDeviceId << " at k="
                  << heat::referenceConductivity << ", residual " << reference.maxResidual
                  << ". Wrote " << results / "reference.csv" << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << "forwardSim failed (" << results << "): " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
