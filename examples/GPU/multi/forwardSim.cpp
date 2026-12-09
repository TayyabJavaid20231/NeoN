// SPDX-License-Identifier: MIT

#include "solver.hpp"

#include <algorithm>
#include <limits>

int main(int argc, char** argv)
{
    return heat::run(argc, argv, [](const heat::Environment& mpi)
    {
        constexpr heat::Problem problem {32, 32, 20, {1, 0, 0, 0}};
        constexpr heat::scalar conductivity = 5;
        constexpr auto epsilon = std::numeric_limits<heat::scalar>::epsilon();
        constexpr heat::LinearControls controls {
            4096, std::max(heat::scalar(1e-12), 8 * epsilon),
            std::max(heat::scalar(1e-9), 128 * epsilon)
        };
        const heat::fs::path results = "results";

        const heat::Solver solver(problem, controls, mpi);
        const auto solution = solver.solve(conductivity);
        const auto values = solver.gather(solution.temperature.view());
        if (mpi.rank() == 0)
        {
            heat::fs::create_directories(results);
            auto field = heat::openOutput(results / "reference.csv");
            field << "x,y,T_reference\n";
            for (heat::localIdx cell = 0; cell < problem.nx * problem.ny; ++cell)
            {
                const auto [x, y] = heat::cellCentre(problem, cell);
                field << x << ',' << y << ',' << values[cell] << '\n';
            }
            field.close();

            auto metadata = heat::openOutput(results / "case.txt");
            metadata << problem.nx << ' ' << problem.ny << ' ' << problem.heatSource << '\n';
            for (const auto temperature : problem.boundaryTemperatures) metadata << temperature << '\n';
            metadata.close();

            std::cout << "Wrote " << results / "reference.csv" << " at k=" << conductivity
                      << " on " << mpi.sizeRank() << " ranks. Residual " << solution.maxResidual << '\n';
        }
        return EXIT_SUCCESS;
    });
}
