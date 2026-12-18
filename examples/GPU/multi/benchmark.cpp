// SPDX-License-Identifier: MIT

#include "solver.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <thread>

namespace
{
template<typename Value>
double timePass(
    const heat::Problem& problem, const heat::LinearControls& controls,
    const heat::Environment& mpi, Value conductivity
)
{
    const heat::Solver solver(problem, controls, mpi);
    if (MPI_Barrier(mpi.comm()) != MPI_SUCCESS)
        throw std::runtime_error("Failed to synchronize benchmark start");

    const auto start = std::chrono::steady_clock::now();
    const auto solution = solver.solve(conductivity);
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start
    ).count();

    double slowest = 0;
    if (MPI_Reduce(&elapsed, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, mpi.comm()) != MPI_SUCCESS)
        throw std::runtime_error("Failed to reduce benchmark time");
    return slowest;
}
}

int main(int argc, char** argv)
{
    return heat::run(argc, argv, [](const heat::Environment& mpi)
    {
        constexpr heat::Problem problem {128, 128, 20, {1, 0, 0, 0}};
        constexpr heat::scalar conductivity = 5;
        constexpr auto epsilon = std::numeric_limits<heat::scalar>::epsilon();
        constexpr heat::LinearControls controls {
            4096, std::max(heat::scalar(1e-12), 8 * epsilon),
            std::max(heat::scalar(1e-9), 128 * epsilon)
        };
        constexpr std::chrono::seconds cooldown {5};

        const double passive = timePass(problem, controls, mpi, conductivity);
        std::this_thread::sleep_for(cooldown);
        const double active = timePass(problem, controls, mpi, heat::Dual(conductivity, 0));
        if (mpi.rank() == 0)
        {
            std::cout << std::fixed << std::setprecision(3)
                      << mpi.sizeRank() << ',' << passive << ',' << active << '\n';
        }
        return EXIT_SUCCESS;
    });
}
