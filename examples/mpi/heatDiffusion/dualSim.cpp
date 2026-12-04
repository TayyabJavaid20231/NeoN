// SPDX-License-Identifier: MIT

#include "solver.hpp"

#include "NeoN/core/mpi/operators.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace
{
using namespace heat;
using namespace std::chrono_literals;

Problem readProblem(const fs::path& path)
{
    std::ifstream input(path);
    Problem problem {};
    auto& [left, right, bottom, top] = problem.boundaryTemperatures;
    if (!(input >> problem.nx >> problem.ny >> problem.heatSource >> left >> right >> bottom >> top)
        || !(input >> std::ws).eof())
        throw std::runtime_error("Invalid or missing " + path.string() + ". Run forwardSim first.");
    if (problem.heatSource == 0)
        throw std::runtime_error("Fitting uniform conductivity requires a nonzero heat source");
    return problem;
}

std::vector<scalar> readReference(const fs::path& path, const Problem& problem, const Environment& mpi)
{
    std::vector<scalar> values(problem.nx * problem.ny);
    if (mpi.rank() == 0)
    {
        std::ifstream input(path);
        std::string line;
        if (!std::getline(input, line) || line != "x,y,T_reference")
            throw std::runtime_error("Invalid or missing " + path.string() + ". Run forwardSim first.");

        for (localIdx cell = 0; cell < problem.nx * problem.ny; ++cell)
        {
            const auto [expectedX, expectedY] = cellCentre(problem, cell);
            scalar x, y;
            char comma1, comma2;
            if (!std::getline(input, line))
                throw std::runtime_error("Reference field ended before cell " + std::to_string(cell));
            std::istringstream row(line);
            constexpr auto tolerance = 8 * std::numeric_limits<scalar>::epsilon();
            if (!(row >> x >> comma1 >> y >> comma2 >> values[cell]) || comma1 != ',' || comma2 != ','
                || !(row >> std::ws).eof() || !std::isfinite(values[cell])
                || !(std::abs(x - expectedX) <= tolerance && std::abs(y - expectedY) <= tolerance))
                throw std::runtime_error("Invalid reference row at cell " + std::to_string(cell));
        }
        if (std::getline(input, line) || !input.eof())
            throw std::runtime_error("Unexpected data after the reference temperature field");
    }
    if (MPI_Bcast(values.data(), static_cast<int>(values.size()), NeoN::mpi::getType<scalar>(),
                  0, mpi.comm()) != MPI_SUCCESS)
        throw std::runtime_error("Failed to broadcast the reference temperature");

    return values;
}

template<typename Value>
std::array<scalar, 3> objective(
    const NeoN::Vector<Value>& temperature, const std::vector<scalar>& reference,
    const Solver& solver, const Environment& mpi
)
{
    // Sum half the squared error, its derivative, and the Gauss-Newton curvature.
    std::array<scalar, 3> terms {};
    const auto values = temperature.view();
    for (localIdx cell = 0; cell < temperature.size(); ++cell)
    {
        const auto error = values[cell] - Value(reference[solver.globalCell(cell)]);
        if constexpr (std::is_same_v<Value, Dual>)
        {
            terms[0] += scalar(0.5) * error.value() * error.value();
            terms[1] += error.value() * error.deriv(0);
            terms[2] += error.deriv(0) * error.deriv(0);
        }
        else
        {
            terms[0] += scalar(0.5) * error * error;
        }
    }
    constexpr int count = std::is_same_v<Value, Dual> ? 3 : 1;
    if (MPI_Allreduce(MPI_IN_PLACE, terms.data(), count, NeoN::mpi::getType<scalar>(),
                      MPI_SUM, mpi.comm()) != MPI_SUCCESS)
        throw std::runtime_error("Failed to reduce the conductivity objective");
    for (auto& term : terms)
    {
        term /= static_cast<scalar>(reference.size());
        if (!std::isfinite(term)) throw std::runtime_error("Non-finite conductivity objective");
    }
    return terms;
}

void writeFit(
    const fs::path& path, const Problem& problem, const Solver& solver, const Environment& mpi,
    const std::vector<scalar>& reference, const NeoN::Vector<Dual>& temperature
)
{
    std::vector<scalar> primal(temperature.size()), derivative(temperature.size());
    const auto values = temperature.view();
    for (localIdx cell = 0; cell < temperature.size(); ++cell)
    {
        primal[cell] = values[cell].value();
        derivative[cell] = values[cell].deriv(0);
    }
    const auto fit = solver.gather(primal);
    const auto sensitivity = solver.gather(derivative);
    if (mpi.rank() == 0)
    {
        auto output = openOutput(path);
        output << "x,y,T_reference,T_fit,dT_dk\n";
        for (localIdx cell = 0; cell < problem.nx * problem.ny; ++cell)
        {
            const auto [x, y] = cellCentre(problem, cell);
            output << x << ',' << y << ',' << reference[cell] << ',' << fit[cell] << ','
                   << sensitivity[cell] << '\n';
        }
        output.close();
    }
}
}

int main(int argc, char** argv)
{
    return heat::run(argc, argv, [](const heat::Environment& mpi)
    {
        constexpr auto epsilon = std::numeric_limits<scalar>::epsilon();
        constexpr LinearControls controls {
            4096, std::max(scalar(1e-12), 8 * epsilon), std::max(scalar(1e-9), 128 * epsilon)
        };
        constexpr scalar initialConductivity = 1.244741;
        constexpr scalar lossTolerance = 1e-10;
        constexpr int maxIterations = 25;
        constexpr int maxTrials = 12;
        constexpr scalar maxLogStep = 1;
        constexpr scalar armijo = 1e-4;
        constexpr auto iterationCooldown = 250ms;
        const fs::path results = "results";

        const auto problem = readProblem(results / "case.txt");
        const Solver solver(problem, controls, mpi);
        const auto reference = readReference(results / "reference.csv", problem, mpi);
        const bool root = mpi.rank() == 0;
        std::ofstream history;
        if (root)
        {
            history = openOutput(results / "history.csv");
            history << "iteration,k,loss,d_loss_d_k,max_linear_residual\n";
        }

        scalar theta = std::log(initialConductivity);
        for (int iteration = 0; iteration < maxIterations; ++iteration)
        {
            const scalar k = std::exp(theta);
            const auto active = solver.solve(Dual(k, 0));
            const auto [loss, gradient, curvature] = objective(active.temperature, reference, solver, mpi);
            if (root)
                history << iteration << ',' << k << ',' << loss << ',' << gradient << ','
                        << active.maxResidual << '\n';

            const bool converged = loss <= lossTolerance;
            if (converged || iteration + 1 == maxIterations)
            {
                writeFit(results / "fit.csv", problem, solver, mpi, reference, active.temperature);
                if (root)
                {
                    auto summary = openOutput(results / "summary.csv");
                    summary << "iterations,k_initial,k_fitted,loss,converged,ranks\n"
                            << iteration + 1 << ',' << initialConductivity << ',' << k << ','
                            << loss << ',' << converged << ',' << mpi.sizeRank() << '\n';
                    summary.close();
                    history.close();
                    std::cout << (converged ? "Converged" : "Reached iteration limit") << " at k=" << k
                              << ", loss=" << loss << " after " << iteration + 1 << " evaluations\n";
                }
                return converged ? EXIT_SUCCESS : EXIT_FAILURE;
            }

            // In log(k), the derivative and Gauss-Newton curvature are k*dL/dk and k^2*J^T*J/N.
            const scalar logGradient = k * gradient;
            const scalar logCurvature = k * k * curvature;
            if (!(logCurvature > 0) || !std::isfinite(logCurvature) || !std::isfinite(logGradient))
                throw std::runtime_error("Invalid log-conductivity curvature or gradient");

            scalar step = std::clamp(-logGradient / logCurvature, -maxLogStep, maxLogStep);
            bool accepted = false;
            for (int trial = 0; trial < maxTrials; ++trial)
            {
                const auto candidate = solver.solve(std::exp(theta + step));
                const auto candidateLoss = objective(candidate.temperature, reference, solver, mpi)[0];
                if (candidateLoss <= loss + armijo * logGradient * step)
                {
                    theta += step;
                    accepted = true;
                    break;
                }
                step *= scalar(0.5);
            }
            if (!accepted) throw std::runtime_error("Conductivity line search exhausted its trial steps");
            std::this_thread::sleep_for(iterationCooldown);
        }
        return EXIT_FAILURE;
    });
}
