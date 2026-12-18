// SPDX-License-Identifier: MIT

#include "solver.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace fs = std::filesystem;

namespace
{
using heat::Dual;
using heat::localIdx;
using heat::scalar;

heat::Problem readProblem(const fs::path& path)
{
    std::ifstream input(path);
    heat::Problem problem {};
    auto& [left, right, bottom, top] = problem.boundaryTemperatures;
    if (!(input >> problem.nx >> problem.ny >> problem.heatSource >> left >> right >> bottom >> top)
        || !(input >> std::ws).eof())
    {
        throw std::runtime_error("Invalid or missing " + path.string() + ". Run forwardSim first.");
    }
    if (problem.heatSource == 0)
    {
        throw std::runtime_error("Fitting uniform conductivity requires a nonzero heat source");
    }
    return problem;
}

std::vector<scalar> readReference(const fs::path& path, const NeoN::Vector<NeoN::Vec3>& centres)
{
    std::ifstream input(path);
    std::string line;
    if (!std::getline(input, line) || line != "x,y,T_reference")
    {
        throw std::runtime_error("Invalid or missing " + path.string() + ". Run forwardSim first.");
    }

    std::vector<scalar> values;
    values.reserve(centres.size());
    const auto points = centres.view();
    for (localIdx cell = 0; cell < centres.size(); ++cell)
    {
        if (!std::getline(input, line))
        {
            throw std::runtime_error("Reference field ended before cell " + std::to_string(cell));
        }
        std::istringstream row(line);
        scalar x, y, value;
        char comma1, comma2;
        if (!(row >> x >> comma1 >> y >> comma2 >> value) || comma1 != ',' || comma2 != ','
            || !(row >> std::ws).eof() || !std::isfinite(value)
            || x != points[cell][0] || y != points[cell][1])
        {
            throw std::runtime_error("Invalid reference row at cell " + std::to_string(cell));
        }
        values.push_back(value);
    }
    if (std::getline(input, line) || !input.eof() || input.bad())
    {
        throw std::runtime_error("Unexpected data or read failure after the reference field");
    }
    return values;
}

struct Objective
{
    scalar loss = 0;
    scalar gradient = 0;
    scalar curvature = 0;
};

template<typename Value>
Objective objective(const NeoN::Vector<Value>& temperature, const std::vector<scalar>& reference)
{
    Objective result;
    const auto values = temperature.view();
    for (localIdx cell = 0; cell < temperature.size(); ++cell)
    {
        if constexpr (std::is_same_v<Value, Dual>)
        {
            const scalar error = values[cell].value() - reference[cell];
            const scalar sensitivity = values[cell].deriv(0);
            result.loss += error * error;
            result.gradient += error * sensitivity;
            result.curvature += sensitivity * sensitivity;
        }
        else
        {
            const scalar error = values[cell] - reference[cell];
            result.loss += error * error;
        }
    }
    const auto count = static_cast<scalar>(temperature.size());
    result.loss /= 2 * count;
    result.gradient /= count;
    result.curvature /= count;
    if (!std::isfinite(result.loss) || !std::isfinite(result.gradient)
        || !std::isfinite(result.curvature))
    {
        throw std::runtime_error("Non-finite conductivity objective");
    }
    return result;
}

std::ofstream openOutput(const fs::path& path)
{
    std::ofstream output(path);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << std::setprecision(std::numeric_limits<scalar>::max_digits10);
    return output;
}

void writeFit(
    const fs::path& path, const NeoN::Vector<NeoN::Vec3>& centres,
    const NeoN::Vector<Dual>& temperature, const std::vector<scalar>& reference
)
{
    auto output = openOutput(path);
    output << "x,y,T_reference,T_fit,dT_dk\n";
    const auto points = centres.view();
    const auto values = temperature.view();
    for (localIdx cell = 0; cell < temperature.size(); ++cell)
    {
        output << points[cell][0] << ',' << points[cell][1] << ',' << reference[cell] << ','
               << values[cell].value() << ',' << values[cell].deriv(0) << '\n';
    }
    output.close();
}
}

int main()
{
    constexpr scalar initialConductivity = 1.244741;
    constexpr scalar lossTolerance = 1e-10;
    constexpr int maxIterations = 25;
    constexpr int maxTrials = 12;
    constexpr scalar maxLogStep = 1;
    constexpr scalar armijo = 1e-4;
    const fs::path results = "results";

    try
    {
        const auto problem = readProblem(results / "case.txt");
        const Kokkos::ScopeGuard runtime(
            Kokkos::InitializationSettings().set_device_id(heat::cudaDeviceId)
        );
        const heat::Solver solver(problem);
        const auto centres = solver.hostCentres();
        const auto reference = readReference(results / "reference.csv", centres);
        auto history = openOutput(results / "history.csv");
        history << "iteration,k,loss,d_loss_d_k,max_linear_residual\n";

        scalar theta = std::log(initialConductivity);
        for (int iteration = 0; iteration < maxIterations; ++iteration)
        {
            const scalar conductivity = std::exp(theta);
            const auto active = solver.solve(Dual(conductivity, 0));
            const auto [loss, gradient, curvature] = objective(active.temperature, reference);
            history << iteration << ',' << conductivity << ',' << loss << ',' << gradient << ','
                    << active.maxResidual << '\n';

            const bool converged = loss <= lossTolerance;
            if (converged || iteration + 1 == maxIterations)
            {
                writeFit(results / "fit.csv", centres, active.temperature, reference);
                auto summary = openOutput(results / "summary.csv");
                summary << "iterations,k_initial,k_fitted,loss,converged,cuda_device\n"
                        << iteration + 1 << ',' << initialConductivity << ',' << conductivity << ','
                        << loss << ',' << converged << ',' << heat::cudaDeviceId << '\n';
                summary.close();
                history.close();
                std::cout << (converged ? "Converged" : "Reached iteration limit") << " after "
                          << iteration + 1 << " evaluations on CUDA device " << heat::cudaDeviceId
                          << " at k=" << conductivity << ", loss=" << loss << '\n';
                return converged ? EXIT_SUCCESS : EXIT_FAILURE;
            }

            // Gauss–Newton gradient and curvature in log(k).
            const scalar logGradient = conductivity * gradient;
            const scalar logCurvature = conductivity * conductivity * curvature;
            if (!std::isfinite(logGradient) || !std::isfinite(logCurvature) || logCurvature <= 0
                || logGradient == 0)
            {
                throw std::runtime_error("Invalid log-conductivity gradient or curvature");
            }

            scalar step = std::clamp(-logGradient / logCurvature, -maxLogStep, maxLogStep);
            bool accepted = false;
            for (int trial = 0; trial < maxTrials; ++trial)
            {
                const auto candidate = solver.solve(std::exp(theta + step));
                const scalar candidateLoss = objective(candidate.temperature, reference).loss;
                if (candidateLoss <= loss + armijo * logGradient * step)
                {
                    theta += step;
                    accepted = true;
                    break;
                }
                step *= scalar(0.5);
            }
            if (!accepted)
            {
                throw std::runtime_error("Conductivity line search exhausted its trial steps");
            }
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "dualSim failed (" << results << "): " << error.what() << '\n';
    }
    return EXIT_FAILURE;
}
