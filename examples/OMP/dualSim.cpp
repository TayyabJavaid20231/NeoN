// SPDX-License-Identifier: MIT

#include "solver.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace std::chrono_literals;
using heat::Dual;
using heat::localIdx;
using heat::scalar;

namespace
{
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

std::vector<scalar> readReference(
    const fs::path& path, const NeoN::Vector<NeoN::Vec3>& centres
)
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
        line.clear();
        std::getline(input, line);
        std::istringstream row(line);
        scalar x, y, value;
        char comma1, comma2;
        if (!(row >> x >> comma1 >> y >> comma2 >> value) || comma1 != ',' || comma2 != ','
            || !(row >> std::ws).eof() || !std::isfinite(value)
            || x != points[cell][0] || y != points[cell][1])
        {
            throw std::runtime_error("Invalid reference data or mesh coordinates at cell " + std::to_string(cell));
        }
        values.push_back(value);
    }
    if (std::getline(input, line) || !input.eof())
    {
        throw std::runtime_error("Unexpected data after the reference temperature field");
    }
    return values;
}

template<typename Value>
Value loss(const NeoN::Vector<Value>& temperature, const std::vector<scalar>& reference)
{
    const auto values = temperature.view();
    Value sum(0);
    for (localIdx cell = 0; cell < temperature.size(); ++cell)
    {
        const Value error = values[cell] - Value(reference[cell]);
        sum += error * error;
    }
    return sum / Value(scalar(2) * temperature.size());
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
    auto file = openOutput(path);
    file << "x,y,T_reference,T_fit,dT_dk\n";
    const auto points = centres.view();
    const auto values = temperature.view();
    for (localIdx cell = 0; cell < temperature.size(); ++cell)
    {
        file << points[cell][0] << ',' << points[cell][1] << ',' << reference[cell] << ','
             << values[cell].value() << ',' << values[cell].deriv(0) << '\n';
    }
    file.close();
}
}

int main()
{
    constexpr heat::LinearControls linear {4096, 1e-12, 1e-9};
    constexpr int threads = 4;
    constexpr scalar initialConductivity = 1.244741;
    constexpr scalar lossTolerance = 1e-10;
    constexpr int maxIterations = 80;
    constexpr scalar learningRate = 4.0;
    constexpr int maxTrials = 16;
    constexpr scalar maxLogStep = 1.0;
    constexpr scalar armijo = 1e-4;
    constexpr scalar backtrackFactor = 0.5;
    constexpr auto processCooldown = 2s;
    constexpr auto iterationCooldown = 250ms;
    const fs::path results = fs::path(__FILE__).parent_path() / "results";

    try
    {
        const auto problem = readProblem(results / "case.txt");
        std::this_thread::sleep_for(processCooldown);
        omp_set_dynamic(0);
        //omp_set_num_threads(threads);
        const Kokkos::ScopeGuard runtime(Kokkos::InitializationSettings().set_num_threads(threads));
        const heat::Solver solver(problem, linear);
        if (solver.openMpThreads() != threads)
        {
            throw std::runtime_error("Ginkgo did not start the requested OpenMP team");
        }
        std::cout << "Ginkgo OmpExecutor (" << threads << " threads)\n";

        const auto reference = readReference(results / "reference.csv", solver.centres());
        auto history = openOutput(results / "history.csv");
        history << "iteration,k,loss,d_loss_d_k,d_loss_d_log_k,max_linear_residual\n";
        scalar theta = std::log(initialConductivity);
        for (int iteration = 0; iteration < maxIterations; ++iteration)
        {
            const scalar conductivity = std::exp(theta);
            const auto active = solver.solve(Dual(conductivity, 0));
            const Dual objective = loss(active.temperature, reference);
            const scalar value = objective.value();
            const scalar gradient = objective.deriv(0);
            const scalar logGradient = conductivity * gradient;
            if (!std::isfinite(value) || !std::isfinite(gradient) || !std::isfinite(logGradient))
            {
                throw std::runtime_error("Non-finite loss or conductivity gradient");
            }
            history << iteration << ',' << conductivity << ',' << value << ',' << gradient << ','
                    << logGradient << ',' << active.maxResidual << '\n';

            const bool converged = value <= lossTolerance;
            if (converged || iteration + 1 == maxIterations)
            {
                writeFit(results / "fit.csv", solver.centres(), active.temperature, reference);
                auto summary = openOutput(results / "summary.csv");
                summary << "iterations,k_initial,k_fitted,loss,converged,omp_threads\n"
                        << iteration + 1 << ',' << initialConductivity << ',' << conductivity << ','
                        << value << ',' << converged << ',' << threads << '\n';
                summary.close();
                history.close();
                std::cout << (converged ? "Converged" : "Reached iteration limit") << " after "
                          << iteration + 1 << " evaluations, k=" << conductivity << ", loss=" << value << '\n';
                return converged ? EXIT_SUCCESS : EXIT_FAILURE;
            }
            if (logGradient == 0)
            {
                throw std::runtime_error("Zero conductivity gradient before reaching the loss tolerance");
            }

            // Trial steps need only the passive temperature. Accepted iterations recompute AD.
            scalar rate = learningRate;
            bool accepted = false;
            for (int trial = 0; trial < maxTrials; ++trial)
            {
                const scalar step = -std::clamp(rate * logGradient, -maxLogStep, maxLogStep);
                const auto candidate = solver.solve(std::exp(theta + step));
                if (loss(candidate.temperature, reference) <= value + armijo * logGradient * step)
                {
                    theta += step;
                    accepted = true;
                    break;
                }
                rate *= backtrackFactor;
            }
            if (!accepted)
            {
                throw std::runtime_error("Armijo line search exhausted its trial steps");
            }
            std::this_thread::sleep_for(iterationCooldown);
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "dualSim failed (" << results << "): " << error.what() << '\n';
    }
    return EXIT_FAILURE;
}
