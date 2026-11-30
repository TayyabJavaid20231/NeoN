// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

// Infer one uniform conductivity from synthetic steady 2D temperature data:
//   -div(k grad(T)) = Q on [0,1]^2, T(left)=1, T(right,bottom,top)=0.
// A known, nonzero Q makes k identifiable despite the prescribed temperatures.
// Geometry, Q, and boundary values are passive. Only log(k) is seeded active.
// NeoN's dual linear solver performs implicit primal and tangent solves.
//
// From this file's folder (examples/ad/standalone/AD_2D_Diffusion):
//   cmake -S ../../../.. -B ../../../../build -DNeoN_WITH_GINKGO=ON -DNeoN_AD_N_DERIVATIVES=3
//   cmake --build ../../../../build --target AD_Heat_Diffusion_Implicit -j 4
//   ../../../../build/bin/AD_Heat_Diffusion_Implicit
// The optional argument selects the output directory (default: results).
// Each run deletes and recreates that directory, including previous animations.
// Files: parameters.csv, reference.csv, gradient_check.csv, history.csv,
//        active_0000.csv ... active_NNNN.csv, and summary.csv.
// Each active file is a converged steady solve at an optimization iterate;
// linear-solver iterations and rejected passive line-search trials are not saved.

#include "NeoN/ad/scalar.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/initialization.hpp"
#include "NeoN/dsl/implicit.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenLaplacian.hpp"
#include "NeoN/linearAlgebra/solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace
{
namespace fvcc = NeoN::finiteVolume::cellCentred;
namespace fs = std::filesystem;
using scalar = NeoN::scalar;
using Dual = NeoN::ad::Scalar;
constexpr NeoN::localIdx nx = 64;
constexpr NeoN::localIdx ny = 64;
constexpr NeoN::localIdx nCells = nx * ny;
constexpr scalar trueConductivity = 5;
constexpr scalar heatSource = 20;
constexpr scalar hotTemperature = 1;
constexpr scalar coldTemperature = 0;
constexpr unsigned int randomSeed = 2;
constexpr int maxUpdates = 100;
constexpr int maxBacktracks = 25;
const scalar lossTolerance = std::max(
    scalar(1e-10), scalar(1000) * std::numeric_limits<scalar>::epsilon()
        * std::numeric_limits<scalar>::epsilon()
);
static_assert(Dual::nDeriv >= 1, "At least one AD derivative slot is required");

scalar primal(scalar value) { return value; }
scalar primal(const Dual& value) { return value.value(); }

template<typename T>
scalar component(const T& value, int index)
{
    if constexpr (std::is_same_v<T, Dual>)
        return index == 0 ? value.value() : value.deriv(index - 1);
    else
        return value;
}

std::ofstream outputFile(const fs::path& path)
{
    std::ofstream stream;
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(path);
    stream << std::setprecision(std::numeric_limits<scalar>::max_digits10);
    return stream;
}

NeoN::Dictionary solverSettings()
{
    const scalar tolerance = std::max(scalar(1e-13), std::numeric_limits<scalar>::epsilon());
    return {
        {"solver", std::string("Ginkgo")}, {"type", std::string("solver::Cg")},
        {"criteria", NeoN::Dictionary {
            {"iteration", int(4 * nCells)}, {"relative_residual_norm", tolerance}
        }}
    };
}

class HeatProblem
{
public:
    HeatProblem()
        : exec_(NeoN::SerialExecutor {}), mesh_(NeoN::create2DUniformMesh(exec_, nx, ny)),
          // Cache coordinates before GeometryScheme releases the original mesh centres.
          centres_(mesh_.cellCenters().copyToHost()), solver_(exec_, solverSettings())
    {}

    const NeoN::Vector<NeoN::Vec3>& centres() const { return centres_; }

    template<typename T>
    NeoN::Vector<T> solve(T conductivity, scalar source = heatSource) const
    {
        if (!std::isfinite(primal(conductivity)) || primal(conductivity) <= 0)
            throw std::invalid_argument("Heat solve requires finite positive conductivity");
        std::vector<fvcc::VolumeBoundary<T>> bcs;
        for (NeoN::localIdx patch = 0; patch < 4; ++patch)
        {
            bcs.emplace_back(mesh_, NeoN::Dictionary {
                {"type", std::string("fixedValue")},
                {"fixedValue", T(patch == 0 ? hotTemperature : coldTemperature)}
            }, patch);
        }
        fvcc::VolumeField<T> temperature(exec_, "T", mesh_, bcs);
        NeoN::fill(temperature.internalVector(), T(0));
        temperature.correctBoundaryConditions();
        fvcc::SurfaceField<T> gamma(
            exec_, "k", mesh_, fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<T>>(mesh_)
        );
        NeoN::fill(gamma.internalVector(), conductivity);
        NeoN::fill(gamma.boundaryData().value(), conductivity);
        auto lap = scalar(-1) * NeoN::dsl::imp::laplacian(gamma, temperature);
        lap.read(NeoN::TokenList {
            std::string("Gauss"), std::string("linear"), std::string("uncorrected")
        });
        auto system = NeoN::la::createEmptyLinearSystem<T>(mesh_);
        lap.implicitOperation(system);
        const auto volumes = mesh_.cellVolumes().view();
        for (NeoN::localIdx row = 0; row < nCells; ++row)
            system.rhs().view()[row] += T(source * volumes[row]);

        // The same call handles scalar and dual systems. AD never traverses CG iterations.
        solver_.solve(system, temperature.internalVector());
        checkResidual(system, temperature.internalVector());
        return temperature.internalVector();
    }

private:
    template<typename T>
    void checkResidual(const NeoN::la::LinearSystem<T>& system, const NeoN::Vector<T>& x) const
    {
        // Direct views are valid here because this example always uses SerialExecutor.
        constexpr int count = std::is_same_v<T, Dual> ? Dual::nDeriv + 1 : 1;
        std::array<scalar, count> residualNorm {}, rhsNorm {};
        const auto matrix = system.matrix().view();
        const auto rhs = system.rhs().view();
        const auto values = x.view();
        for (NeoN::localIdx row = 0; row < nCells; ++row)
        {
            T residual = -rhs[row];
            for (auto entry = matrix.sparsity.rowOffs[row];
                 entry < matrix.sparsity.rowOffs[row + 1]; ++entry)
                residual += matrix.values[entry] * values[matrix.sparsity.colIdxs[entry]];
            for (int c = 0; c < count; ++c)
            {
                const scalar r = component(residual, c);
                const scalar b = component(rhs[row], c);
                if (!std::isfinite(r) || !std::isfinite(b) || !std::isfinite(component(values[row], c)))
                    throw std::runtime_error("Heat solve produced a non-finite value or derivative");
                residualNorm[c] = std::max(residualNorm[c], std::abs(r));
                rhsNorm[c] = std::max(rhsNorm[c], std::abs(b));
            }
        }
        const scalar tolerance = std::max(scalar(1e-10), scalar(100) * std::numeric_limits<scalar>::epsilon());
        for (int c = 0; c < count; ++c)
        {
            if (residualNorm[c] > tolerance * (1 + rhsNorm[c]))
            {
                std::ostringstream message;
                message << "Heat solve component " << c << " did not converge; residual="
                        << residualNorm[c] << ", limit=" << tolerance * (1 + rhsNorm[c]);
                throw std::runtime_error(message.str());
            }
        }
    }

    const NeoN::Executor exec_;
    NeoN::UnstructuredMesh mesh_;
    NeoN::Vector<NeoN::Vec3> centres_;
    NeoN::la::Solver solver_;
};

template<typename T>
T loss(const NeoN::Vector<T>& temperature, const NeoN::Vector<scalar>& reference)
{
    T sum(0);
    for (NeoN::localIdx cell = 0; cell < nCells; ++cell)
    {
        const T error = temperature.view()[cell] - reference.view()[cell];
        sum += error * error;
    }
    return sum / scalar(2 * nCells);
}

void saveReference(
    const fs::path& directory, const HeatProblem& problem,
    const NeoN::Vector<scalar>& reference, const NeoN::Vector<scalar>& harmonic
)
{
    auto out = outputFile(directory / "reference.csv");
    out << "cell,i,j,x,y,T_reference,T_harmonic\n";
    for (NeoN::localIdx cell = 0; cell < nCells; ++cell)
    {
        const auto p = problem.centres().view()[cell];
        out << cell << ',' << cell % nx << ',' << cell / nx << ',' << p[0] << ',' << p[1]
            << ',' << reference.view()[cell] << ',' << harmonic.view()[cell] << '\n';
    }
    out.close();
}

void saveActive(
    const fs::path& directory, int iteration, scalar conductivity, const HeatProblem& problem,
    const NeoN::Vector<Dual>& temperature, const NeoN::Vector<scalar>& reference
)
{
    std::ostringstream filename;
    filename << "active_" << std::setfill('0') << std::setw(4) << iteration << ".csv";
    auto out = outputFile(directory / filename.str());
    out << "cell,i,j,x,y,k,T,T_reference,error,dT_dk,dT_dlog_k\n";
    for (NeoN::localIdx cell = 0; cell < nCells; ++cell)
    {
        const auto p = problem.centres().view()[cell];
        const auto t = temperature.view()[cell];
        out << cell << ',' << cell % nx << ',' << cell / nx << ',' << p[0] << ',' << p[1]
            << ',' << conductivity << ',' << t.value() << ',' << reference.view()[cell]
            << ',' << t.value() - reference.view()[cell]
            << ',' << t.deriv(0) / conductivity << ',' << t.deriv(0) << '\n';
    }
    out.close();
}

void checkGradient(
    const fs::path& directory, const HeatProblem& problem, scalar k,
    const NeoN::Vector<Dual>& temperature, const NeoN::Vector<scalar>& reference,
    const NeoN::Vector<scalar>& harmonic, const Dual& objective
)
{
    const scalar h = std::cbrt(std::numeric_limits<scalar>::epsilon()) * k;
    const scalar fd = (loss(problem.solve(k + h), reference)
                       - loss(problem.solve(k - h), reference)) / (2 * h);
    scalar identityError = 0;
    scalar identityScale = 0;
    scalar analyticGradient = 0;
    for (NeoN::localIdx cell = 0; cell < nCells; ++cell)
    {
        const auto t = temperature.view()[cell];
        // T = T_harmonic + W/k with fixed geometry, Q, and boundary temperatures.
        const scalar derivative = -(t.value() - harmonic.view()[cell]);
        identityError = std::max(identityError, std::abs(t.deriv(0) - derivative));
        identityScale = std::max(identityScale, std::abs(derivative));
        analyticGradient += (t.value() - reference.view()[cell]) * derivative / scalar(nCells);
    }
    const scalar ad = objective.deriv(0) / k;
    auto out = outputFile(directory / "gradient_check.csv");
    out << "k,loss,AD_dL_dk,FD_dL_dk,AD_dL_dlog_k,analytic_dL_dlog_k,max_temperature_identity_error\n"
        << k << ',' << objective.value() << ',' << ad << ',' << fd << ','
        << objective.deriv(0) << ',' << analyticGradient << ',' << identityError << '\n';
    out.close();
    const scalar tolerance = std::max(scalar(1e-7), scalar(500) * std::numeric_limits<scalar>::epsilon());
    if (!std::isfinite(fd) || std::abs(ad - fd) > tolerance * (1 + std::abs(fd))
        || identityError > tolerance * (1 + identityScale)
        || std::abs(objective.deriv(0) - analyticGradient) > tolerance * (1 + std::abs(analyticGradient)))
        throw std::runtime_error("Initial AD gradient failed the finite-difference or analytic check");
    std::printf("Gradient check passed: dL/dk AD=%.8e, FD=%.8e\n", double(ad), double(fd));
}

int run(const fs::path& directory)
{
    const auto target = fs::weakly_canonical(fs::absolute(directory));
    for (auto parent = fs::canonical(fs::current_path());; parent = parent.parent_path())
    {
        if (target == parent)
            throw std::runtime_error("Output directory cannot be the current directory or a parent: " + directory.string());
        if (parent == parent.root_path()) break;
    }
    if (fs::is_symlink(fs::symlink_status(directory)))
        throw std::runtime_error("Output directory cannot be a symbolic link: " + directory.string());
    if (fs::exists(directory) && !fs::is_directory(directory))
        throw std::runtime_error("Output path is not a directory: " + directory.string());
    fs::remove_all(directory);
    fs::create_directories(directory);
    HeatProblem problem;
    const auto reference = problem.solve(trueConductivity);
    const auto harmonic = problem.solve(trueConductivity, scalar(0));
    saveReference(directory, problem, reference, harmonic);

    std::mt19937 random(randomSeed);
    std::uniform_real_distribution<scalar> initialGuess(scalar(0.5), scalar(10));
    const scalar initialK = initialGuess(random);
    scalar theta = std::log(initialK);
    auto parameters = outputFile(directory / "parameters.csv");
    parameters << "parameter,value\nnx," << nx << "\nny," << ny
        << "\nreference_k," << trueConductivity << "\ninitial_k," << initialK
        << "\nsource_Q," << heatSource << "\nleft_T," << hotTemperature
        << "\nother_sides_T," << coldTemperature << "\nrandom_seed," << randomSeed
        << "\nmax_updates," << maxUpdates << "\nloss_tolerance," << lossTolerance << '\n';
    parameters.close();
    auto history = outputFile(directory / "history.csv");
    history << "iteration,k,loss,dL_dk,dL_dlog_k,learning_rate_from_previous\n";
    std::printf("%dx%d steady heat diffusion; reference k=%.6g; random initial k=%.6g\n",
                int(nx), int(ny), double(trueConductivity), double(initialK));
    std::printf("%-5s %14s %14s %14s\n", "iter", "k", "loss", "dL/dk");
    scalar previousStep = 0;
    for (int iteration = 0; iteration <= maxUpdates; ++iteration)
    {
        // Re-seed the current independent parameter; do not differentiate the optimizer.
        const Dual activeK = NeoN::exp(Dual(theta, 0));
        const scalar k = activeK.value();
        const auto temperature = problem.solve(activeK);
        const Dual objective = loss(temperature, reference);
        const scalar value = objective.value();
        const scalar gradient = objective.deriv(0);
        if (!std::isfinite(value) || !std::isfinite(gradient))
            throw std::runtime_error("Non-finite optimization loss or gradient");
        saveActive(directory, iteration, k, problem, temperature, reference);
        history << iteration << ',' << k << ',' << value << ',' << gradient / k
                << ',' << gradient << ',' << previousStep << '\n';
        history.flush();
        std::printf("%-5d %14.7e %14.7e %14.7e\n", iteration, double(k), double(value), double(gradient / k));
        if (iteration == 0)
            checkGradient(directory, problem, k, temperature, reference, harmonic, objective);

        const bool converged = value <= lossTolerance;
        if (converged || iteration == maxUpdates)
        {
            history.close();
            auto summary = outputFile(directory / "summary.csv");
            summary << "converged,updates,reference_k,recovered_k,relative_k_error,final_loss\n"
                << converged << ',' << iteration << ',' << trueConductivity << ',' << k << ','
                << std::abs(k - trueConductivity) / trueConductivity << ',' << value << '\n';
            summary.close();
            std::printf("%s: k=%.10g, loss=%.3e, updates=%d\nOutput: %s\n",
                        converged ? "CONVERGED" : "ITERATION LIMIT", double(k), double(value),
                        iteration, fs::absolute(directory).string().c_str());
            return converged ? 0 : 2;
        }
        if (gradient == 0)
            throw std::runtime_error("Zero loss gradient before convergence");

        // Gradient descent in log(k), with an Armijo line search. Limit the first
        // trial log-step to 0.5 to avoid extreme conductivity changes far from k*.
        scalar step = std::min(scalar(4), scalar(0.5) / std::abs(gradient));
        bool accepted = false;
        for (int attempt = 0; attempt < maxBacktracks; ++attempt)
        {
            const scalar candidateTheta = theta - step * gradient;
            const scalar candidateK = std::exp(candidateTheta);
            if (std::isfinite(candidateK) && candidateK > 0)
            {
                const scalar candidateLoss = loss(problem.solve(candidateK), reference);
                if (!std::isfinite(candidateLoss))
                    throw std::runtime_error("Line search produced a non-finite loss");
                if (candidateLoss <= value - scalar(1e-4) * step * gradient * gradient)
                {
                    theta = candidateTheta;
                    previousStep = step;
                    accepted = true;
                    break;
                }
            }
            step *= scalar(0.5);
        }
        if (!accepted)
            throw std::runtime_error("Gradient-descent line search exhausted its backtracking limit");
    }
    throw std::logic_error("Unreachable optimization state");
}
}

int main(int argc, char* argv[])
{
    if (argc > 2)
    {
        std::fprintf(stderr, "Usage: %s [output-directory]\n", argv[0]);
        return 1;
    }
    NeoN::initialize(argc, argv);
    int result = 1;
    try
    {
        result = run(argc == 2 ? fs::path(argv[1]) : fs::path("results"));
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "AD_Heat_Diffusion_Implicit: %s\n", error.what());
    }
    NeoN::finalize();
    return result;
}
