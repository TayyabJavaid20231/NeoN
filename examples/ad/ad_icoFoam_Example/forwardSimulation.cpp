// SPDX-FileCopyrightText: 2026 NeoN authors
// SPDX-License-Identifier: MIT

#include "lidDrivenCavity.hpp"
#include "NeoN/core/initialization.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>

// Also compile the active interface, although this driver runs only passive values.
template cavityExample::Result<NeoN::ad::Scalar> cavityExample::simulate<NeoN::ad::Scalar>(
    const cavityExample::Config&, NeoN::ad::Scalar, NeoN::ad::Scalar,
    const cavityExample::Progress&, const cavityExample::SnapshotCallback<NeoN::ad::Scalar>&);

namespace
{
namespace fs = std::filesystem;
using cavityExample::scalar;

// User setting: save every N physical time steps; 0 saves only the final step.
constexpr int writeEvery = 10;
static_assert(writeEvery >= 0, "writeEvery must be nonnegative");

struct Options
{
    cavityExample::Config config;
    scalar viscosity = scalar(0.01);
    scalar lidSpeed = 1;
    fs::path output = "results/forwardSim";
    int writeInterval = writeEvery;
    int cooldownMs = 500;
};

int integer(const std::string& text)
{
    size_t end = 0;
    const int value = std::stoi(text, &end);
    if (end != text.size()) throw std::invalid_argument("Invalid integer: " + text);
    return value;
}

scalar number(const std::string& text)
{
    size_t end = 0;
    const scalar value = static_cast<scalar>(std::stod(text, &end));
    if (end != text.size() || !std::isfinite(value))
        throw std::invalid_argument("Invalid finite number: " + text);
    return value;
}

Options parse(int argc, char** argv)
{
    Options options;
    for (int i = 1; i < argc; ++i)
    {
        const std::string key = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("Missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--cells") options.config.nx = options.config.ny = integer(value);
        else if (key == "--steps") options.config.steps = integer(value);
        else if (key == "--dt") options.config.dt = number(value);
        else if (key == "--nu") options.viscosity = number(value);
        else if (key == "--lid-speed") options.lidSpeed = number(value);
        else if (key == "--correctors") options.config.correctors = integer(value);
        else if (key == "--output") options.output = value;
        else if (key == "--write-every") options.writeInterval = integer(value);
        else if (key == "--cooldown-ms") options.cooldownMs = integer(value);
        else throw std::invalid_argument("Unknown option: " + key);
    }
    if (options.cooldownMs < 0) throw std::invalid_argument("Cooldown must be nonnegative");
    if (options.writeInterval < 0) throw std::invalid_argument("Write interval must be nonnegative");
    return options;
}

std::ofstream outputFile(const fs::path& path)
{
    std::ofstream stream;
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(path);
    stream << std::setprecision(std::numeric_limits<scalar>::max_digits10);
    return stream;
}

void saveSnapshot(const Options& options, const cavityExample::Snapshot<scalar>& result)
{
    const auto& config = options.config;
    const auto& current = result.step;
    std::ostringstream name;
    name << "step_" << std::setfill('0') << std::setw(6) << current.step;
    const auto u = result.velocity.view();
    const auto p = result.pressure.view();
    const auto xyz = result.centres.view();
    const auto div = result.divergence.view();
    auto csv = outputFile(options.output / (name.str() + ".csv"));
    csv << "step,time,cell,i,j,x,y,z,u,v,w,p,div_phi\n";
    for (NeoN::localIdx cell = 0; cell < result.velocity.size(); ++cell)
        csv << current.step << ',' << current.time << ',' << cell << ',' << cell % config.nx
            << ',' << cell / config.nx << ',' << xyz[cell][0] << ',' << xyz[cell][1]
            << ',' << xyz[cell][2]
            << ',' << u[cell][0] << ',' << u[cell][1] << ',' << u[cell][2]
            << ',' << p[cell] << ',' << div[cell] << '\n';
    csv.close();

    auto vtk = outputFile(options.output / (name.str() + ".vtk"));
    vtk << "# vtk DataFile Version 3.0\n2D lid-driven cavity: step " << current.step
        << ", time " << current.time << "\nASCII\nDATASET STRUCTURED_POINTS\nDIMENSIONS "
        << config.nx + 1 << ' ' << config.ny + 1
        << " 2\nORIGIN 0 0 0\nSPACING " << scalar(1) / config.nx << ' '
        << scalar(1) / config.ny << ' ' << scalar(1) / config.nx
        << "\nCELL_DATA " << result.velocity.size()
        << "\nVECTORS velocity double\n";
    for (NeoN::localIdx cell = 0; cell < result.velocity.size(); ++cell)
        vtk << u[cell][0] << ' ' << u[cell][1] << ' ' << u[cell][2] << '\n';
    vtk << "SCALARS pressure double 1\nLOOKUP_TABLE default\n";
    for (NeoN::localIdx cell = 0; cell < result.pressure.size(); ++cell) vtk << p[cell] << '\n';
    vtk << "SCALARS div_phi double 1\nLOOKUP_TABLE default\n";
    for (NeoN::localIdx cell = 0; cell < result.divergence.size(); ++cell) vtk << div[cell] << '\n';
    vtk.close();
}

void saveSummary(const Options& options, const cavityExample::StepInfo& final)
{
    const auto& config = options.config;
    auto summary = outputFile(options.output / "summary.csv");
    summary << "nx,ny,nz,depth,final_step,final_time,dt,nu,lid_speed,Re,correctors,write_every,max_div_phi,max_cell_Courant\n"
            << config.nx << ',' << config.ny << ",1," << scalar(1) / config.nx
            << ',' << final.step << ',' << final.time
            << ',' << config.dt << ',' << options.viscosity << ',' << options.lidSpeed
            << ',' << std::abs(options.lidSpeed) / options.viscosity << ',' << config.correctors
            << ',' << options.writeInterval << ',' << final.maxDivergence << ',' << final.maxCourant << '\n';
    summary.close();
}
} // namespace

int main(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--help")
        {
            std::cout << "Usage: cavityForward [--cells 32] [--steps 1000] [--dt 0.01]\n"
                         "  [--nu 0.01] [--lid-speed 1] [--correctors 2]\n"
                         "  [--output results/forwardSim] [--write-every N] [--cooldown-ms 500]\n"
                         "Default write interval: " << writeEvery << " steps; 0 writes only the final step.\n"
                         "Pauses every 25 steps; --cooldown-ms 0 disables these pauses.\n";
            return 0;
        }

    Options options;
    try { options = parse(argc, argv); }
    catch (const std::exception& error)
    {
        std::cerr << "cavityForward: " << error.what() << '\n';
        return 1;
    }
    NeoN::initialize(argc, argv);
    int status = 0;
    try
    {
        fs::create_directories(options.output);
        std::cout << "Passive 2D lid-driven cavity: " << options.config.nx << 'x' << options.config.ny
                  << ", steps=" << options.config.steps << ", dt=" << options.config.dt
                  << ", nu=" << options.viscosity << ", lid=" << options.lidSpeed << '\n';
        auto result = cavityExample::simulate<scalar>(
            options.config, options.viscosity, options.lidSpeed,
            [&](const cavityExample::StepInfo& info)
            {
                if (info.step == 1 || info.step % 100 == 0 || info.step == options.config.steps)
                    std::cout << "step=" << info.step << ", time=" << info.time
                              << ", max|div(phi)|=" << info.maxDivergence
                              << ", cell Co=" << info.maxCourant << std::endl;
                if (options.cooldownMs && info.step % 25 == 0 && info.step < options.config.steps)
                    std::this_thread::sleep_for(std::chrono::milliseconds(options.cooldownMs));
            },
            [&](const cavityExample::Snapshot<scalar>& state)
            {
                if ((options.writeInterval > 0 && state.step.step % options.writeInterval == 0)
                    || state.step.step == options.config.steps)
                    saveSnapshot(options, state);
            }
        );
        saveSummary(options, result.finalStep);
        std::cout << "Saved final step " << result.finalStep.step << " (time="
                  << result.finalStep.time << ") to " << fs::absolute(options.output) << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << "cavityForward: " << error.what() << '\n';
        status = 1;
    }
    NeoN::finalize();
    return status;
}
