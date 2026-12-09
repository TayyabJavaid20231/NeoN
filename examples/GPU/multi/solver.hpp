// SPDX-License-Identifier: MIT

#pragma once

#include <Kokkos_Core.hpp>

#include "NeoN/ad/scalar.hpp"
#include "NeoN/core/mpi/environment.hpp"
#include "NeoN/linearAlgebra/solver.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace heat
{
using NeoN::localIdx;
using NeoN::scalar;
using Dual = NeoN::ad::Scalar;
using Environment = NeoN::mpi::Environment;
namespace fs = std::filesystem;

struct Problem
{
    localIdx nx;
    localIdx ny;
    scalar heatSource;
    std::array<scalar, 4> boundaryTemperatures;
};

struct LinearControls
{
    int maxIterations;
    scalar solverTolerance;
    scalar residualTolerance;
};

template<typename Value>
struct Solution
{
    NeoN::Vector<Value> temperature;
    scalar maxResidual;
};

class Solver
{
public:
    Solver(const Problem& problem, const LinearControls& controls, const Environment& mpi);

    template<typename Value>
    Solution<Value> solve(Value conductivity) const;

    localIdx globalCell(localIdx cell) const;
    std::vector<scalar> gather(std::span<const scalar> values) const;

private:
    Problem problem_;
    scalar residualTolerance_;
    Environment mpi_;
    NeoN::Executor exec_;
    NeoN::UnstructuredMesh mesh_;
    NeoN::la::Solver linearSolver_;
};

std::ofstream openOutput(const fs::path& path);
std::array<scalar, 2> cellCentre(const Problem& problem, localIdx globalCell);

template<typename Work>
int run(int argc, char** argv, Work work)
{
    const NeoN::mpi::Init runtime(argc, argv);
    const Environment mpi;
    try
    {
        Kokkos::InitializationSettings settings;
        settings.set_num_threads(1);
        if (Kokkos::num_devices() != 1)
            throw std::runtime_error("Expected exactly one visible CUDA device per MPI rank");
        settings.set_device_id(0);
        const Kokkos::ScopeGuard kokkos(settings);
        return work(mpi);
    }
    catch (const std::exception& error)
    {
        std::cerr << "Rank " << mpi.rank() << ": " << error.what() << std::endl;
        MPI_Abort(mpi.comm(), EXIT_FAILURE);
        return EXIT_FAILURE;
    }
}
}
