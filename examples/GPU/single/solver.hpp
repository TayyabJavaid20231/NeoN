// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/ad/scalar.hpp"
#include "NeoN/linearAlgebra/solver.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

#include <algorithm>
#include <array>
#include <limits>

namespace heat
{

using NeoN::localIdx;
using NeoN::scalar;
using Dual = NeoN::ad::Scalar;

struct Problem
{
    localIdx nx;
    localIdx ny;
    scalar heatSource;
    std::array<scalar, 4> boundaryTemperatures;
};

// Boundary order on the unit square is left, right, bottom, top.
inline constexpr Problem diffusionCase {32, 32, 20, {1, 0, 0, 0}};
inline constexpr scalar referenceConductivity = 5;
inline constexpr int cudaDeviceId = 0;

struct LinearControls
{
    int maxIterations = 4096;
    scalar solverTolerance = std::max(scalar(1e-12), 8 * std::numeric_limits<scalar>::epsilon());
    scalar residualTolerance = std::max(scalar(1e-9), 128 * std::numeric_limits<scalar>::epsilon());
};

template<typename Value>
struct Solution
{
    NeoN::Vector<Value> temperature; // Host copy of the cell-centred solution.
    scalar maxResidual;
};

class Solver
{
public:
    explicit Solver(const Problem& problem, const LinearControls& controls = {});

    NeoN::Vector<NeoN::Vec3> hostCentres() const;

    template<typename Value>
    Solution<Value> solve(Value conductivity) const;

private:
    Problem problem_;
    scalar residualTolerance_;
    NeoN::Executor exec_;
    NeoN::UnstructuredMesh mesh_;
    NeoN::la::Solver linearSolver_;
};

} // namespace heat
