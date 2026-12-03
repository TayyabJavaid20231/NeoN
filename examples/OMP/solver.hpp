// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/ad/scalar.hpp"
#include "NeoN/linearAlgebra/solver.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

#include <array>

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
    Solver(const Problem& problem, const LinearControls& controls);

    int openMpThreads() const;
    const NeoN::Vector<NeoN::Vec3>& centres() const { return centres_; }

    template<typename Value>
    Solution<Value> solve(Value conductivity) const;

private:
    Problem problem_;
    scalar residualTolerance_;
    NeoN::Executor exec_;
    NeoN::UnstructuredMesh mesh_;
    NeoN::Vector<NeoN::Vec3> centres_;
    NeoN::la::Solver linearSolver_;
};
}
