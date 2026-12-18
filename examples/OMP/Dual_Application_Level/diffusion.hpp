// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "NeoN/ad/designVariables.hpp"
#include "NeoN/ad/scalar.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/dsl/implicit.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/linearAlgebra/solver.hpp"
#include "NeoN/mesh/unstructured/uniformMeshDataGenerator.hpp"

namespace applicationWidthExample
{

template<int Width>
void solveDiffusion(const NeoN::Executor& exec)
{
    using namespace NeoN;
    namespace fv = finiteVolume::cellCentred;
    using Active = ad::ScalarFor<Width>;
    constexpr int width = Active::nDeriv;

    const auto mesh = create2DUniformMesh(exec, 8, 8);

    ad::DesignVariables<scalar, width> variables;
    const auto conductivity = variables.declare("conductivity", scalar(2));
    Active source(scalar(5));
    for (int slot = 1; slot < width; ++slot)
    {
        source += scalar(slot + 1) * variables.declare("source_" + std::to_string(slot), scalar(0));
    }

    std::vector<fv::VolumeBoundary<Active>> temperatureBoundaries;
    for (localIdx patch = 0; patch < mesh.nBoundaries(); ++patch)
    {
        temperatureBoundaries.emplace_back(
            mesh, Dictionary {{"type", std::string("fixedValue")}, {"fixedValue", Active(0)}}, patch
        );
    }
    fv::VolumeField<Active> temperature(exec, "T", mesh, temperatureBoundaries);
    fill(temperature.internalVector(), Active(0));
    temperature.correctBoundaryConditions();

    fv::SurfaceField<Active> gamma(
        exec, "conductivity", mesh, fv::createCalculatedBCs<fv::SurfaceBoundary<Active>>(mesh)
    );
    fill(gamma.internalVector(), conductivity);
    fill(gamma.boundaryData().value(), conductivity);

    auto system = la::createEmptyLinearSystem<Active>(mesh);
    auto diffusion = -1.0 * dsl::imp::laplacian(gamma, temperature);
    diffusion.read(TokenList {
        std::string("Gauss"), std::string("linear"), std::string("uncorrected")
    });
    diffusion.implicitOperation(system);

    const auto rhs = system.rhs().view();
    const auto volumes = mesh.cellVolumes().view();
    parallelFor(
        exec, {0, mesh.nCells()},
        NEON_LAMBDA(localIdx cell) { rhs[cell] += source * volumes[cell]; },
        "addHeatSource"
    );

    const scalar tolerance = scalar(64) * std::numeric_limits<scalar>::epsilon();
    const la::Solver solver(exec, Dictionary {
        {"solver", std::string("Ginkgo")}, {"type", std::string("solver::Cg")},
        {"criteria", Dictionary {{"iteration", 1000}, {"relative_residual_norm", tolerance}}}
    });
    const auto stats = solver.solve(system, temperature.internalVector());
    if (stats.entries.size() != static_cast<std::size_t>(width) + 1)
    {
        throw std::runtime_error("Expected a solver report for the primal and each active direction");
    }

    const auto host = temperature.internalVector().copyToHost();
    const auto result = host.view()[mesh.nCells() / 2];
    if (!(result.value() > 0) || !std::isfinite(result.value()))
    {
        throw std::runtime_error("Expected a positive finite temperature");
    }

    // With zero Dirichlet temperatures, T is proportional to source / conductivity.
    std::cout << "Derivative slots " << width << "\nTemperature " << result.value() << '\n';
    for (int slot = 0; slot < width; ++slot)
    {
        const auto expected = slot == 0 ? -result.value() / conductivity.value()
                                       : scalar(slot + 1) * result.value() / source.value();
        const auto derivative = variables.gradient(result, slot);
        if (!(std::abs(derivative - expected) <= scalar(16) * tolerance * std::abs(expected)))
        {
            throw std::runtime_error("Incorrect derivative for " + variables.name(slot));
        }
        std::cout << variables.name(slot) << ' ' << derivative << '\n';
    }
}

} // namespace applicationWidthExample
