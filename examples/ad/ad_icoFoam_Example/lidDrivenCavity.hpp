// SPDX-FileCopyrightText: 2026 NeoN authors
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/ad/scalar.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/database/fieldCollection.hpp"
#include "NeoN/core/database/oldTimeCollection.hpp"
#include "NeoN/dsl/convergence.hpp"
#include "NeoN/dsl/explicit.hpp"
#include "NeoN/dsl/expression.hpp"
#include "NeoN/dsl/implicit.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/faceNormalGradient.hpp"
#include "NeoN/finiteVolume/cellCentred/interpolation/surfaceInterpolation.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/ddtFluxCorr.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenGrad.hpp"
#include "NeoN/linearAlgebra/solver.hpp"
#include "NeoN/mesh/unstructured/uniformMeshDataGenerator.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace cavityExample
{
namespace fv = NeoN::finiteVolume::cellCentred;
using scalar = NeoN::scalar;

struct Config
{
    int nx = 32;
    int ny = 32;
    int steps = 500;
    scalar dt = scalar(0.02);
    int correctors = 2;
};

struct StepInfo
{
    int step;
    scalar time;
    scalar maxDivergence;
    scalar maxCourant;
};

using Progress = std::function<void(const StepInfo&)>;

// Borrowed, read-only fields. References are valid only during the callback.
template<typename T>
struct Snapshot
{
    const NeoN::Vector<NeoN::Vec3>& centres;
    const NeoN::Vector<NeoN::Vec3T<T>>& velocity;
    const NeoN::Vector<T>& pressure;
    const NeoN::Vector<T>& divergence;
    StepInfo step;
};

template<typename T>
using SnapshotCallback = std::function<void(const Snapshot<T>&)>;

template<typename T>
struct Result
{
    // Owning host vectors: no references to the simulation's local mesh/database.
    NeoN::Vector<NeoN::Vec3> centres;
    NeoN::Vector<NeoN::Vec3T<T>> velocity;
    NeoN::Vector<T> pressure;
    NeoN::Vector<T> divergence;
    StepInfo finalStep;
};

namespace detail
{
inline scalar primal(scalar value) { return value; }
inline scalar primal(const NeoN::ad::Scalar& value) { return value.value(); }

template<typename T>
void requireFinite(const T& value)
{
    bool finite = std::isfinite(primal(value));
    if constexpr (std::is_same_v<T, NeoN::ad::Scalar>)
        for (int slot = 0; slot < T::nDeriv; ++slot)
            finite = finite && std::isfinite(value.deriv(slot));
    if (!finite) throw std::runtime_error("Cavity simulation: non-finite value or derivative");
}

inline NeoN::Dictionary solverSettings(const std::string& type, int cells)
{
    return {
        {"solver", std::string("Ginkgo")}, {"type", type},
        {"criteria", NeoN::Dictionary {
            {"iteration", std::max(200, 4 * cells)},
            {"relative_residual_norm", std::max(scalar(1e-12),
                                               scalar(10) * std::numeric_limits<scalar>::epsilon())}
        }}
    };
}

template<typename M, typename V>
void checkSolve(const NeoN::la::LinearSystem<M, V>& system,
                const NeoN::Vector<V>& values, const char* name)
{
    const scalar tolerance = std::max(scalar(1e-9),
                                    scalar(100) * std::numeric_limits<scalar>::epsilon());
    if (!NeoN::dsl::residualReport(system, values).converged(tolerance, tolerance))
        throw std::runtime_error(std::string("Cavity ") + name + " linear solve did not converge");
}

template<typename Field>
void storePreviousTime(Field& field)
{
    // BDF1 needs one history level. The library's rotateOldTimes helper currently
    // has passive instantiations only; copy the full typed state locally instead.
    auto& previous = fv::oldTime(field);
    previous.internalVector() = field.internalVector();
    previous.boundaryData() = field.boundaryData();
}
} // namespace detail

// Integrates du/dt + div(phi,u) - div(nu grad(u)) = -grad(p), div(phi) = 0.
// Geometry, dt and iteration counts are passive. T retains all parameter/state derivatives.
// Call after NeoN::initialize(); destroy the returned vectors before NeoN::finalize().
template<typename T>
Result<T> simulate(const Config& config, T viscosity, T lidSpeed = T(1),
                   const Progress& progress = {}, const SnapshotCallback<T>& snapshot = {})
{
    static_assert(std::is_same_v<T, scalar> || std::is_same_v<T, NeoN::ad::Scalar>,
                  "Use NeoN::scalar or the configured NeoN::ad::Scalar");
    detail::requireFinite(viscosity);
    detail::requireFinite(lidSpeed);
    const auto cells64 = static_cast<long long>(config.nx) * config.ny;
    if (config.nx < 2 || config.ny < 2 || cells64 > std::numeric_limits<int>::max() / 4
        || config.steps < 1 || config.correctors < 1 || !std::isfinite(config.dt)
        || config.dt <= 0 || !std::isfinite(config.dt * config.steps)
        || detail::primal(viscosity) <= 0)
        throw std::invalid_argument("Cavity requires nx,ny >= 2, positive steps/correctors/dt/nu");
#ifdef NF_WITH_MPI_SUPPORT
    const NeoN::mpi::Environment mpi;
    if (mpi.isInitialized() && mpi.sizeRank() != 1)
        throw std::invalid_argument("This cavity example supports one MPI rank only");
#endif

    using V = NeoN::Vec3T<T>;
    using Volume = fv::VolumeField<T>;
    using Velocity = fv::VolumeField<V>;
    using Surface = fv::SurfaceField<T>;
    //const NeoN::Executor exec = NeoN::SerialExecutor {};
    const NeoN::Executor exec = NeoN::CPUExecutor {};
    // nz=1 selects the generator's 2D path (four x/y wall patches, no z fluxes).
    // Give that single layer the same thickness as one x-direction cell width.
    const scalar depth = scalar(1.0) / config.nx;
    auto mesh = NeoN::create3DUniformMesh(exec, config.nx, config.ny, 1, 1, 1, depth);
    auto centres = mesh.cellCenters().copyToHost();
    const auto cells = static_cast<NeoN::localIdx>(cells64);

    std::vector<fv::VolumeBoundary<V>> velocityBCs;
    std::vector<fv::VolumeBoundary<T>> pressureBCs;
    for (NeoN::localIdx patch = 0; patch < 4; ++patch)
    {
        velocityBCs.emplace_back(mesh, NeoN::Dictionary {
            {"type", std::string("fixedValue")},
            {"fixedValue", V(patch == 3 ? lidSpeed : T(0), T(0), T(0))}
        }, patch);
        pressureBCs.emplace_back(mesh, NeoN::Dictionary {
            {"type", std::string("fixedGradient")}, {"fixedGradient", T(0)}
        }, patch);
    }
    NeoN::Database database;
    auto& fields = fv::VectorCollection::instance(database, "cavityFields");
    Velocity initialVelocity(exec, "U", mesh, velocityBCs);
    NeoN::fill(initialVelocity.internalVector(), V(T(0)));
    initialVelocity.correctBoundaryConditions();
    auto& velocity = fields.template registerVector<Velocity>(
        fv::CreateFromExistingVector<Velocity> {
            .name = "U", .field = initialVelocity, .timeIndex = 0,
            .iterationIndex = 0, .subCycleIndex = 0
        }
    );
    const auto surfaceBCs = fv::createCalculatedBCs<fv::SurfaceBoundary<T>>(mesh);
    Surface initialFlux(exec, "phi", mesh, surfaceBCs);
    NeoN::fill(initialFlux.internalVector(), T(0));
    NeoN::fill(initialFlux.boundaryData().value(), T(0));
    auto& flux = fields.template registerVector<Surface>(
        fv::CreateFromExistingVector<Surface> {
            .name = "phi", .field = initialFlux, .timeIndex = 0,
            .iterationIndex = 0, .subCycleIndex = 0
        }
    );
    Volume pressure(exec, "p", mesh, pressureBCs);
    NeoN::fill(pressure.internalVector(), T(0));
    pressure.correctBoundaryConditions();
    Surface nu(exec, "nu", mesh, surfaceBCs);
    NeoN::fill(nu.internalVector(), viscosity);
    NeoN::fill(nu.boundaryData().value(), viscosity);

    Velocity hByA(exec, "HbyA", mesh, velocityBCs);
    Volume rAU(exec, "rAU", mesh,
               fv::createExtrapolatedBCs<fv::VolumeBoundary<T>>(mesh));
    Surface rAUf(exec, "rAUf", mesh, surfaceBCs);
    Surface predictedFlux(exec, "phiHbyA", mesh, surfaceBCs);
    Surface snGradP(exec, "snGradP", mesh, surfaceBCs);
    fv::SurfaceField<V> faceH(exec, "HbyAf", mesh,
        fv::createCalculatedBCs<fv::SurfaceBoundary<V>>(mesh));
    NeoN::Vector<V> gradP(exec, cells);
    NeoN::Vector<T> divergence(exec, cells);

    auto ddt = NeoN::dsl::imp::ddt(velocity); // Native BDF1 by default.
    auto convection = NeoN::dsl::imp::div(flux, velocity);
    convection.read(NeoN::TokenList {std::string("Gauss"), std::string("upwind")});
    const NeoN::TokenList laplacianScheme {
        std::string("Gauss"), std::string("linear"), std::string("uncorrected")
    };
    auto diffusion = NeoN::dsl::imp::laplacian(nu, velocity);
    diffusion.read(laplacianScheme);
    auto momentumEquation = ddt + convection - diffusion;
    auto pressureDiffusion = NeoN::dsl::imp::laplacian(rAUf, pressure);
    pressureDiffusion.read(laplacianScheme);
    // -lap(p) = -div(phiHbyA) gives a positive definite pressure matrix after pinning.
    auto pressureEquation = scalar(-1) * pressureDiffusion
                          + NeoN::dsl::exp::div(predictedFlux);
    auto momentumSystem = NeoN::la::createEmptyLinearSystem<T, V>(mesh);
    auto pressureSystem = NeoN::la::createEmptyLinearSystem<T>(mesh);
    NeoN::la::Solver momentumSolver(exec, detail::solverSettings("solver::Bicgstab", cells));
    NeoN::la::Solver pressureSolver(exec, detail::solverSettings("solver::Cg", cells));
    fv::SurfaceInterpolation<T> interpolateScalar(exec, mesh,
                                                  NeoN::TokenList {std::string("linear")});
    fv::SurfaceInterpolation<V> interpolateVector(exec, mesh,
                                                  NeoN::TokenList {std::string("linear")});
    fv::GaussGreenGradT<T> gradient(exec, mesh);
    fv::FaceNormalGradient<T> normalGradient(exec, mesh,
                                            NeoN::TokenList {std::string("uncorrected")});
    const auto volumes = mesh.cellVolumes().view();
    const auto areas = mesh.faceNormals().view();
    const auto boundaryAreas = mesh.boundaryMesh().faceNormals().view();
    auto divergenceOperator = NeoN::dsl::exp::div(flux);
    StepInfo info {};

    // SerialExecutor deliberately permits the small host loops below; no active value
    // is converted to scalar except in progress diagnostics and parameter validation.
    for (int step = 1; step <= config.steps; ++step)
    {
        detail::storePreviousTime(velocity);
        detail::storePreviousTime(flux);
        const scalar time = step * config.dt;
        momentumSystem.reset();
        momentumEquation.assemble(time, config.dt, momentumSystem, mesh);
        auto hRhs = momentumSystem.rhs();
        NeoN::fill(gradP, V(T(0)));
        gradient.grad(pressure, NeoN::dsl::CoeffFor<V> {}, gradP);
        for (NeoN::localIdx cell = 0; cell < cells; ++cell)
            momentumSystem.rhs().view()[cell] -= gradP.view()[cell] * volumes[cell];
        momentumSolver.solve(momentumSystem, velocity.internalVector());
        detail::checkSolve(momentumSystem, velocity.internalVector(), "momentum");
        momentumSystem.rhs() = hRhs;
        velocity.correctBoundaryConditions();
        const auto temporalFlux = fv::ddtFluxCorr(velocity, flux, config.dt, fv::DdtScheme::BDF1);

        for (int corrector = 0; corrector < config.correctors; ++corrector)
        {
            NeoN::la::scaledInvDiagNegLUx(momentumSystem.matrix(), velocity.internalVector(),
                momentumSystem.rhs(), mesh.cellVolumes(), rAU.internalVector(), hByA.internalVector());
            rAU.correctBoundaryConditions();
            hByA.correctBoundaryConditions();
            interpolateScalar.interpolate(rAU, rAUf);
            interpolateVector.interpolate(hByA, faceH);
            for (NeoN::localIdx face = 0; face < predictedFlux.internalVector().size(); ++face)
                predictedFlux.internalVector().view()[face] = (areas[face] &
                    faceH.internalVector().view()[face]) + rAUf.internalVector().view()[face]
                    * temporalFlux.internalVector().view()[face];
            for (NeoN::localIdx face = 0; face < predictedFlux.boundaryData().value().size(); ++face)
                predictedFlux.boundaryData().value().view()[face] = (boundaryAreas[face] &
                    faceH.boundaryData().value().view()[face]) + rAUf.boundaryData().value().view()[face]
                    * temporalFlux.boundaryData().value().view()[face];

            pressureSystem.reset();
            pressureEquation.assemble(time, config.dt, pressureSystem, mesh);
            NeoN::dsl::SetReference<T>(0, T(0))(pressureSystem);
            pressureSolver.solve(pressureSystem, pressure.internalVector());
            detail::checkSolve(pressureSystem, pressure.internalVector(), "pressure");
            pressure.correctBoundaryConditions();
            normalGradient.faceNormalGrad(pressure, snGradP);
            for (NeoN::localIdx face = 0; face < flux.internalVector().size(); ++face)
                flux.internalVector().view()[face] = predictedFlux.internalVector().view()[face]
                    - rAUf.internalVector().view()[face] * NeoN::mag(areas[face])
                    * snGradP.internalVector().view()[face];
            for (NeoN::localIdx face = 0; face < flux.boundaryData().value().size(); ++face)
                flux.boundaryData().value().view()[face] = predictedFlux.boundaryData().value().view()[face]
                    - rAUf.boundaryData().value().view()[face] * NeoN::mag(boundaryAreas[face])
                    * snGradP.boundaryData().value().view()[face];
            NeoN::fill(gradP, V(T(0)));
            gradient.grad(pressure, NeoN::dsl::CoeffFor<V> {}, gradP);
            for (NeoN::localIdx cell = 0; cell < cells; ++cell)
                velocity.internalVector().view()[cell] = hByA.internalVector().view()[cell]
                    - gradP.view()[cell] * rAU.internalVector().view()[cell];
            velocity.correctBoundaryConditions();
        }

        NeoN::fill(divergence, T(0));
        divergenceOperator.explicitOperation(divergence);
        info = {step, time, scalar(0), scalar(0)};
        for (NeoN::localIdx cell = 0; cell < cells; ++cell)
        {
            const auto u = velocity.internalVector().view()[cell];
            for (size_t c = 0; c < 3; ++c) detail::requireFinite(u[c]);
            detail::requireFinite(pressure.internalVector().view()[cell]);
            detail::requireFinite(divergence.view()[cell]);
            info.maxDivergence = std::max(info.maxDivergence,
                                         std::abs(detail::primal(divergence.view()[cell])));
            info.maxCourant = std::max(info.maxCourant, config.dt *
                (std::abs(detail::primal(u[0])) * config.nx
                 + std::abs(detail::primal(u[1])) * config.ny));
        }
        if (progress) progress(info);
        if (snapshot)
            snapshot({centres, velocity.internalVector(), pressure.internalVector(), divergence, info});
    }
    return {std::move(centres), velocity.internalVector().copyToHost(),
            pressure.internalVector().copyToHost(), divergence.copyToHost(), info};
}
} // namespace cavityExample
