// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/linearAlgebra/distributedMatrixApply.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"

#ifdef NF_WITH_MPI_SUPPORT
#include "NeoN/core/mpi/operators.hpp"
#endif

namespace NeoN::dsl
{

struct ResidualReport
{
    // Entry zero is primal; subsequent entries correspond to derivative slots.
    std::vector<scalar> relativeNorms;

    bool converged(scalar primalTolerance, scalar tangentTolerance) const
    {
        NF_ASSERT(
            std::isfinite(primalTolerance) && primalTolerance >= 0
                && std::isfinite(tangentTolerance) && tangentTolerance >= 0,
            "Residual tolerances must be finite and nonnegative"
        );
        NF_ASSERT(!relativeNorms.empty(), "Empty residual report");
        bool allConverged = true;
        for (size_t i = 0; i < relativeNorms.size(); ++i)
        {
            if (!std::isfinite(relativeNorms[i]) || relativeNorms[i] < 0)
            {
                NF_THROW("Primal/tangent residual norms must be finite and nonnegative");
            }
            if (relativeNorms[i] > (i == 0 ? primalTolerance : tangentTolerance))
            {
                allConverged = false;
            }
        }
        return allConverged;
    }
};

#ifdef NF_WITH_MPI_SUPPORT
namespace detail
{
template<typename V, typename W>
KOKKOS_INLINE_FUNCTION void storeResidualSlot(V& residual, const W& value, int slot)
{
    if constexpr (NeoN::detail::isVec3T<V>)
    {
        for (int c = 0; c < 3; ++c) storeResidualSlot(residual[c], value[c], slot);
    }
    else if constexpr (requires { V::nDeriv; })
    {
        if (slot < 0) residual.value() = value;
        else residual.deriv(slot) = value;
    }
    else
    {
        residual = value;
    }
}

template<int Slots, typename M, typename V>
void computeDistributedResidual(
    const la::LinearSystem<M, V>& system, const Vector<V>& solution, Vector<V>& residual
)
{
    const auto x0 = la::detail::extractSlot(solution, -1);
    using Passive = typename std::remove_const_t<decltype(x0)>::VectorValueType;
    Vector<Passive> product(solution.exec(), solution.size());
    Vector<Passive> tangentProduct(solution.exec(), solution.size(), zero<Passive>());
    la::detail::DistributedApplyCache cache;
    const auto rhs = system.rhs().view();
    const auto primary = product.view();
    const auto tangent = tangentProduct.view();
    const auto output = residual.view();

    for (int slot = -1; slot < Slots - 1; ++slot)
    {
        la::detail::applyDistributedSlot(system, slot, x0, product, cache);
        if (slot >= 0)
        {
            const auto xk = la::detail::extractSlot(solution, slot);
            la::detail::applyDistributedSlot(system, -1, xk, tangentProduct, cache);
        }
        parallelFor(
            solution.exec(), solution.range(),
            NEON_LAMBDA(localIdx row) {
                auto value = primary[row] - la::detail::slotValue(rhs[row], slot);
                if (slot >= 0) value += tangent[row];
                storeResidualSlot(output[row], value, slot);
            },
            "distributedPrimalTangentResidual"
        );
    }
}
}
#endif

// Call on a freshly assembled ORIGINAL system at the updated dual state, before
// matrix relaxation. Numeric matrix/RHS derivatives must include state dependence.
template<typename M, typename V, typename MT, typename BT>
ResidualReport
residualReport(const la::LinearSystem<M, V, MT, BT>& system, const Vector<V>& solution)
{
    bool invalid = system.exec() != solution.exec() || system.rhs().size() != solution.size();
    const bool corrected = system.diagCmpt() && system.diagCmpt()->size() > 0;
    invalid |= corrected && (system.diagCmpt()->size() != solution.size()
                             || system.diagCmpt()->exec() != solution.exec());
#ifdef NF_WITH_MPI_SUPPORT
    const bool distributed = !system.commPattern().sendCounts.empty();
    if (distributed)
    {
        mpi::allReduce(invalid, mpi::ReduceOp::Lor, system.commPattern().env.comm());
        if (invalid) NF_THROW("Residual solution or diagonal correction size/executor mismatch");
    }
    else
#endif
    {
        NF_ASSERT(!invalid, "Residual solution or diagonal correction size/executor mismatch");
        NF_ASSERT(
            system.offDiagonalMatrix().values().size() == 0,
            "Residual requires a communication pattern for off-process contributions"
        );
    }
    using C = ScalarComponentType<V>;
    constexpr int slots = []
    {
        if constexpr (requires { C::nDeriv; }) return C::nDeriv + 1;
        else
            return 1;
    }();
    constexpr size_t components = NeoN::detail::isVec3T<V> ? 3 : 1;
    Vector<V> residual(solution.exec(), solution.size());
#ifdef NF_WITH_MPI_SUPPORT
    if (distributed)
    {
        using PM = decltype(la::detail::slotValue(std::declval<const M&>(), -1));
        using PV = decltype(la::detail::slotValue(std::declval<const V&>(), -1));
        if constexpr (std::is_same_v<MT, la::CSRMatrix<M, localIdx>>
                      && std::is_same_v<BT, la::COOMatrix<M, localIdx>>
                      && ((std::is_same_v<PM, scalar> && std::is_same_v<PV, scalar>)
                          || (std::is_same_v<PV, Vec3>
                              && (std::is_same_v<PM, scalar> || std::is_same_v<PM, Vec3>))))
        {
            detail::computeDistributedResidual<slots>(system, solution, residual);
        }
        else
        {
            NF_THROW("Distributed residual requires scalar or Vec3 CSR/COO coefficients and vectors");
        }
    }
    else
#endif
    {
        const auto m = system.matrix().view();
        const auto b = system.rhs().view(), x = solution.view();
        auto r = residual.view();
        const auto correction = corrected ? system.diagCmpt()->view() : View<V> {};
        parallelFor(
            solution.exec(),
            solution.range(),
            NEON_LAMBDA(localIdx row) {
                V value = -b[row];
                for (auto j = m.sparsity.rowOffs[row]; j < m.sparsity.rowOffs[row + 1]; ++j)
                    value += m.values[j] * x[m.sparsity.colIdxs[j]];
                if (corrected) value -= correction[row] * x[row];
                r[row] = value;
            },
            "originalPrimalTangentResidual"
        );
    }
    const auto host = residual.copyToHost(), rhs = system.rhs().copyToHost();
    // Residual maxima, RHS maxima, and a nonfinite flag share one global reduction.
    std::array<scalar, 2 * slots + 1> maxima {};
    for (localIdx row = 0; row < solution.size(); ++row)
        for (size_t c = 0; c < components; ++c)
        {
            const C rv = [&]
            {
                if constexpr (components == 3) return host.view()[row][c];
                else
                    return host.view()[row];
            }();
            const C bv = [&]
            {
                if constexpr (components == 3) return rhs.view()[row][c];
                else
                    return rhs.view()[row];
            }();
            for (int slot = 0; slot < slots; ++slot)
            {
                const auto part = [&](const C& a) -> scalar
                {
                    if constexpr (slots > 1) return slot == 0 ? a.value() : a.deriv(slot - 1);
                    else
                        return a;
                };
                const scalar v = part(rv), scale = part(bv);
                if (!std::isfinite(v) || !std::isfinite(scale)) maxima.back() = 1;
                else
                {
                    maxima[slot] = std::max(maxima[slot], std::abs(v));
                    maxima[slots + slot] = std::max(maxima[slots + slot], std::abs(scale));
                }
            }
        }
#ifdef NF_WITH_MPI_SUPPORT
    if (distributed)
    {
        const auto status = MPI_Allreduce(
            MPI_IN_PLACE, maxima.data(), static_cast<int>(maxima.size()), mpi::getType<scalar>(),
            MPI_MAX, system.commPattern().env.comm()
        );
        if (status != MPI_SUCCESS)
        {
            NF_THROW("Failed to reduce distributed primal/tangent residual norms");
        }
        if (maxima.back() != 0) NF_THROW("Non-finite primal/tangent residual or RHS");
    }
    else
#endif
    {
        NF_ASSERT(maxima.back() == 0, "Non-finite primal/tangent residual or RHS");
    }
    std::vector<scalar> norms(slots);
    for (int slot = 0; slot < slots; ++slot)
        norms[slot] = maxima[slot] / (1 + maxima[slots + slot]);
    return {std::move(norms)};
}

struct IterationReport
{
    size_t iterations;
    ResidualReport residual;
};

// The caller updates every coupled field in step(), and reassembles original
// equations in evaluateResidual(). No physical time level is advanced here.
template<typename Step, typename EvaluateResidual>
IterationReport iterateToConvergence(
    Step step,
    EvaluateResidual evaluateResidual,
    size_t maxIterations,
    scalar primalTolerance,
    scalar tangentTolerance
)
{
    NF_ASSERT(maxIterations > 0, "Nonlinear convergence requires a positive iteration limit");
    for (size_t i = 0; i < maxIterations; ++i)
    {
        step();
        auto report = evaluateResidual();
        if (report.converged(primalTolerance, tangentTolerance)) return {i + 1, std::move(report)};
    }
    NF_THROW("Original primal/tangent equations did not converge within the outer iteration limit");
}

} // namespace NeoN::dsl
