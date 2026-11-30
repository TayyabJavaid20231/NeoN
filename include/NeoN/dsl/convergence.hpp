// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"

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

// Call on a freshly assembled ORIGINAL system at the updated dual state, before
// matrix relaxation. Numeric matrix/RHS derivatives must include state dependence.
template<typename M, typename V, typename MT, typename BT>
ResidualReport
residualReport(const la::LinearSystem<M, V, MT, BT>& system, const Vector<V>& solution)
{
    NF_ASSERT(
        system.exec() == solution.exec() && system.rhs().size() == solution.size(),
        "Residual solution size/executor mismatch"
    );
    NF_ASSERT(
        system.offDiagonalMatrix().values().size() == 0,
        "Distributed primal/tangent residual monitoring is not supported"
    );
#ifdef NF_WITH_MPI_SUPPORT
    NF_ASSERT(
        system.commPattern().sendCounts.empty(), "Distributed residual monitoring is not supported"
    );
#endif
    using C = ScalarComponentType<V>;
    constexpr int slots = []
    {
        if constexpr (requires { C::nDeriv; }) return C::nDeriv + 1;
        else
            return 1;
    }();
    constexpr size_t components = NeoN::detail::isVec3T<V> ? 3 : 1;
    Vector<V> residual(solution.exec(), solution.size());
    const auto m = system.matrix().view();
    const auto b = system.rhs().view(), x = solution.view();
    auto r = residual.view();
    const bool corrected = system.diagCmpt() && system.diagCmpt()->size() > 0;
    NF_ASSERT(
        !corrected || system.diagCmpt()->size() == solution.size(),
        "Residual component correction size mismatch"
    );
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
    const auto host = residual.copyToHost(), rhs = system.rhs().copyToHost();
    std::vector<scalar> norms(slots, 0), scales(slots, 0);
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
                NF_ASSERT(
                    std::isfinite(v) && std::isfinite(scale),
                    "Non-finite primal/tangent residual or RHS"
                );
                norms[slot] = std::max(norms[slot], std::abs(v));
                scales[slot] = std::max(scales[slot], std::abs(scale));
            }
        }
    for (int slot = 0; slot < slots; ++slot)
        norms[slot] /= 1 + scales[slot];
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
