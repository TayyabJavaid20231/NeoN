// SPDX-FileCopyrightText: 2026 NeoN authors
// SPDX-License-Identifier: MIT

#pragma once

#ifdef NF_WITH_MPI_SUPPORT

#include <memory>
#include <utility>

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"

namespace NeoN::la::detail
{
// Reuse a cache only for operators with the same communicator and sparsity.
struct DistributedMatrixApplyCache;
using DistributedApplyCache = std::shared_ptr<DistributedMatrixApplyCache>;

#if NF_WITH_GINKGO
void applyDistributed(
    const CSRMatrix<scalar, localIdx>& matrix, const COOMatrix<scalar, localIdx>& offRank,
    const CommunicationPattern& pattern, const Vector<scalar>& input, Vector<scalar>& output,
    DistributedApplyCache& cache
);

void applyDistributed(
    const CSRMatrix<scalar, localIdx>& matrix, const COOMatrix<scalar, localIdx>& offRank,
    const CommunicationPattern& pattern, const Vector<Vec3>& input, Vector<Vec3>& output,
    DistributedApplyCache& cache
);

void applyDistributed(
    const CSRMatrix<Vec3, localIdx>& matrix, const COOMatrix<Vec3, localIdx>& offRank,
    const CommunicationPattern& pattern, const Vector<Vec3>& input, Vector<Vec3>& output,
    DistributedApplyCache& cache
);
#else
template<typename M, typename V>
void applyDistributed(
    const CSRMatrix<M, localIdx>&, const COOMatrix<M, localIdx>&, const CommunicationPattern&,
    const Vector<V>&, Vector<V>&, DistributedApplyCache&
)
{
    NF_THROW("Distributed matrix apply requires Ginkgo support");
}
#endif

// Slot -1 extracts the primal. Passive entries have zero derivatives.
template<typename T>
KOKKOS_INLINE_FUNCTION auto slotValue(const T& value, int slot)
{
    if constexpr (NeoN::detail::isVec3T<T>)
    {
        return Vec3 {slotValue(value[0], slot), slotValue(value[1], slot), slotValue(value[2], slot)};
    }
    else if constexpr (requires { T::nDeriv; })
    {
        return slot < 0 ? value.value() : value.deriv(slot);
    }
    else
    {
        return slot < 0 ? value : zero<T>();
    }
}

// NVCC requires an explicit return type for the function enclosing NEON_LAMBDA.
template<typename T>
auto extractSlot(const Vector<T>& values, int slot)
    -> Vector<decltype(slotValue(std::declval<const T&>(), slot))>
{
    using Passive = decltype(slotValue(std::declval<const T&>(), slot));
    Vector<Passive> result(values.exec(), values.size());
    const auto src = values.view();
    const auto dst = result.view();
    parallelFor(
        values.exec(), values.range(),
        NEON_LAMBDA(localIdx i) { dst[i] = slotValue(src[i], slot); }, "extractDistributedSlot"
    );
    return result;
}

template<typename M, typename V, typename W>
void applyDistributedSlot(
    const LinearSystem<M, V>& ls, int slot, const Vector<W>& input, Vector<W>& output,
    DistributedApplyCache& cache
)
{
    using Passive = decltype(slotValue(std::declval<const M&>(), slot));
    const CSRMatrix<Passive, localIdx> matrix {
        extractSlot(ls.matrix().values(), slot), ls.matrix().sparsity()
    };
    const COOMatrix<Passive, localIdx> offRank {
        extractSlot(ls.offDiagonalMatrix().values(), slot), ls.offDiagonalMatrix().sparsity()
    };
    applyDistributed(matrix, offRank, ls.commPattern(), input, output, cache);

    if (ls.diagCmpt() && ls.diagCmpt()->size() > 0)
    {
        const auto diag = ls.diagCmpt()->view();
        const auto x = input.view();
        const auto product = output.view();
        parallelFor(
            ls.exec(), input.range(),
            NEON_LAMBDA(localIdx row) { product[row] -= slotValue(diag[row], slot) * x[row]; },
            "applyDistributedDiagonalCorrection"
        );
    }
}
}

#endif // NF_WITH_MPI_SUPPORT
