// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"

#include <type_traits>

namespace NeoN::la::detail
{
template<typename Value>
NEON_INLINE_FUNCTION scalar tangentValue(const Value& value, int slot)
{
    if constexpr (std::is_same_v<Value, scalar>) return value;
    else return value.deriv(slot);
}

// Form one row of b' - A' x from separate scalar derivatives or packed dual values.
template<typename MatrixView, typename RhsView, typename SolutionView>
NEON_INLINE_FUNCTION scalar forwardRhsAtRow(
    const MatrixView& matrix, const RhsView& rhs, const SolutionView& solution,
    localIdx row, int slot = 0
)
{
    auto value = tangentValue(rhs[row], slot);
    for (localIdx entry = matrix.sparsity.rowOffs[row];
         entry < matrix.sparsity.rowOffs[row + 1]; ++entry)
    {
        value -= tangentValue(matrix.values[entry], slot) * solution[matrix.sparsity.colIdxs[entry]];
    }
    return value;
}
}
