// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/ad/config.hpp"
#include "NeoN/core/primitives/dual.hpp"
#include "NeoN/core/primitives/scalar.hpp"

namespace NeoN::ad
{

template<int N>
using ScalarFor = Dual<NeoN::scalar, N>;

// Width of the optional default AD specializations.
using Scalar = ScalarFor<nDerivatives>;

} // namespace NeoN::ad
