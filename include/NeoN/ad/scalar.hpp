// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/ad/config.hpp"
#include "NeoN/core/primitives/dual.hpp"
#include "NeoN/core/primitives/scalar.hpp"

namespace NeoN::ad
{

// This type matches the operator and container specializations compiled into NeoN.
using Scalar = Dual<NeoN::scalar, nDerivatives>;

} // namespace NeoN::ad
