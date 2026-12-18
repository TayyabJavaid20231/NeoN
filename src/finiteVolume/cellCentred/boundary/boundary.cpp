// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/boundary.hpp"

#ifdef NEON_APPLICATION_AD_WIDTH
#include "ad/instantiationTypes.hpp"

namespace NeoN
{
#define NEON_AD_BOUNDARY_TYPES ad::instantiation
#include "NeoN/finiteVolume/cellCentred/boundary/activeInstantiations.inc"
#undef NEON_AD_BOUNDARY_TYPES
}
#endif
