// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/ad/scalar.hpp"
#include "NeoN/core/primitives/symmTensor.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/primitives/vec3.hpp"

#ifdef NEON_APPLICATION_AD_WIDTH
#define NEON_INSTANTIATE_PASSIVE 0
#define NEON_INSTANTIATE_ACTIVE 1
#else
#define NEON_INSTANTIATE_PASSIVE 1
#define NEON_INSTANTIATE_ACTIVE NEON_BUILD_DEFAULT_AD
#endif

namespace NeoN::ad::instantiation
{
namespace
{

// Keep these aliases private to the instantiation sources. The public default
// aliases have the same meaning in the library and in every consumer.
#ifdef NEON_APPLICATION_AD_WIDTH
constexpr int width = NEON_APPLICATION_AD_WIDTH;
#else
constexpr int width = nDerivatives;
#endif

using Scalar = ScalarFor<width>;
using Vec3 = Vec3T<Scalar>;
using Tensor = TensorT<Scalar>;
using SymmTensor = SymmTensorT<Scalar>;

} // namespace
} // namespace NeoN::ad::instantiation
