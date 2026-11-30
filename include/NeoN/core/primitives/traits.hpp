// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT


#pragma once

#include <Kokkos_Core.hpp> // IWYU pragma: keep

namespace NeoN
{

template<typename T>
struct traits; // Each supported type provides a specialization.

// Coefficient type for a matrix shared by a value's components. Scalar and
// dual-scalar values retain their type; vector primitives specialize this.
template<typename T>
struct ScalarComponent
{
    using type = T;
};

template<typename T>
using ScalarComponentType = typename ScalarComponent<T>::type;

template<typename T>
KOKKOS_INLINE_FUNCTION T one()
{
    return traits<T>::one();
}

template<typename T>
KOKKOS_INLINE_FUNCTION T zero()
{
    return traits<T>::zero();
}

template<typename T>
KOKKOS_INLINE_FUNCTION T inv(T value)
{
    return traits<T>::inv(value);
}

}
