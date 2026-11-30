// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <Kokkos_Core.hpp> // IWYU pragma: keep
#include <type_traits>
#include <utility>

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/traits.hpp"

namespace NeoN
{

/** @brief Three-component vector with scalar or AD component arithmetic. */
template<typename T>
class Vec3T
{
public:

    using ComponentType = T;

    KOKKOS_INLINE_FUNCTION
    Vec3T() : cmpts_ {T(0), T(0), T(0)} {}

    KOKKOS_INLINE_FUNCTION
    Vec3T(T x, T y, T z) : cmpts_ {x, y, z} {}

    KOKKOS_INLINE_FUNCTION
    explicit Vec3T(T value) : cmpts_ {value, value, value} {}

    // Conversion to an active vector preserves passive geometry. A conversion
    // that would discard dual derivatives is unavailable unless T supports it.
    template<typename U>
        requires std::is_constructible_v<T, U>
    KOKKOS_INLINE_FUNCTION
    explicit(!std::is_convertible_v<U, T>) Vec3T(const Vec3T<U>& value)
        : cmpts_ {T(value[0]), T(value[1]), T(value[2])} {}

    KOKKOS_INLINE_FUNCTION T* data() { return cmpts_; }
    KOKKOS_INLINE_FUNCTION const T* data() const { return cmpts_; }
    KOKKOS_INLINE_FUNCTION constexpr size_t size() const { return 3; }
    KOKKOS_INLINE_FUNCTION T& operator[](size_t i) { return cmpts_[i]; }
    KOKKOS_INLINE_FUNCTION T operator[](size_t i) const { return cmpts_[i]; }
    KOKKOS_INLINE_FUNCTION T& operator()(size_t i) { return cmpts_[i]; }
    KOKKOS_INLINE_FUNCTION T operator()(size_t i) const { return cmpts_[i]; }

    template<typename U>
    KOKKOS_INLINE_FUNCTION bool operator==(const Vec3T<U>& rhs) const
    {
        return cmpts_[0] == rhs[0] && cmpts_[1] == rhs[1] && cmpts_[2] == rhs[2];
    }

    template<typename U>
    KOKKOS_INLINE_FUNCTION Vec3T& operator+=(const Vec3T<U>& rhs)
    {
        for (size_t i = 0; i < 3; ++i) cmpts_[i] += rhs[i];
        return *this;
    }

    template<typename U>
    KOKKOS_INLINE_FUNCTION Vec3T& operator-=(const Vec3T<U>& rhs)
    {
        for (size_t i = 0; i < 3; ++i) cmpts_[i] -= rhs[i];
        return *this;
    }

    template<typename S>
        requires requires(T& component, const S& scale) { component *= scale; }
    KOKKOS_INLINE_FUNCTION Vec3T& operator*=(const S& scale)
    {
        for (size_t i = 0; i < 3; ++i) cmpts_[i] *= scale;
        return *this;
    }

    template<typename S>
        requires requires(T& component, const S& scale) { component /= scale; }
    KOKKOS_INLINE_FUNCTION Vec3T& operator/=(const S& scale)
    {
        for (size_t i = 0; i < 3; ++i) cmpts_[i] /= scale;
        return *this;
    }

private:

    T cmpts_[3];
};

// Keep existing passive declarations and the packed three-scalar layout.
using Vec3 = Vec3T<scalar>;

template<typename T>
struct ScalarComponent<Vec3T<T>>
{
    using type = T;
};

namespace detail
{
template<typename T>
inline constexpr bool isVec3T = false;
template<typename T>
inline constexpr bool isVec3T<Vec3T<T>> = true;
}

template<typename T, typename U>
KOKKOS_INLINE_FUNCTION auto operator+(const Vec3T<T>& lhs, const Vec3T<U>& rhs)
{
    using R = decltype(lhs[0] + rhs[0]);
    return Vec3T<R>(lhs[0] + rhs[0], lhs[1] + rhs[1], lhs[2] + rhs[2]);
}

template<typename T, typename U>
KOKKOS_INLINE_FUNCTION auto operator-(const Vec3T<T>& lhs, const Vec3T<U>& rhs)
{
    using R = decltype(lhs[0] - rhs[0]);
    return Vec3T<R>(lhs[0] - rhs[0], lhs[1] - rhs[1], lhs[2] - rhs[2]);
}

template<typename T>
KOKKOS_INLINE_FUNCTION auto operator-(const Vec3T<T>& value)
{
    return Vec3T<T>(-value[0], -value[1], -value[2]);
}

template<typename T, typename S>
    requires(!detail::isVec3T<std::remove_cvref_t<S>>)
KOKKOS_INLINE_FUNCTION auto operator*(const Vec3T<T>& value, const S& scale)
    -> Vec3T<decltype(std::declval<T>() * scale)>
{
    return {value[0] * scale, value[1] * scale, value[2] * scale};
}

template<typename S, typename T>
    requires(!detail::isVec3T<std::remove_cvref_t<S>>)
KOKKOS_INLINE_FUNCTION auto operator*(const S& scale, const Vec3T<T>& value)
    -> Vec3T<decltype(scale * std::declval<T>())>
{
    return {scale * value[0], scale * value[1], scale * value[2]};
}

/** @brief Componentwise product, preserving the existing Vec3 convention. */
template<typename T, typename U>
KOKKOS_INLINE_FUNCTION auto operator*(const Vec3T<T>& lhs, const Vec3T<U>& rhs)
{
    using R = decltype(lhs[0] * rhs[0]);
    return Vec3T<R>(lhs[0] * rhs[0], lhs[1] * rhs[1], lhs[2] * rhs[2]);
}

/** @brief Inner product; active components produce an active scalar. */
template<typename T, typename U>
KOKKOS_INLINE_FUNCTION auto operator&(const Vec3T<T>& lhs, const Vec3T<U>& rhs)
{
    return lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2];
}

template<typename T, typename S>
    requires(!detail::isVec3T<std::remove_cvref_t<S>>)
KOKKOS_INLINE_FUNCTION auto operator/(const Vec3T<T>& value, const S& scale)
    -> Vec3T<decltype(std::declval<T>() / scale)>
{
    return {value[0] / scale, value[1] / scale, value[2] / scale};
}

template<typename T>
KOKKOS_INLINE_FUNCTION auto mag(const Vec3T<T>& value)
{
    using Kokkos::sqrt;
    const auto squared = value & value;
    if constexpr (requires { squared.value(); })
    {
        if (squared.value() == 0) return decltype(squared)(0);
    }
    return sqrt(squared);
}

std::ostream& operator<<(std::ostream& out, const Vec3& vec);

template<typename T>
struct traits<Vec3T<T>>
{
    KOKKOS_INLINE_FUNCTION static Vec3T<T> one() { return Vec3T<T>(NeoN::one<T>()); }
    KOKKOS_INLINE_FUNCTION static Vec3T<T> zero() { return Vec3T<T>(NeoN::zero<T>()); }
    KOKKOS_INLINE_FUNCTION static Vec3T<T> inv(const Vec3T<T>& value)
    {
        const T unit = NeoN::one<T>();
        return {unit / value[0], unit / value[1], unit / value[2]};
    }
};

} // namespace NeoN
