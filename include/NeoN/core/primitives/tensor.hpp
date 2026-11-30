// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>
#include <Kokkos_Core.hpp> // IWYU pragma: keep

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/primitives/traits.hpp"


namespace NeoN
{


/**
 * @class TensorT
 * @brief A class for the representation of a 3x3 tensor
 * @ingroup primitives
 *
 * Row-major storage: component (i,j) is at data_[3*i+j].
 */
template<typename ValueType>
class TensorT
{
public:

    using ComponentType = ValueType;

    KOKKOS_INLINE_FUNCTION
    TensorT()
    {
        for (int k = 0; k < 9; ++k)
        {
            data_[k] = 0.0;
        }
    }

    /** @brief Construct scalar-times-identity tensor */
    KOKKOS_INLINE_FUNCTION
    explicit TensorT(const ValueType diag)
    {
        for (int k = 0; k < 9; ++k)
        {
            data_[k] = 0.0;
        }
        data_[0] = diag;
        data_[4] = diag;
        data_[8] = diag;
    }

    KOKKOS_INLINE_FUNCTION
    TensorT(
        ValueType t00,
        ValueType t01,
        ValueType t02,
        ValueType t10,
        ValueType t11,
        ValueType t12,
        ValueType t20,
        ValueType t21,
        ValueType t22
    )
    {
        data_[0] = t00;
        data_[1] = t01;
        data_[2] = t02;
        data_[3] = t10;
        data_[4] = t11;
        data_[5] = t12;
        data_[6] = t20;
        data_[7] = t21;
        data_[8] = t22;
    }

    template<typename U>
        requires std::is_constructible_v<ValueType, U>
    KOKKOS_INLINE_FUNCTION
    explicit(!std::is_convertible_v<U, ValueType>) TensorT(const TensorT<U>& other)
    {
        for (size_t i = 0; i < size(); ++i) data_[i] = ValueType(other.data()[i]);
    }

    KOKKOS_INLINE_FUNCTION ValueType* data() { return data_; }
    KOKKOS_INLINE_FUNCTION const ValueType* data() const { return data_; }

    KOKKOS_INLINE_FUNCTION constexpr size_t size() const { return 9; }

    KOKKOS_INLINE_FUNCTION
    ValueType& operator()(const size_t i, const size_t j) { return data_[3 * i + j]; }

    KOKKOS_INLINE_FUNCTION
    ValueType operator()(const size_t i, const size_t j) const { return data_[3 * i + j]; }

    KOKKOS_INLINE_FUNCTION
    bool operator==(const TensorT& rhs) const
    {
        for (int k = 0; k < 9; ++k)
        {
            if (data_[k] != rhs.data_[k]) return false;
        }
        return true;
    }

    template<typename U>
    KOKKOS_INLINE_FUNCTION
    auto operator+(const TensorT<U>& rhs) const
    {
        TensorT<decltype(ValueType{} + U{})> res;
        for (int k = 0; k < 9; ++k)
        {
            res.data()[k] = data_[k] + rhs.data()[k];
        }
        return res;
    }

    KOKKOS_INLINE_FUNCTION
    TensorT& operator+=(const TensorT& rhs)
    {
        for (int k = 0; k < 9; ++k)
        {
            data_[k] += rhs.data_[k];
        }
        return *this;
    }

    template<typename U>
    KOKKOS_INLINE_FUNCTION
    auto operator-(const TensorT<U>& rhs) const
    {
        TensorT<decltype(ValueType{} - U{})> res;
        for (int k = 0; k < 9; ++k)
        {
            res.data()[k] = data_[k] - rhs.data()[k];
        }
        return res;
    }

    KOKKOS_INLINE_FUNCTION
    TensorT& operator-=(const TensorT& rhs)
    {
        for (int k = 0; k < 9; ++k)
        {
            data_[k] -= rhs.data_[k];
        }
        return *this;
    }

    template<typename S>
        requires(std::is_convertible_v<scalar, S> && requires(ValueType v, S scale) { v * scale; })
    KOKKOS_INLINE_FUNCTION
    auto operator*(const S s) const
    {
        using ScaleType = std::conditional_t<std::is_arithmetic_v<S>, ValueType, S>;
        const ScaleType scale(s);
        TensorT<decltype(ValueType{} * ScaleType{})> res;
        for (int k = 0; k < 9; ++k)
        {
            res.data()[k] = data_[k] * scale;
        }
        return res;
    }

    KOKKOS_INLINE_FUNCTION
    TensorT& operator*=(const ValueType s)
    {
        for (int k = 0; k < 9; ++k)
        {
            data_[k] *= s;
        }
        return *this;
    }

    /** @brief Trace: sum of diagonal components */
    KOKKOS_INLINE_FUNCTION
    ValueType trace() const { return data_[0] + data_[4] + data_[8]; }

    /** @brief Transpose */
    KOKKOS_INLINE_FUNCTION
    TensorT T() const // NOLINT
    {
        return TensorT(
            data_[0], data_[3], data_[6], data_[1], data_[4], data_[7], data_[2], data_[5], data_[8]
        );
    }

private:

    ValueType data_[9];
};

using Tensor = TensorT<scalar>;

template<typename T>
struct ScalarComponent<TensorT<T>> { using type = T; };



template<typename S, typename ValueType>
    requires(std::is_convertible_v<scalar, S> && requires(ValueType v, S scale) { v * scale; })
KOKKOS_INLINE_FUNCTION
auto operator*(const S s, const TensorT<ValueType>& t) { return t * s; }

/** @brief Matrix-vector product T·v */
template<typename ValueType, typename U>
KOKKOS_INLINE_FUNCTION
auto operator&(const TensorT<ValueType>& t, const Vec3T<U>& v)
{
    return Vec3T<decltype(ValueType{} * U{})>(
        t(0, 0) * v[0] + t(0, 1) * v[1] + t(0, 2) * v[2],
        t(1, 0) * v[0] + t(1, 1) * v[1] + t(1, 2) * v[2],
        t(2, 0) * v[0] + t(2, 1) * v[1] + t(2, 2) * v[2]
    );
}

/** @brief Row-vector times matrix v·T */
template<typename ValueType, typename U>
KOKKOS_INLINE_FUNCTION
auto operator&(const Vec3T<U>& v, const TensorT<ValueType>& t)
{
    return Vec3T<decltype(ValueType{} * U{})>(
        v[0] * t(0, 0) + v[1] * t(1, 0) + v[2] * t(2, 0),
        v[0] * t(0, 1) + v[1] * t(1, 1) + v[2] * t(2, 1),
        v[0] * t(0, 2) + v[1] * t(1, 2) + v[2] * t(2, 2)
    );
}

/** @brief Frobenius norm */
template<typename ValueType>
KOKKOS_INLINE_FUNCTION
ValueType mag(const TensorT<ValueType>& t)
{
    ValueType s = 0;
    for (int k = 0; k < 9; ++k)
    {
        s += t.data()[k] * t.data()[k];
    }
    using Kokkos::sqrt;
    return sqrt(s);
}

/** @brief Frobenius norm squared */
template<typename ValueType>
KOKKOS_INLINE_FUNCTION
ValueType magSqr(const TensorT<ValueType>& t)
{
    ValueType s = 0;
    const ValueType* d = t.data();
    for (int k = 0; k < 9; ++k)
    {
        s += d[k] * d[k];
    }
    return s;
}

std::ostream& operator<<(std::ostream& out, const Tensor& t);


template<typename ValueType>
struct traits<TensorT<ValueType>>
{
    KOKKOS_INLINE_FUNCTION
    static TensorT<ValueType> zero()
    {
        return TensorT<ValueType>(0.0, 0.0, 0.0,
                      0.0, 0.0, 0.0,
                      0.0, 0.0, 0.0);
    }

    KOKKOS_INLINE_FUNCTION
    static TensorT<ValueType> one()
    {
        return TensorT<ValueType>(ValueType(1));
    }

    KOKKOS_INLINE_FUNCTION
    static TensorT<ValueType> inv(TensorT<ValueType>)

    {
        // Placeholder — matrix inverse not needed for field arithmetic
        return TensorT<ValueType>(ValueType(1));
    }
};

} // namespace NeoN
