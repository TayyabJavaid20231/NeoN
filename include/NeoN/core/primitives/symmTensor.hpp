// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>
#include <Kokkos_Core.hpp> // IWYU pragma: keep

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/primitives/traits.hpp"


namespace NeoN
{


/**
 * @class SymmTensorT
 * @brief A class for the representation of a symmetric 3x3 tensor
 * @ingroup primitives
 *
 * Upper-triangle storage order: [xx, xy, xz, yy, yz, zz]
 * i.e. data_[0]=xx, data_[1]=xy, data_[2]=xz, data_[3]=yy, data_[4]=yz, data_[5]=zz.
 */
template<typename ValueType>
class SymmTensorT
{
public:

    using ComponentType = ValueType;

    KOKKOS_INLINE_FUNCTION
    SymmTensorT()
    {
        for (int k = 0; k < 6; ++k)
        {
            data_[k] = 0.0;
        }
    }

    /** @brief Construct scalar-times-identity symmetric tensor */
    KOKKOS_INLINE_FUNCTION
    explicit SymmTensorT(const ValueType diag)
    {
        data_[0] = diag; // xx
        data_[1] = 0.0;  // xy
        data_[2] = 0.0;  // xz
        data_[3] = diag; // yy
        data_[4] = 0.0;  // yz
        data_[5] = diag; // zz
    }

    KOKKOS_INLINE_FUNCTION
    SymmTensorT(ValueType xx, ValueType xy, ValueType xz, ValueType yy, ValueType yz, ValueType zz)
    {
        data_[0] = xx;
        data_[1] = xy;
        data_[2] = xz;
        data_[3] = yy;
        data_[4] = yz;
        data_[5] = zz;
    }

    template<typename U>
        requires std::is_constructible_v<ValueType, U>
    KOKKOS_INLINE_FUNCTION
    explicit(!std::is_convertible_v<U, ValueType>) SymmTensorT(const SymmTensorT<U>& other)
    {
        for (size_t i = 0; i < size(); ++i) data_[i] = ValueType(other.data()[i]);
    }

    KOKKOS_INLINE_FUNCTION ValueType* data() { return data_; }
    KOKKOS_INLINE_FUNCTION const ValueType* data() const { return data_; }

    KOKKOS_INLINE_FUNCTION constexpr size_t size() const { return 6; }

    /** @brief Component access — maps (i,j) to the stored upper-triangle */
    KOKKOS_INLINE_FUNCTION
    ValueType operator()(const size_t i, const size_t j) const
    {
        // index map: (0,0)->0, (0,1)->1, (0,2)->2, (1,1)->3, (1,2)->4, (2,2)->5
        // symmetric: (1,0)->(0,1), (2,0)->(0,2), (2,1)->(1,2)
        static constexpr int lut[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
        return data_[lut[i][j]];
    }

    KOKKOS_INLINE_FUNCTION
    ValueType& operator()(const size_t i, const size_t j)
    {
        static constexpr int lut[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
        return data_[lut[i][j]];
    }

    KOKKOS_INLINE_FUNCTION
    bool operator==(const SymmTensorT& rhs) const
    {
        for (int k = 0; k < 6; ++k)
        {
            if (data_[k] != rhs.data_[k]) return false;
        }
        return true;
    }

    template<typename U>
    KOKKOS_INLINE_FUNCTION
    auto operator+(const SymmTensorT<U>& rhs) const
    {
        SymmTensorT<decltype(ValueType{} + U{})> res;
        for (int k = 0; k < 6; ++k)
        {
            res.data()[k] = data_[k] + rhs.data()[k];
        }
        return res;
    }

    KOKKOS_INLINE_FUNCTION
    SymmTensorT& operator+=(const SymmTensorT& rhs)
    {
        for (int k = 0; k < 6; ++k)
        {
            data_[k] += rhs.data_[k];
        }
        return *this;
    }

    template<typename U>
    KOKKOS_INLINE_FUNCTION
    auto operator-(const SymmTensorT<U>& rhs) const
    {
        SymmTensorT<decltype(ValueType{} - U{})> res;
        for (int k = 0; k < 6; ++k)
        {
            res.data()[k] = data_[k] - rhs.data()[k];
        }
        return res;
    }

    KOKKOS_INLINE_FUNCTION
    SymmTensorT& operator-=(const SymmTensorT& rhs)
    {
        for (int k = 0; k < 6; ++k)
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
        SymmTensorT<decltype(ValueType{} * ScaleType{})> res;
        for (int k = 0; k < 6; ++k)
        {
            res.data()[k] = data_[k] * scale;
        }
        return res;
    }

    KOKKOS_INLINE_FUNCTION
    SymmTensorT& operator*=(const ValueType s)
    {
        for (int k = 0; k < 6; ++k)
        {
            data_[k] *= s;
        }
        return *this;
    }

    /** @brief Trace: xx + yy + zz */
    KOKKOS_INLINE_FUNCTION
    ValueType trace() const { return data_[0] + data_[3] + data_[5]; }

    /** @brief Deviatoric part: S - (1/3)*tr(S)*I */
    KOKKOS_INLINE_FUNCTION
    SymmTensorT dev() const
    {
        const ValueType tr3 = trace() / ValueType(3);
        return SymmTensorT(
            data_[0] - tr3, data_[1], data_[2], data_[3] - tr3, data_[4], data_[5] - tr3
        );
    }

    /** @brief dev2: S - (2/3)*tr(S)*I  (used in viscous stress) */
    KOKKOS_INLINE_FUNCTION
    SymmTensorT dev2() const
    {
        // TODO in case of trace returning a float, when NeoN_DEFINE_DP_SCALAR = OFF, this will
        // trigger a compiler warning
        const ValueType tr23 = (2.0 / 3.0) * trace();
        return SymmTensorT(
            data_[0] - tr23, data_[1], data_[2], data_[3] - tr23, data_[4], data_[5] - tr23
        );
    }

private:

    ValueType data_[6];
};

using SymmTensor = SymmTensorT<scalar>;

template<typename T>
struct ScalarComponent<SymmTensorT<T>> { using type = T; };



template<typename S, typename ValueType>
    requires(std::is_convertible_v<scalar, S> && requires(ValueType v, S scale) { v * scale; })
KOKKOS_INLINE_FUNCTION
auto operator*(const S s, const SymmTensorT<ValueType>& t) { return t * s; }

/** @brief Symmetric matrix-vector product S·v */
template<typename ValueType, typename U>
KOKKOS_INLINE_FUNCTION
auto operator&(const SymmTensorT<ValueType>& s, const Vec3T<U>& v)
{
    return Vec3T<decltype(ValueType{} * U{})>(
        s(0, 0) * v[0] + s(0, 1) * v[1] + s(0, 2) * v[2],
        s(1, 0) * v[0] + s(1, 1) * v[1] + s(1, 2) * v[2],
        s(2, 0) * v[0] + s(2, 1) * v[1] + s(2, 2) * v[2]
    );
}

/** @brief Frobenius norm */
template<typename ValueType>
KOKKOS_INLINE_FUNCTION
ValueType mag(const SymmTensorT<ValueType>& s)
{
    // off-diagonal entries appear twice
    using Kokkos::sqrt;
    return sqrt(
        s(0, 0) * s(0, 0) + s(1, 1) * s(1, 1) + s(2, 2) * s(2, 2)
        + ValueType(2) * (s(0, 1) * s(0, 1) + s(0, 2) * s(0, 2) + s(1, 2) * s(1, 2))
    );
}

/** @brief Frobenius norm squared */
template<typename ValueType>
KOKKOS_INLINE_FUNCTION
ValueType magSqr(const SymmTensorT<ValueType>& s)
{
    return s(0, 0) * s(0, 0) + s(1, 1) * s(1, 1) + s(2, 2) * s(2, 2)
         + ValueType(2) * (s(0, 1) * s(0, 1) + s(0, 2) * s(0, 2) + s(1, 2) * s(1, 2));
}

/** @brief Symmetric part of a full tensor: ½(T + T^T) */
template<typename ValueType>
KOKKOS_INLINE_FUNCTION
SymmTensorT<ValueType> symm(const TensorT<ValueType>& t)
{
    return SymmTensorT<ValueType>(
        t(0, 0),
        0.5 * (t(0, 1) + t(1, 0)),
        0.5 * (t(0, 2) + t(2, 0)),
        t(1, 1),
        0.5 * (t(1, 2) + t(2, 1)),
        t(2, 2)
    );
}

/** @brief T + T^T (= 2*symm(T)) as a full tensor */
template<typename ValueType>
KOKKOS_INLINE_FUNCTION
TensorT<ValueType> twoSymm(const TensorT<ValueType>& t)
{
    return TensorT<ValueType>(
        ValueType(2) * t(0, 0),
        t(0, 1) + t(1, 0),
        t(0, 2) + t(2, 0),
        t(1, 0) + t(0, 1),
        ValueType(2) * t(1, 1),
        t(1, 2) + t(2, 1),
        t(2, 0) + t(0, 2),
        t(2, 1) + t(1, 2),
        ValueType(2) * t(2, 2)
    );
}

/** @brief T + T^T - (2/3)*tr(T)*I — used for viscous stress */
template<typename ValueType>
KOKKOS_INLINE_FUNCTION
SymmTensorT<ValueType> devTwoSymm(const TensorT<ValueType>& t)
{
    const ValueType sph = (ValueType(2) / ValueType(3)) * (t(0, 0) + t(1, 1) + t(2, 2));
    return SymmTensorT<ValueType>(
        ValueType(2) * t(0, 0) - sph,
        t(0, 1) + t(1, 0),
        t(0, 2) + t(2, 0),
        ValueType(2) * t(1, 1) - sph,
        t(1, 2) + t(2, 1),
        ValueType(2) * t(2, 2) - sph
    );
}

std::ostream& operator<<(std::ostream& out, const SymmTensor& s);


template<typename ValueType>
struct traits<SymmTensorT<ValueType>>
{
    KOKKOS_INLINE_FUNCTION
    static SymmTensorT<ValueType> zero()
    {
        return SymmTensorT<ValueType>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }

    KOKKOS_INLINE_FUNCTION
    static SymmTensorT<ValueType> one()
    {
        return SymmTensorT<ValueType>(ValueType(1));
    }

    KOKKOS_INLINE_FUNCTION
    static SymmTensorT<ValueType> inv(SymmTensorT<ValueType>)

    {
        return SymmTensorT<ValueType>(ValueType(1));
    }
};

} // namespace NeoN
