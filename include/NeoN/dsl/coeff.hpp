// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/vector/vector.hpp"

namespace NeoN::dsl
{

template<typename ValueType>
class TypedCoeff
{
    template<typename>
    friend class TypedCoeff;

public:

    TypedCoeff() : coeff_(1) {}
    TypedCoeff(ValueType value) : coeff_(value) {}
    TypedCoeff(const TypedCoeff&) = default;
    TypedCoeff(ValueType coeff, const Vector<ValueType>& field)
        : coeff_(coeff), view_(field.view()), hasView_(true)
    {}
    TypedCoeff(const Vector<ValueType>& field) : TypedCoeff(ValueType(1), field) {}

    template<typename U>
        requires(!std::is_same_v<U, ValueType> && std::is_same_v<U, scalar>
                 && std::is_constructible_v<ValueType, U>)
    TypedCoeff(const TypedCoeff<U>& other)
        : coeff_(other.coeff_), passiveView_(other.view_), hasView_(other.hasView_),
          passive_(other.hasView_)
    {}

    template<typename U>
        requires(
            !std::is_same_v<U, ValueType> && std::is_same_v<U, scalar>
            && std::is_constructible_v<ValueType, U>
        )
    TypedCoeff(const Vector<U>& field) : TypedCoeff(TypedCoeff<U>(field))
    {}

    KOKKOS_INLINE_FUNCTION ValueType operator[](localIdx i) const
    {
        if (!hasView_) return coeff_;
        return (passive_ ? ValueType(passiveView_[i]) : view_[i]) * coeff_;
    }
    bool hasView() const { return hasView_; }
    localIdx size() const { return hasView_ ? (passive_ ? passiveView_.size() : view_.size()) : 1; }
    View<const ValueType> view() const
    {
        NF_ASSERT(!passive_, "Use indexed access for a coefficient backed by a passive view");
        return view_;
    }
    TypedCoeff& operator*=(ValueType rhs)
    {
        coeff_ *= rhs;
        return *this;
    }
    TypedCoeff& operator*=(const TypedCoeff& rhs)
    {
        if (hasView_ && rhs.hasView_) NF_ERROR_EXIT("Not implemented");
        if (!hasView_ && rhs.hasView_)
        {
            view_ = rhs.view_;
            passiveView_ = rhs.passiveView_;
            hasView_ = true;
            passive_ = rhs.passive_;
        }
        coeff_ *= rhs.coeff_;
        return *this;
    }
    [[nodiscard]] friend TypedCoeff operator*(TypedCoeff lhs, const TypedCoeff& rhs)
    {
        lhs *= rhs;
        return lhs;
    }

private:

    ValueType coeff_;
    View<const ValueType> view_ {};
    View<const scalar> passiveView_ {};
    bool hasView_ = false;
    bool passive_ = false;
};

template<typename T>
using CoeffFor = TypedCoeff<ScalarComponentType<T>>;

// Preserve the scalar DSL interface while allowing typed coefficients.
using Coeff = TypedCoeff<scalar>;

namespace detail
{

template<typename ValueType>
void toVector(TypedCoeff<ValueType>& coeff, Vector<ValueType>& rhs)
{
    if (coeff.hasView())
    {
        rhs.resize(coeff.size());
        auto rhsView = rhs.view();

        parallelFor(
            rhs.exec(),
            rhs.range(),
            NEON_LAMBDA(const localIdx i) { rhsView[i] = coeff[i]; },
            "coeffToVector"
        );
    }
    else
    {
        rhs.resize(1);
        fill(rhs, coeff[0]);
    }
}

} // namespace detail

} // namespace NeoN::dsl
