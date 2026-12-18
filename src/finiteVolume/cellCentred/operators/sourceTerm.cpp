// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "ad/instantiationTypes.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/ad/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/sourceTerm.hpp"

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType, typename CoeffType>
SourceTerm<ValueType, CoeffType>::~SourceTerm()
{}

template<typename ValueType, typename CoeffType>
SourceTerm<ValueType, CoeffType>::SourceTerm(
    dsl::Operator::Type termType,
    const VolumeField<CoeffType>& coefficients,
    const VolumeField<ValueType>& field
)
    : dsl::OperatorMixin<VolumeField<ValueType>>(
          field.exec(), dsl::CoeffFor<ValueType> {1.0}, field, termType
      ),
      spCoeff_(&coefficients) {};

template<typename ValueType, typename CoeffType>
SourceTerm<ValueType, CoeffType>::SourceTerm(
    dsl::Operator::Type termType, VolumeField<ValueType>& coefficients
)
    : dsl::OperatorMixin<VolumeField<ValueType>>(
          coefficients.exec(), dsl::CoeffFor<ValueType> {1.0}, coefficients, termType
      ),
      spCoeff_(nullptr) {};

template<typename ValueType, typename CoeffType>
void SourceTerm<ValueType, CoeffType>::explicitOperation(Vector<ValueType>& source) const
{
    auto operatorScaling = this->getCoefficient();
    if (spCoeff_)
    {
        // Sp: source += scaling * spCoeff * field
        auto [sourceView, fieldView, coeff] =
            views(source, this->field_.internalVector(), spCoeff_->internalVector());
        NeoN::parallelFor(
            source.exec(),
            source.range(),
            NEON_LAMBDA(const localIdx celli) {
                sourceView[celli] += operatorScaling[celli] * coeff[celli] * fieldView[celli];
            },
            "Sp::explicitOperation"
        );
    }
    else
    {
        // Su: source += scaling * coeff  (field_ IS the coefficient for Su)
        auto [sourceView, coeff] = views(source, this->field_.internalVector());
        NeoN::parallelFor(
            source.exec(),
            source.range(),
            NEON_LAMBDA(const localIdx celli) {
                sourceView[celli] += operatorScaling[celli] * coeff[celli];
            },
            "Su::explicitOperation"
        );
    }
}

template<typename ValueType, typename CoeffType>
void SourceTerm<ValueType, CoeffType>::implicitOperation(la::LinearSystem<ValueType>& ls) const
{
    assembleImplicit(ls);
}

template<typename ValueType, typename CoeffType>
template<typename F>
    requires(!std::is_same_v<F, ScalarComponentType<ValueType>>)
void SourceTerm<ValueType, CoeffType>::implicitOperation(
    la::LinearSystem<ScalarComponentType<ValueType>, ValueType>& ls) const
{
    assembleImplicit(ls);
}

namespace
{
// NVCC rejects extended lambdas defined in private member functions.
template<typename AssemblyType, typename ValueType, typename CoeffType, typename Scaling>
void addImplicitDiagonal(
    la::LinearSystem<AssemblyType, ValueType>& ls,
    const VolumeField<CoeffType>& spCoeff,
    const Scaling& operatorScaling
)
{
    // Sp implicit: diagonal += scaling * spCoeff * volume
    const auto vol = spCoeff.mesh().cellVolumes().view();
    const auto [coeff] = views(spCoeff.internalVector());
    auto values = ls.matrix().values().view();
    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    NeoN::parallelFor(
        ls.exec(),
        {0, coeff.size()},
        NEON_LAMBDA(const localIdx celli) {
            values[ma.diagIdx(celli)] +=
                operatorScaling[celli] * coeff[celli] * vol[celli] * one<AssemblyType>();
        },
        "Sp::implicitOperation"
    );
}
} // namespace

template<typename ValueType, typename CoeffType>
template<typename AssemblyType>
void SourceTerm<ValueType, CoeffType>::assembleImplicit(la::LinearSystem<AssemblyType, ValueType>& ls) const
{
    if (!spCoeff_)
    {
        NF_ERROR_EXIT("Not implemented");
    }
    addImplicitDiagonal(ls, *spCoeff_, this->getCoefficient());
}


// instantiate the template class
#if NEON_INSTANTIATE_PASSIVE
template class SourceTerm<scalar>;
template class SourceTerm<Vec3>;
#endif
#if NEON_INSTANTIATE_ACTIVE
template class SourceTerm<ad::instantiation::Scalar>;
template class SourceTerm<ad::instantiation::Vec3>;
template class SourceTerm<ad::instantiation::Scalar, ad::instantiation::Scalar>;
template class SourceTerm<ad::instantiation::Vec3, ad::instantiation::Scalar>;
#endif

#if NEON_INSTANTIATE_PASSIVE
template void SourceTerm<Vec3>::implicitOperation<Vec3>(la::LinearSystem<scalar, Vec3>&) const;
#endif
#if NEON_INSTANTIATE_ACTIVE
template void SourceTerm<ad::instantiation::Vec3>::implicitOperation<ad::instantiation::Vec3>(la::LinearSystem<ad::instantiation::Scalar, ad::instantiation::Vec3>&) const;
template void SourceTerm<ad::instantiation::Vec3, ad::instantiation::Scalar>::implicitOperation<ad::instantiation::Vec3>(la::LinearSystem<ad::instantiation::Scalar, ad::instantiation::Vec3>&) const;
#endif
};
