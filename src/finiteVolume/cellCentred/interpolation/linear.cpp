// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "ad/instantiationTypes.hpp"
#include <memory>

#include "NeoN/finiteVolume/cellCentred/interpolation/linear.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/primitives/symmTensor.hpp"

#include "NeoN/ad/scalar.hpp"
#include "NeoN/ad/vec3.hpp"
#include "NeoN/ad/tensor.hpp"
#include "NeoN/ad/symmTensor.hpp"

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType>
void computeLinearInterpolation(
    const VolumeField<ValueType>& src,
    const SurfaceField<scalar>& weights,
    SurfaceField<ValueType>& dst
)
{
    const auto exec = dst.exec();
    auto dstS = dst.internalVector().view();
    auto dstB = dst.boundaryData().value().view();
    const auto [srcS, weightS, weightB, ownerS, neighS, boundS] = views(
        src.internalVector(),
        weights.internalVector(),
        weights.boundaryData().value(),
        dst.mesh().faceOwners(),
        dst.mesh().faceNeighbors(),
        src.boundaryData().value()
    );
    auto nInternalFaces = dst.mesh().nInternalFaces();
    auto nBoundaryFaces = dst.mesh().nBoundaryFaces();

    NeoN::parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx facei) {
            auto own = ownerS[facei];
            auto nei = neighS[facei];
            dstS[facei] = weightS[facei] * srcS[own] + (1 - weightS[facei]) * srcS[nei];
        },
        "computeLinearInterpolationInternal"
    );

    NeoN::parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) { dstB[bfi] = weightB[bfi] * boundS[bfi]; },
        "computeLinearInterpolationBoundary"
    );

    auto nProcBoundaryFaces = dst.mesh().nProcBoundaryFaces();
    if (nProcBoundaryFaces > 0)
    {
        const auto bfOwners = dst.mesh().boundaryMesh().faceOwners().view();
        NeoN::parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                auto bcfacei = nBoundaryFaces + procFacei;
                auto own = bfOwners[bcfacei];
                dstB[bcfacei] =
                    weightB[bcfacei] * srcS[own] + (1 - weightB[bcfacei]) * boundS[bcfacei];
            },
            "computeLinearInterpolationProcBoundary"
        );
    }
}

#define NF_DECLARE_COMPUTE_IMP_LIN_INT(TYPENAME)                                                   \
    template void computeLinearInterpolation<                                                      \
        TYPENAME>(const VolumeField<TYPENAME>&, const SurfaceField<scalar>&, SurfaceField<TYPENAME>&)

#if NEON_INSTANTIATE_PASSIVE
NF_DECLARE_COMPUTE_IMP_LIN_INT(scalar);
NF_DECLARE_COMPUTE_IMP_LIN_INT(Vec3);
NF_DECLARE_COMPUTE_IMP_LIN_INT(Tensor);
NF_DECLARE_COMPUTE_IMP_LIN_INT(SymmTensor);
#endif

#if NEON_INSTANTIATE_ACTIVE
NF_DECLARE_COMPUTE_IMP_LIN_INT(ad::instantiation::Scalar);
template class Linear<ad::instantiation::Scalar>;
NF_DECLARE_COMPUTE_IMP_LIN_INT(ad::instantiation::Vec3);
template class Linear<ad::instantiation::Vec3>;

NF_DECLARE_COMPUTE_IMP_LIN_INT(ad::instantiation::Tensor);
template class Linear<ad::instantiation::Tensor>;
NF_DECLARE_COMPUTE_IMP_LIN_INT(ad::instantiation::SymmTensor);
template class Linear<ad::instantiation::SymmTensor>;

template class Linear<ad::instantiation::Scalar, ad::instantiation::Scalar>;
template class Linear<ad::instantiation::Vec3, ad::instantiation::Scalar>;
#endif

// template class Linear<scalar>;
// template class Linear<Vec3>;

} // namespace NeoN
