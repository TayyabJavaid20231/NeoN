// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "ad/instantiationTypes.hpp"
#include <memory>

#include "NeoN/finiteVolume/cellCentred/interpolation/upwind.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType, typename FluxType>
void computeUpwindInterpolation(
    const VolumeField<ValueType>& src,
    const SurfaceField<FluxType>& flux,
    const SurfaceField<scalar>& weights,
    SurfaceField<ValueType>& dst
)
{
    const auto exec = dst.exec();
    auto dstS = dst.internalVector().view();
    auto dstB = dst.boundaryData().value().view();
    const auto [srcS, weightB, ownerS, neighS, boundS, fluxS] = views(
        src.internalVector(),
        weights.boundaryData().value(),
        dst.mesh().faceOwners(),
        dst.mesh().faceNeighbors(),
        src.boundaryData().value(),
        flux.internalVector()
    );
    auto nInternalFaces = dst.mesh().nInternalFaces();
    auto nBoundaryFaces = dst.mesh().nBoundaryFaces();

    parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx facei) {
            if (fluxS[facei] >= 0)
            {
                dstS[facei] = srcS[ownerS[facei]];
            }
            else
            {
                dstS[facei] = srcS[neighS[facei]];
            }
        },
        "computeUpwindInterpolationInternal"
    );

    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) { dstB[bfi] = weightB[bfi] * boundS[bfi]; },
        "computeUpwindInterpolationBoundary"
    );

    auto nProcBoundaryFaces = dst.mesh().nProcBoundaryFaces();
    if (nProcBoundaryFaces > 0)
    {
        const auto bfOwners = dst.mesh().boundaryMesh().faceOwners().view();
        const auto bFluxV = flux.boundaryData().value().view();
        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                auto bcfacei = nBoundaryFaces + procFacei;
                auto own = bfOwners[bcfacei];
                dstB[bcfacei] = bFluxV[bcfacei] >= 0 ? srcS[own] : boundS[bcfacei];
            },
            "computeUpwindInterpolationProcBoundary"
        );
    }
}


template<typename ValueType, typename FluxType>
void computeUpwindInterpolationWeights(
    const SurfaceField<FluxType>& flux,
    const VolumeField<ValueType>& src,
    SurfaceField<scalar>& weights
)
{
    const auto exec = src.exec();
    const auto [weightS, weightB, fluxS] =
        views(weights.internalVector(), weights.boundaryData().value(), flux.internalVector());
    auto nInternalFaces = src.mesh().nInternalFaces();
    auto nBoundaryFaces = src.mesh().nBoundaryFaces();

    parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx facei) { weightS[facei] = fluxS[facei] >= 0 ? 1 : 0; },
        "computeUpwindWeightsInternal"
    );

    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) { weightB[bfi] = 1.0; },
        "computeUpwindWeightsBoundary"
    );

    auto nProcBoundaryFaces = src.mesh().nProcBoundaryFaces();
    if (nProcBoundaryFaces > 0)
    {
        const auto bFluxV = flux.boundaryData().value().view();
        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                auto bcfacei = nBoundaryFaces + procFacei;
                weightB[bcfacei] = bFluxV[bcfacei] >= 0 ? scalar(1) : scalar(0);
            },
            "computeUpwindWeightsProcBoundary"
        );
    }
}

#define NF_DECLARE_COMPUTE_IMP_UPW_INT(TYPENAME)                                                   \
    template void computeUpwindInterpolation<                                                      \
        TYPENAME>(const VolumeField<TYPENAME>&, const SurfaceField<scalar>&, const SurfaceField<scalar>&, SurfaceField<TYPENAME>&)

#if NEON_INSTANTIATE_PASSIVE
NF_DECLARE_COMPUTE_IMP_UPW_INT(scalar);
NF_DECLARE_COMPUTE_IMP_UPW_INT(Vec3);
#endif
#if NEON_INSTANTIATE_ACTIVE
NF_DECLARE_COMPUTE_IMP_UPW_INT(ad::instantiation::Scalar);
NF_DECLARE_COMPUTE_IMP_UPW_INT(ad::instantiation::Vec3);
#endif

#define NF_DECLARE_COMPUTE_IMP_UPW_INT_W(TYPENAME)                                                 \
    template void computeUpwindInterpolationWeights<                                               \
        TYPENAME>(const SurfaceField<scalar>&, const VolumeField<TYPENAME>&, SurfaceField<scalar>&)

#if NEON_INSTANTIATE_PASSIVE
NF_DECLARE_COMPUTE_IMP_UPW_INT_W(scalar);
NF_DECLARE_COMPUTE_IMP_UPW_INT_W(Vec3);
#endif
#if NEON_INSTANTIATE_ACTIVE
NF_DECLARE_COMPUTE_IMP_UPW_INT_W(ad::instantiation::Scalar);
NF_DECLARE_COMPUTE_IMP_UPW_INT_W(ad::instantiation::Vec3);
#endif

#define NF_ACTIVE_DECLARE_COMPUTE_IMP_UPW_INT(TYPENAME)                                            \
    template void computeUpwindInterpolation<TYPENAME>(                                            \
        const VolumeField<TYPENAME>&,                                                              \
        const SurfaceField<ad::instantiation::Scalar>&,                                            \
        const SurfaceField<scalar>&,                                                               \
        SurfaceField<TYPENAME>&                                                                    \
    )

#if NEON_INSTANTIATE_ACTIVE
NF_ACTIVE_DECLARE_COMPUTE_IMP_UPW_INT(ad::instantiation::Scalar);
NF_ACTIVE_DECLARE_COMPUTE_IMP_UPW_INT(ad::instantiation::Vec3);
#endif

#define NF_ACTIVE_DECLARE_COMPUTE_IMP_UPW_INT_W(TYPENAME)                                          \
    template void computeUpwindInterpolationWeights<TYPENAME>(                                     \
        const SurfaceField<ad::instantiation::Scalar>&, const VolumeField<TYPENAME>&, SurfaceField<scalar>&       \
    )

#if NEON_INSTANTIATE_ACTIVE
NF_ACTIVE_DECLARE_COMPUTE_IMP_UPW_INT_W(ad::instantiation::Scalar);
NF_ACTIVE_DECLARE_COMPUTE_IMP_UPW_INT_W(ad::instantiation::Vec3);
#endif


#if NEON_INSTANTIATE_ACTIVE
template class Upwind<ad::instantiation::Scalar, ad::instantiation::Scalar>;
template class Upwind<ad::instantiation::Vec3, ad::instantiation::Scalar>;
#endif

#ifdef NEON_APPLICATION_AD_WIDTH
template class Upwind<ad::instantiation::Scalar>;
template class Upwind<ad::instantiation::Vec3>;
#endif

} // namespace NeoN
