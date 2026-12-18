// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "ad/instantiationTypes.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/ad/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/surfaceIntegrate.hpp"

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType>
void surfaceIntegrate(
    const Executor& exec,
    localIdx nInternalFaces,
    View<const label> internalFaceNeighbors,
    View<const label> internalFaceOwners,
    View<const label> boundaryFaceOwners,
    View<const ValueType> flux,
    View<const ValueType> bFlux,
    View<const scalar> v,
    View<ValueType> res,
    const dsl::CoeffFor<ValueType> operatorScaling
)
{
    auto nCells = v.size();
    const auto nBoundaryFaces = boundaryFaceOwners.size();
    parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx i) {
            Kokkos::atomic_add(&res[internalFaceOwners[i]], flux[i]);
            Kokkos::atomic_sub(&res[internalFaceNeighbors[i]], flux[i]);
        },
        "surfaceIntegrateInternalFaces"
    );

    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto own = boundaryFaceOwners[bfi];
            Kokkos::atomic_add(&res[own], bFlux[bfi]);
        },
        "surfaceIntegrateBoundaryFaces"
    );

    parallelFor(
        exec,
        {0, nCells},
        NEON_LAMBDA(const localIdx celli) { res[celli] *= operatorScaling[celli] / v[celli]; },
        "surfaceIntegrateInternalCells"
    );
}

#define NF_DECLARE_COMPUTE_IMP_INT(TYPENAME)                                                       \
    template void surfaceIntegrate<TYPENAME>(                                                      \
        const Executor&,                                                                           \
        localIdx,                                                                                  \
        View<const label>,                                                                         \
        View<const label>,                                                                         \
        View<const label>,                                                                         \
        View<const TYPENAME>,                                                                      \
        View<const TYPENAME>,                                                                      \
        View<const scalar>,                                                                        \
        View<TYPENAME>,                                                                            \
        const dsl::CoeffFor<TYPENAME>                                                              \
    )

#if NEON_INSTANTIATE_PASSIVE
NF_DECLARE_COMPUTE_IMP_INT(scalar);
NF_DECLARE_COMPUTE_IMP_INT(Vec3);
#endif
#if NEON_INSTANTIATE_ACTIVE
NF_DECLARE_COMPUTE_IMP_INT(ad::instantiation::Scalar);
NF_DECLARE_COMPUTE_IMP_INT(ad::instantiation::Vec3);
#endif

// instantiate the template class
#if NEON_INSTANTIATE_PASSIVE
template class SurfaceIntegrate<scalar>;
template class SurfaceIntegrate<Vec3>;
#endif
#if NEON_INSTANTIATE_ACTIVE
template class SurfaceIntegrate<ad::instantiation::Scalar>;
template class SurfaceIntegrate<ad::instantiation::Vec3>;
#endif

};
