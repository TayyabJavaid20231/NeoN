// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "ad/instantiationTypes.hpp"
#include <memory>
#include <type_traits>

#include "NeoN/core/error.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/limitedCorrected.hpp"

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType>
void computeLimitedCorrectedFaceNormalGrad(
    const VolumeField<ValueType>& volField,
    const std::shared_ptr<GeometryScheme> geometryScheme,
    scalar limitCoeff,
    SurfaceField<ValueType>& surfaceField
)
{
    if constexpr (std::is_same_v<ValueType, ScalarComponentType<ValueType>>)
    {
        const UnstructuredMesh& mesh = surfaceField.mesh();
        const auto& exec = surfaceField.exec();

        // Compute cell-centred gradient via Gauss-Green
        GaussGreenGradT<ScalarComponentType<ValueType>> gradScheme(exec, mesh);
        VolumeField<Vec3T<ValueType>> gradPhi = gradScheme.grad(volField);

        const auto [owners, neighbors, boundaryFaceOwners] =
            views(mesh.faceOwners(), mesh.faceNeighbors(), mesh.boundaryMesh().faceOwners());

        const auto
            [phif,
             phifB,
             phi,
             phiBCValue,
             nonOrthDeltaCoeffs,
             nonOrthDeltaCoeffsB,
             weights,
             corrVec] =
                views(
                    surfaceField.internalVector(),
                    surfaceField.boundaryData().value(),
                    volField.internalVector(),
                    volField.boundaryData().value(),
                    geometryScheme->nonOrthDeltaCoeffs().internalVector(),
                    geometryScheme->nonOrthDeltaCoeffs().boundaryData().value(),
                    geometryScheme->weights().internalVector(),
                    geometryScheme->nonOrthCorrectionVec3s().internalVector()
                );

        const auto gradPhiV = gradPhi.internalVector().view();

        auto nInternalFaces = mesh.nInternalFaces();
        auto nBoundaryFaces = mesh.nBoundaryFaces();
        const scalar lc = limitCoeff;
        const scalar oneMinusLc = scalar(1) - lc;

        NeoN::parallelFor(
            exec,
            {0, nInternalFaces},
            NEON_LAMBDA(const localIdx facei) {
                auto ortho =
                    nonOrthDeltaCoeffs[facei] * (phi[neighbors[facei]] - phi[owners[facei]]);
                auto interpGrad = weights[facei] * gradPhiV[owners[facei]]
                                + (scalar(1) - weights[facei]) * gradPhiV[neighbors[facei]];
                auto corr = corrVec[facei] & interpGrad;

                // Limiter: bounds the correction relative to the orthogonal part
                auto absCorr = NeoN::detail::branchAbs(corr);
                auto limiter = (absCorr > scalar(0))
                                 ? NeoN::detail::branchMin(
                                       lc * NeoN::detail::branchAbs(ortho)
                                           / (oneMinusLc * absCorr + ROOTVSMALL),
                                       ScalarComponentType<ValueType>(1)
                                   )
                                 : scalar(1);

                phif[facei] = ortho + limiter * corr;
            },
            "computeLimitedCorrectedFaceNormalGradInternal"
        );

        // corrVec is zero at boundaries — boundary snGrad reduces to the uncorrected form.
        NeoN::parallelFor(
            exec,
            {0, nBoundaryFaces},
            NEON_LAMBDA(const localIdx bfi) {
                auto own = boundaryFaceOwners[bfi];
                phifB[bfi] = nonOrthDeltaCoeffsB[bfi] * (phiBCValue[bfi] - phi[own]);
            },
            "computeLimitedCorrectedFaceNormalGradBoundary"
        );

#ifdef NF_WITH_MPI_SUPPORT
        // Processor faces: full limited non-orthogonal correction.
        // Same form as the internal loop, with the neighbour cell gradient halo-exchanged.
        auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
        if (nProcBoundaryFaces > 0)
        {
            // Halo-exchange the neighbour cell gradient into gradPhi's processor tail via the
            // standard field BC path (gradPhi carries processor BCs, see GaussGreenGrad::grad);
            // gradPhi.boundaryData().value() is indexed by boundary-face index.
            gradPhi.correctBoundaryConditions();
            const auto [weightsB, corrVecB, gradNeiV] = views(
                geometryScheme->weights().boundaryData().value(),
                geometryScheme->nonOrthCorrectionVec3s().boundaryData().value(),
                gradPhi.boundaryData().value()
            );
            NeoN::parallelFor(
                exec,
                {0, nProcBoundaryFaces},
                NEON_LAMBDA(const localIdx procFacei) {
                    auto bcfacei = nBoundaryFaces + procFacei;
                    auto own = boundaryFaceOwners[bcfacei];
                    auto ortho = nonOrthDeltaCoeffsB[bcfacei] * (phiBCValue[bcfacei] - phi[own]);
                    auto interpGrad = weightsB[bcfacei] * gradPhiV[own]
                                    + (scalar(1) - weightsB[bcfacei]) * gradNeiV[bcfacei];
                    auto corr = corrVecB[bcfacei] & interpGrad;
                    auto absCorr = NeoN::detail::branchAbs(corr);
                    auto limiter = (absCorr > scalar(0))
                                     ? NeoN::detail::branchMin(
                                           lc * NeoN::detail::branchAbs(ortho)
                                               / (oneMinusLc * absCorr + ROOTVSMALL),
                                           ScalarComponentType<ValueType>(1)
                                       )
                                     : scalar(1);
                    phifB[bcfacei] = ortho + limiter * corr;
                },
                "computeLimitedCorrectedFaceNormalGradProcBoundary"
            );
        }
#endif
    }
    else if constexpr (NeoN::detail::isVec3T<ValueType>)
    {
        const UnstructuredMesh& mesh = surfaceField.mesh();
        const auto& exec = surfaceField.exec();

        GaussGreenGradT<ScalarComponentType<ValueType>> gradScheme(exec, mesh);
        VolumeField<TensorT<ScalarComponentType<ValueType>>> gradPhi =
            gradScheme.gradTensor(volField);

        const auto [owners, neighbors, boundaryFaceOwners] =
            views(mesh.faceOwners(), mesh.faceNeighbors(), mesh.boundaryMesh().faceOwners());

        const auto
            [phif,
             phifB,
             phi,
             phiBCValue,
             nonOrthDeltaCoeffs,
             nonOrthDeltaCoeffsB,
             weights,
             corrVec] =
                views(
                    surfaceField.internalVector(),
                    surfaceField.boundaryData().value(),
                    volField.internalVector(),
                    volField.boundaryData().value(),
                    geometryScheme->nonOrthDeltaCoeffs().internalVector(),
                    geometryScheme->nonOrthDeltaCoeffs().boundaryData().value(),
                    geometryScheme->weights().internalVector(),
                    geometryScheme->nonOrthCorrectionVec3s().internalVector()
                );

        const auto gradPhiV = gradPhi.internalVector().view();

        auto nInternalFaces = mesh.nInternalFaces();
        auto nBoundaryFaces = mesh.nBoundaryFaces();
        const scalar lc = limitCoeff;
        const scalar oneMinusLc = scalar(1) - lc;

        NeoN::parallelFor(
            exec,
            {0, nInternalFaces},
            NEON_LAMBDA(const localIdx facei) {
                auto ortho =
                    nonOrthDeltaCoeffs[facei] * (phi[neighbors[facei]] - phi[owners[facei]]);
                auto interpGrad = weights[facei] * gradPhiV[owners[facei]]
                                + (scalar(1) - weights[facei]) * gradPhiV[neighbors[facei]];
                auto corr = interpGrad & corrVec[facei];

                // Limiter on the magnitudes — bounds the correction relative to the orthogonal part
                auto absCorr = mag(corr);
                auto limiter = (absCorr > scalar(0))
                                 ? NeoN::detail::branchMin(
                                       lc * mag(ortho) / (oneMinusLc * absCorr + ROOTVSMALL),
                                       ScalarComponentType<ValueType>(1)
                                   )
                                 : scalar(1);

                phif[facei] = ortho + limiter * corr;
            },
            "computeLimitedCorrectedFaceNormalGradInternalVec3"
        );

        NeoN::parallelFor(
            exec,
            {0, nBoundaryFaces},
            NEON_LAMBDA(const localIdx bfi) {
                auto own = boundaryFaceOwners[bfi];
                phifB[bfi] = nonOrthDeltaCoeffsB[bfi] * (phiBCValue[bfi] - phi[own]);
            },
            "computeLimitedCorrectedFaceNormalGradBoundaryVec3"
        );

#ifdef NF_WITH_MPI_SUPPORT
        // Processor faces: full limited non-orthogonal correction, the component-wise
        // corrected snGrad. Neighbour gradient tensor halo-exchanged.
        auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
        if (nProcBoundaryFaces > 0)
        {
            // See the scalar branch: gradPhi (Tensor) carries processor BCs, so
            // correctBoundaryConditions() halo-exchanges the neighbour cell gradient into its tail.
            gradPhi.correctBoundaryConditions();
            const auto [weightsB, corrVecB, gradNeiV] = views(
                geometryScheme->weights().boundaryData().value(),
                geometryScheme->nonOrthCorrectionVec3s().boundaryData().value(),
                gradPhi.boundaryData().value()
            );
            NeoN::parallelFor(
                exec,
                {0, nProcBoundaryFaces},
                NEON_LAMBDA(const localIdx procFacei) {
                    auto bcfacei = nBoundaryFaces + procFacei;
                    auto own = boundaryFaceOwners[bcfacei];
                    auto ortho = nonOrthDeltaCoeffsB[bcfacei] * (phiBCValue[bcfacei] - phi[own]);
                    auto interpGrad = weightsB[bcfacei] * gradPhiV[own]
                                    + (scalar(1) - weightsB[bcfacei]) * gradNeiV[bcfacei];
                    auto corr = interpGrad & corrVecB[bcfacei];
                    auto absCorr = mag(corr);
                    auto limiter = (absCorr > scalar(0))
                                     ? NeoN::detail::branchMin(
                                           lc * mag(ortho) / (oneMinusLc * absCorr + ROOTVSMALL),
                                           ScalarComponentType<ValueType>(1)
                                       )
                                     : scalar(1);
                    phifB[bcfacei] = ortho + limiter * corr;
                },
                "computeLimitedCorrectedFaceNormalGradProcBoundaryVec3"
            );
        }
#endif
    }
}

#define NF_DECLARE_COMPUTE_LIMITED_CORRECTED_FNG(TYPENAME)                                         \
    template void computeLimitedCorrectedFaceNormalGrad<                                           \
        TYPENAME>(const VolumeField<TYPENAME>&, const std::shared_ptr<GeometryScheme>, scalar, SurfaceField<TYPENAME>&)

#if NEON_INSTANTIATE_PASSIVE
NF_DECLARE_COMPUTE_LIMITED_CORRECTED_FNG(scalar);
NF_DECLARE_COMPUTE_LIMITED_CORRECTED_FNG(Vec3);
#endif
#if NEON_INSTANTIATE_ACTIVE
NF_DECLARE_COMPUTE_LIMITED_CORRECTED_FNG(ad::instantiation::Scalar);
NF_DECLARE_COMPUTE_LIMITED_CORRECTED_FNG(ad::instantiation::Vec3);
#endif

template<typename ValueType>
void computeLimitedCorrectionTerm(
    const VolumeField<ValueType>& volField,
    const std::shared_ptr<GeometryScheme> geometryScheme,
    scalar limitCoeff,
    SurfaceField<ValueType>& corrField
)
{
    if constexpr (std::is_same_v<ValueType, ScalarComponentType<ValueType>>)
    {
        const UnstructuredMesh& mesh = corrField.mesh();
        const auto& exec = corrField.exec();

        GaussGreenGradT<ScalarComponentType<ValueType>> gradScheme(exec, mesh);
        VolumeField<Vec3T<ValueType>> gradPhi = gradScheme.grad(volField);

        const auto [owners, neighbors] = views(mesh.faceOwners(), mesh.faceNeighbors());

        const auto [corrf, phi, nonOrthDeltaCoeffs, weights, corrVec] = views(
            corrField.internalVector(),
            volField.internalVector(),
            geometryScheme->nonOrthDeltaCoeffs().internalVector(),
            geometryScheme->weights().internalVector(),
            geometryScheme->nonOrthCorrectionVec3s().internalVector()
        );

        const auto gradPhiV = gradPhi.internalVector().view();
        auto nInternalFaces = mesh.nInternalFaces();
        const scalar lc = limitCoeff;
        const scalar oneMinusLc = scalar(1) - lc;

        NeoN::parallelFor(
            exec,
            {0, nInternalFaces},
            NEON_LAMBDA(const localIdx facei) {
                auto ortho =
                    nonOrthDeltaCoeffs[facei] * (phi[neighbors[facei]] - phi[owners[facei]]);
                auto interpGrad = weights[facei] * gradPhiV[owners[facei]]
                                + (scalar(1) - weights[facei]) * gradPhiV[neighbors[facei]];
                auto corr = corrVec[facei] & interpGrad;

                auto absCorr = NeoN::detail::branchAbs(corr);
                auto limiter = (absCorr > scalar(0))
                                 ? NeoN::detail::branchMin(
                                       lc * NeoN::detail::branchAbs(ortho)
                                           / (oneMinusLc * absCorr + ROOTVSMALL),
                                       ScalarComponentType<ValueType>(1)
                                   )
                                 : scalar(1);

                corrf[facei] = limiter * corr;
            },
            "computeLimitedCorrectionTermInternal"
        );
        // The Laplacian RHS update consumes only internal-face correction terms
        // (corrField.boundaryData() is never read). Make that contract explicit and
        // safe rather than relying on zero-init: zero the boundary so a future RHS
        // change that iterates boundary faces reads a defined value.
        NeoN::fill(corrField.boundaryData().value(), zero<ValueType>());
    }
    else if constexpr (NeoN::detail::isVec3T<ValueType>)
    {
        const UnstructuredMesh& mesh = corrField.mesh();
        const auto& exec = corrField.exec();

        GaussGreenGradT<ScalarComponentType<ValueType>> gradScheme(exec, mesh);
        VolumeField<TensorT<ScalarComponentType<ValueType>>> gradPhi =
            gradScheme.gradTensor(volField);

        const auto [owners, neighbors] = views(mesh.faceOwners(), mesh.faceNeighbors());

        const auto [corrf, phi, nonOrthDeltaCoeffs, weights, corrVec] = views(
            corrField.internalVector(),
            volField.internalVector(),
            geometryScheme->nonOrthDeltaCoeffs().internalVector(),
            geometryScheme->weights().internalVector(),
            geometryScheme->nonOrthCorrectionVec3s().internalVector()
        );

        const auto gradPhiV = gradPhi.internalVector().view();
        auto nInternalFaces = mesh.nInternalFaces();
        const scalar lc = limitCoeff;
        const scalar oneMinusLc = scalar(1) - lc;

        NeoN::parallelFor(
            exec,
            {0, nInternalFaces},
            NEON_LAMBDA(const localIdx facei) {
                auto ortho =
                    nonOrthDeltaCoeffs[facei] * (phi[neighbors[facei]] - phi[owners[facei]]);
                auto interpGrad = weights[facei] * gradPhiV[owners[facei]]
                                + (scalar(1) - weights[facei]) * gradPhiV[neighbors[facei]];
                auto corr = interpGrad & corrVec[facei];

                auto absCorr = mag(corr);
                auto limiter = (absCorr > scalar(0))
                                 ? NeoN::detail::branchMin(
                                       lc * mag(ortho) / (oneMinusLc * absCorr + ROOTVSMALL),
                                       ScalarComponentType<ValueType>(1)
                                   )
                                 : scalar(1);

                corrf[facei] = limiter * corr;
            },
            "computeLimitedCorrectionTermInternalVec3"
        );
        // boundary correction not consumed by the Laplacian RHS; zero it explicitly
        NeoN::fill(corrField.boundaryData().value(), zero<ValueType>());
    }
}

#define NF_DECLARE_COMPUTE_LIMITED_CORRECTION_TERM(TYPENAME)                                       \
    template void computeLimitedCorrectionTerm<                                                    \
        TYPENAME>(const VolumeField<TYPENAME>&, const std::shared_ptr<GeometryScheme>, scalar, SurfaceField<TYPENAME>&)

#if NEON_INSTANTIATE_PASSIVE
NF_DECLARE_COMPUTE_LIMITED_CORRECTION_TERM(scalar);
NF_DECLARE_COMPUTE_LIMITED_CORRECTION_TERM(Vec3);
#endif
#if NEON_INSTANTIATE_ACTIVE
NF_DECLARE_COMPUTE_LIMITED_CORRECTION_TERM(ad::instantiation::Scalar);
NF_DECLARE_COMPUTE_LIMITED_CORRECTION_TERM(ad::instantiation::Vec3);
#endif

#ifdef NEON_APPLICATION_AD_WIDTH
template class LimitedCorrected<ad::instantiation::Scalar>;
template class LimitedCorrected<ad::instantiation::Vec3>;
#endif

} // namespace NeoN
