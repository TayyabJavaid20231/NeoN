// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "ad/instantiationTypes.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenLaplacian.hpp"
#include "NeoN/ad/scalar.hpp"   // for the Dual instantiation

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType, typename CoeffType>
void computeLaplacianExp(
    const FaceNormalGradient<ValueType>& faceNormalGradient,
    const SurfaceField<CoeffType>& gamma,
    const VolumeField<ValueType>& phi,
    Vector<ValueType>& lapPhi,
    const dsl::CoeffFor<ValueType> operatorScaling
)
{
    const UnstructuredMesh& mesh = phi.mesh();
    const auto exec = phi.exec();

    SurfaceField<ValueType> faceNormalGrad = faceNormalGradient.faceNormalGrad(phi);

    const auto [owners, neighbors, boundaryFaceOwners] =
        views(mesh.faceOwners(), mesh.faceNeighbors(), mesh.boundaryMesh().faceOwners());

    const auto [result, faceAreas, fnGrad, vol] =
        views(lapPhi, mesh.faceAreas(), faceNormalGrad.internalVector(), mesh.cellVolumes());
    const auto fnGradB = faceNormalGrad.boundaryData().value().view();
    const auto gammaV = gamma.internalVector().view();
    const auto gammaB = gamma.boundaryData().value().view();

    auto nInternalFaces = mesh.nInternalFaces();
    auto nBoundaryFaces = mesh.nBoundaryFaces();

    parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx i) {
            ValueType flux = gammaV[i] * faceAreas[i] * fnGrad[i];
            Kokkos::atomic_add(&result[owners[i]], flux);
            Kokkos::atomic_sub(&result[neighbors[i]], flux);
        },
        "computeLaplacianExplicitInternal"
    );

    const auto bFaceAreas = mesh.boundaryMesh().faceAreas().view();
    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto own = boundaryFaceOwners[bfi];
            ValueType valueOwn = gammaB[bfi] * bFaceAreas[bfi] * fnGradB[bfi];
            Kokkos::atomic_add(&result[own], valueOwn);
        },
        "computeLaplacianExplicitBoundary"
    );

    parallelFor(
        exec,
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx celli) { result[celli] *= operatorScaling[celli] / vol[celli]; },
        "computeLaplacianExplicitCells"
    );
}

template<
    typename FieldValueType,
    typename AssemblyType = FieldValueType,
    typename CoeffType = scalar>
void computeLaplacianProcBoundImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<CoeffType>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::CoeffFor<FieldValueType> coeff,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient
)
{
    const auto exec = phi.exec();
    const auto& mesh = phi.mesh();

    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
    if (nProcBoundaryFaces == 0) return;
    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    const auto [bGammaV, bDeltaCoeffs, boundaryFaceOwner] = views(
        gamma.boundaryData().value(),
        faceNormalGradient.deltaCoeffs().boundaryData().value(),
        mesh.boundaryMesh().faceOwners()
    );
    const auto bcMagSf = mesh.boundaryMesh().faceAreas().view();

    auto bValues = ls.offDiagonalMatrix().values().view();
    auto bndDiagValues = ls.boundaryMatrix().values().view();

    auto values = ls.matrix().values().view();
    const auto rowOrderV = mesh.boundaryMesh().getRowOrderWriteIndex().view();

    parallelFor(
        exec,
        {0, nProcBoundaryFaces},
        NEON_LAMBDA(const localIdx procFacei) {
            auto bcfacei = nBoundaryFaces + procFacei;
            auto cell = boundaryFaceOwner[bcfacei];
            auto ownCoeff = coeff[cell];

            // gamma is CoeffType; the matrix entry is AssemblyType. Convert explicitly
            // so Dual gamma degrades to its primal when assembled into a real matrix.
            auto flux = bGammaV[bcfacei] * bcMagSf[bcfacei] * bDeltaCoeffs[bcfacei];
            auto value = flux * ownCoeff * one<AssemblyType>();

            Kokkos::atomic_sub(&values[ma.diagIdx(cell)], value);
            bValues[rowOrderV[procFacei]] += value;
            bndDiagValues[bcfacei] += value;
        },
        "computeInterfaceLaplacianCoefficients"
    );
}


template<
    typename FieldValueType,
    typename AssemblyType = FieldValueType,
    typename CoeffType = scalar>
void computeLaplacianBoundImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<CoeffType>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::CoeffFor<FieldValueType> operatorScaling,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient
)
{
    const auto exec = phi.exec();
    const auto& mesh = phi.mesh();

    const auto [magFaceArea, boundaryFaceOwners] =
        views(mesh.faceAreas(), mesh.boundaryMesh().faceOwners());

    const auto bGammaV = gamma.boundaryData().value().view();
    const auto bDeltaCoeffs = faceNormalGradient.deltaCoeffs().boundaryData().value().view();

    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    auto values = ls.matrix().values().view();

    auto [refGradient, valueFraction, refValue] = views(
        phi.boundaryData().refGrad(),
        phi.boundaryData().valueFraction(),
        phi.boundaryData().refValue()
    );

    auto rhs = ls.rhs().view();
    auto bRhs = ls.boundaryRhs().view();
    auto bValues = ls.boundaryMatrix().values().view();

    const auto nInternalFaces = mesh.nInternalFaces();
    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    const auto bFaceAreas = mesh.boundaryMesh().faceAreas().view();
    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto ownRow = boundaryFaceOwners[bfi];

            auto ownRowCoeff = operatorScaling[ownRow];

            auto refValFrac = valueFraction[bfi];
            auto refGradFrac = 1.0 - refValFrac;
            auto flux = bGammaV[bfi] * bFaceAreas[bfi];
            auto fluxContrib =
                flux * ownRowCoeff * refValFrac * bDeltaCoeffs[bfi] * one<AssemblyType>();

            bValues[bfi] += fluxContrib;
            Kokkos::atomic_sub(&values[ma.diagIdx(ownRow)], fluxContrib);

            auto valueRhs =
                flux * ownRowCoeff
                * (refValFrac * bDeltaCoeffs[bfi] * refValue[bfi] + refGradFrac * refGradient[bfi]);
            Kokkos::atomic_sub(&rhs[ownRow], valueRhs);
            bRhs[bfi] += valueRhs;
        },
        "computeInterfaceLaplacianCoefficients"
    );

    if constexpr (NeoN::detail::isVec3T<FieldValueType>)
    {
        const auto bcs = phi.boundaryConditions();
        bool anyImplicit = false;
        for (const auto& bc : bcs)
        {
            if (bc.attributes().transformImplicit)
            {
                anyImplicit = true;
                break;
            }
        }

        if (anyImplicit)
        {
            auto diagCmptV = ls.ensureDiagCmpt().view();
            const auto bUnitNormals = mesh.boundaryMesh().faceUnitNormals().view();

            for (localIdx patchID = 0; patchID < mesh.nBoundaries(); ++patchID)
            {
                if (!bcs[static_cast<size_t>(patchID)].attributes().transformImplicit)
                {
                    continue;
                }
                const auto [start, end] = phi.boundaryData().range(patchID);
                parallelFor(
                    exec,
                    {start, end},
                    NEON_LAMBDA(const localIdx bfi) {
                        const auto own = boundaryFaceOwners[bfi];
                        const auto n = bUnitNormals[bfi];
                        const auto w = bGammaV[bfi] * bFaceAreas[bfi] * operatorScaling[own]
                                       * bDeltaCoeffs[bfi];
                        Kokkos::atomic_add(&diagCmptV[own][0], w * Kokkos::abs(n[0]));
                        Kokkos::atomic_add(&diagCmptV[own][1], w * Kokkos::abs(n[1]));
                        Kokkos::atomic_add(&diagCmptV[own][2], w * Kokkos::abs(n[2]));
                    },
                    "computeImplicitTransformDiag"
                );
            }
        }
    }
}

template<typename FieldValueType, typename AssemblyType, typename CoeffType>
void computeLaplacianNonOrthCorrImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<CoeffType>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::CoeffFor<FieldValueType> coeff,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient
)
{
    if (!faceNormalGradient.hasImplicitCorrection()) return;

    const UnstructuredMesh& mesh = phi.mesh();
    const auto exec = phi.exec();
    const auto nInternalFaces = mesh.nInternalFaces();

    const auto [ownV, neiV] = views(mesh.faceOwners(), mesh.faceNeighbors());
    const auto [gammaV, magFaceArea] = views(gamma.internalVector(), mesh.faceAreas());

    SurfaceField<FieldValueType> corrField(
        exec, "snGradCorr", mesh, createCalculatedBCs<SurfaceBoundary<FieldValueType>>(mesh)
    );
    faceNormalGradient.implicitCorrection(phi, corrField);

    const auto corrV = corrField.internalVector().view();
    auto rhs = ls.rhs().view();

    const bool storeFfc = ls.keepFaceFluxCorrection()
                       && std::is_same_v<FieldValueType, ScalarComponentType<FieldValueType>>;
    auto& ffcPtr = ls.faceFluxCorrection();
    const auto ffcSize = storeFfc ? nInternalFaces : localIdx {0};
    if (!ffcPtr || ffcPtr->size() != ffcSize)
    {
        ffcPtr = std::make_shared<Vector<FieldValueType>>(exec, ffcSize, zero<FieldValueType>());
    }
    auto ffc = ffcPtr->view();

    parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx facei) {
            auto corrFlux = corrV[facei] * gammaV[facei] * magFaceArea[facei];
            auto own = ownV[facei];
            auto nei = neiV[facei];
            Kokkos::atomic_sub(&rhs[own], corrFlux * coeff[own]);
            Kokkos::atomic_add(&rhs[nei], corrFlux * coeff[nei]);
            if (storeFfc)
            {
                ffc[facei] = corrFlux * coeff[own];
            }
        },
        "computeLaplacianImplicitCorrection"
    );
}

template<
    typename FieldValueType,
    typename AssemblyType = FieldValueType,
    typename CoeffType = scalar>
void computeLaplacianIntImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<CoeffType>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::CoeffFor<FieldValueType> coeff,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient
)
{
    const UnstructuredMesh& mesh = phi.mesh();
    const auto exec = phi.exec();
    const auto matIt = ls.faceToMatrixAddress();
    const auto [ownV, neiV, boundaryFaceOwners] =
        views(mesh.faceOwners(), mesh.faceNeighbors(), mesh.boundaryMesh().faceOwners());

    const auto [gammaV, deltaCoeffs, magFaceArea] = views(
        gamma.internalVector(), faceNormalGradient.deltaCoeffs().internalVector(), mesh.faceAreas()
    );

    auto values = ls.matrix().values().view();

    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());

    const auto nInternalFaces = mesh.nInternalFaces();
    parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx facei) {
            auto ownRow = ownV[facei];
            auto neiRow = neiV[facei];

            auto ownCoeff = coeff[ownRow];
            auto neiCoeff = coeff[neiRow];

            auto flux =
                deltaCoeffs[facei] * gammaV[facei] * magFaceArea[facei] * one<AssemblyType>();

            values[ma.lowerIdx(neiRow, facei)] += flux * neiCoeff;
            values[ma.upperIdx(ownRow, facei)] += flux * ownCoeff;

            Kokkos::atomic_sub(&values[ma.diagIdx(ownRow)], flux * ownCoeff);
            Kokkos::atomic_sub(&values[ma.diagIdx(neiRow)], flux * neiCoeff);
        },
        "computeLocalLaplacianCoefficients"
    );
}

template<
    typename FieldValueType,
    typename AssemblyType = FieldValueType,
    typename CoeffType = scalar>
void computeLaplacianIntCellBasedImpl(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<CoeffType>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::CoeffFor<FieldValueType> coeff,
    const FaceNormalGradient<FieldValueType>& faceNormalGradient
)
{
    const UnstructuredMesh& mesh = phi.mesh();
    const auto exec = phi.exec();

    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());
    auto iterator = std::dynamic_pointer_cast<la::CellBasedIterator>(ls.getMeshIterator()->get());

    const auto [gammaV, deltaCoeffs, magFaceArea] = views(
        gamma.internalVector(), faceNormalGradient.deltaCoeffs().internalVector(), mesh.faceAreas()
    );

    auto cellBasedData = iterator->getCellBasedData();
    NF_ASSERT(
        cellBasedData != nullptr,
        "CellBasedData not initialized - call setComputeCellBasedData before invoking the "
        "cell-based kernel"
    );
    auto [cellFacesValues, cellFacesSegments] = cellBasedData->cellFaces.views();
    auto matrixColumnIdxV = cellBasedData->matrixColumnIdx.view();

    auto values = ls.matrix().values().view();

    parallelFor(
        exec,
        {0, iterator->size()},
        NEON_LAMBDA(const localIdx celli) {
            auto diagValue = zero<AssemblyType>();
            const auto numFaces = cellFacesSegments[celli + 1] - cellFacesSegments[celli];
            const auto startIdx = cellFacesSegments[celli];
            const auto cellCoeff = coeff[celli];

            for (localIdx i = 0; i < numFaces; ++i)
            {
                const auto faceIdx = cellFacesValues[startIdx + i];
                const auto offDiag = deltaCoeffs[faceIdx] * gammaV[faceIdx] * magFaceArea[faceIdx]
                                   * cellCoeff * one<AssemblyType>();

                values[matrixColumnIdxV[startIdx + i]] += offDiag;
                diagValue -= offDiag;
            }

            values[ma.diagIdx(celli)] += diagValue;
        },
        "cellBasedLaplacian::cellLoop"
    );
}

template<typename FieldValueType, typename AssemblyType, typename CoeffType>
void GaussGreenLaplacian<FieldValueType, AssemblyType, CoeffType>::laplacian(
    VolumeField<FieldValueType>& lapPhi,
    const SurfaceField<CoeffType>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::CoeffFor<FieldValueType> coeff
)
{
    computeLaplacianExp<FieldValueType, CoeffType>(
        faceNormalGradient_, gamma, phi, lapPhi.internalVector(), coeff
    );
}

template<typename FieldValueType, typename AssemblyType, typename CoeffType>
VolumeField<FieldValueType> GaussGreenLaplacian<FieldValueType, AssemblyType, CoeffType>::laplacian(
    const SurfaceField<CoeffType>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::CoeffFor<FieldValueType> coeff
) const
{
    std::string name = "laplacian(" + gamma.name + "," + phi.name + ")";
    VolumeField<FieldValueType> lapPhi(
        this->exec_,
        name,
        this->mesh_,
        createCalculatedBCs<VolumeBoundary<FieldValueType>>(this->mesh_)
    );
    NeoN::fill(lapPhi.internalVector(), zero<FieldValueType>());
    NeoN::fill(lapPhi.boundaryData().value(), zero<FieldValueType>());
    computeLaplacianExp<FieldValueType, CoeffType>(
        faceNormalGradient_, gamma, phi, lapPhi.internalVector(), coeff
    );
    return lapPhi;
}

template<typename FieldValueType, typename AssemblyType, typename CoeffType>
void GaussGreenLaplacian<FieldValueType, AssemblyType, CoeffType>::laplacian(
    Vector<FieldValueType>& lapPhi,
    const SurfaceField<CoeffType>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::CoeffFor<FieldValueType> coeff
)
{
    computeLaplacianExp<FieldValueType, CoeffType>(faceNormalGradient_, gamma, phi, lapPhi, coeff);
}

template<typename FieldValueType, typename AssemblyType, typename CoeffType>
void GaussGreenLaplacian<FieldValueType, AssemblyType, CoeffType>::laplacian(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<CoeffType>& gamma,
    const VolumeField<FieldValueType>& phi,
    const dsl::CoeffFor<FieldValueType> coeff
)
{
    if constexpr (
        !std::is_same_v<FieldValueType, ScalarComponentType<FieldValueType>>
        && !NeoN::detail::isVec3T<FieldValueType>
    )
    {
        NF_ERROR_EXIT("Implicit Gauss Laplacian assembly is not implemented for this field type");
    }
    else
    {
        if (auto* cellIter = dynamic_cast<la::CellBasedIterator*>(ls.getMeshIterator()->get().get()))
        {
            if (!cellIter->getCellBasedData())
            {
                cellIter->setComputeCellBasedData(
                    phi.mesh(), ls.matrix().sparsity(), ls.faceToMatrixAddress()
                );
            }
            computeLaplacianIntCellBasedImpl(ls, gamma, phi, coeff, faceNormalGradient_);
        }
        else
        {
            computeLaplacianIntImpl(ls, gamma, phi, coeff, faceNormalGradient_);
        }
        computeLaplacianBoundImpl(ls, gamma, phi, coeff, faceNormalGradient_);
        computeLaplacianNonOrthCorrImpl(ls, gamma, phi, coeff, faceNormalGradient_);
        computeLaplacianProcBoundImpl(ls, gamma, phi, coeff, faceNormalGradient_);
    }
}


#if NEON_INSTANTIATE_PASSIVE
template class GaussGreenLaplacian<scalar>;
template class GaussGreenLaplacian<Vec3>;
template class GaussGreenLaplacian<Vec3, scalar>;
#endif

// Instantiate configured AD types throughout the Laplacian paths.
#if NEON_INSTANTIATE_ACTIVE
template class GaussGreenLaplacian<ad::instantiation::Scalar, ad::instantiation::Scalar, scalar>;
template class GaussGreenLaplacian<ad::instantiation::Scalar, ad::instantiation::Scalar, ad::instantiation::Scalar>;
template class GaussGreenLaplacian<ad::instantiation::Vec3, ad::instantiation::Vec3, scalar>;
template class GaussGreenLaplacian<ad::instantiation::Vec3, ad::instantiation::Scalar, scalar>;
template class GaussGreenLaplacian<ad::instantiation::Vec3, ad::instantiation::Vec3, ad::instantiation::Scalar>;
template class GaussGreenLaplacian<ad::instantiation::Vec3, ad::instantiation::Scalar, ad::instantiation::Scalar>;
#endif

#if NEON_INSTANTIATE_PASSIVE
template void computeLaplacianNonOrthCorrImpl<scalar, scalar, scalar>(
    la::LinearSystem<scalar, scalar>&,
    const SurfaceField<scalar>&,
    const VolumeField<scalar>&,
    dsl::CoeffFor<scalar>,
    const FaceNormalGradient<scalar>&
);
template void computeLaplacianNonOrthCorrImpl<Vec3, Vec3, scalar>(
    la::LinearSystem<Vec3, Vec3>&,
    const SurfaceField<scalar>&,
    const VolumeField<Vec3>&,
    dsl::CoeffFor<Vec3>,
    const FaceNormalGradient<Vec3>&
);
template void computeLaplacianNonOrthCorrImpl<Vec3, scalar, scalar>(
    la::LinearSystem<scalar, Vec3>&,
    const SurfaceField<scalar>&,
    const VolumeField<Vec3>&,
    dsl::CoeffFor<Vec3>,
    const FaceNormalGradient<Vec3>&
);
#endif

} // namespace NeoN::finiteVolume::cellCentred
