// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "ad/instantiationTypes.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenGrad.hpp"
#include "NeoN/finiteVolume/cellCentred/interpolation/linear.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/tensor.hpp"

namespace NeoN::finiteVolume::cellCentred
{

/* @brief free standing function implementation of the explicit gradient operator
** ie computes \sum_f \phi_f
**
** @param[in] in - Vector on which the gradient should be computed
** @param[in,out] out - Vector to hold the result
*/
template<typename ComponentType>
void computeGrad(
    const VolumeField<ComponentType>& in,
    const SurfaceInterpolation<ComponentType>& surfInterp,
    Vector<Vec3T<ComponentType>>& out,
    const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling
)
{
    const UnstructuredMesh& mesh = in.mesh();
    const auto exec = out.exec();
    SurfaceField<ComponentType> phif(
        exec, "phif", mesh, createCalculatedBCs<SurfaceBoundary<ComponentType>>(mesh)
    );
    surfInterp.interpolate(in, phif);

    auto surfGradPhi = out.view();

    const auto [boundaryFaceOwners, faceOwners, faceNeighbors, faceNormals, surfV] = views(
        mesh.boundaryMesh().faceOwners(),
        mesh.faceOwners(),
        mesh.faceNeighbors(),
        mesh.faceNormals(),
        mesh.cellVolumes()
    );
    const auto surfPhif = phif.internalVector().view();
    const auto surfPhifB = phif.boundaryData().value().view();

    auto nInternalFaces = mesh.nInternalFaces();
    auto nBoundaryFaces = mesh.nBoundaryFaces();

    // Green-Gauss gradient theorem: ∇φ_C = (1/V_C) * sum_f S_f * φ_f
    //
    // S_f points from owner to neighbour by construction (valid for all internal faces).
    //   owner cell:     S_f is the outward area vector  →  +S_f * φ_f  (add)
    //   neighbour cell: S_f points inward to neighbour  → −S_f * φ_f  (subtract)
    // TODO use NeoN::atomic_
    parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx i) {
            auto flux = faceNormals[i] * surfPhif[i];
            Kokkos::atomic_add(&surfGradPhi[faceOwners[i]], flux);    // +S_f * φ_f
            Kokkos::atomic_sub(&surfGradPhi[faceNeighbors[i]], flux); // −S_f * φ_f
        },
        "computeGradInternal"
    );

    // Boundary faces: only the owner cell is on this rank.
    const auto bFaceNormals = mesh.boundaryMesh().faceNormals().view();
    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto own = boundaryFaceOwners[bfi];
            auto valueOwn = bFaceNormals[bfi] * surfPhifB[bfi];
            Kokkos::atomic_add(&surfGradPhi[own], valueOwn);
        },
        "computeGradBoundary"
    );

    auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
    if (nProcBoundaryFaces > 0)
    {
        const auto bSf = mesh.boundaryMesh().faceNormals().view();
        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                auto bcfacei = nBoundaryFaces + procFacei;
                auto own = boundaryFaceOwners[bcfacei];
                auto flux = bSf[bcfacei] * surfPhifB[bcfacei];
                Kokkos::atomic_add(&surfGradPhi[own], flux);
            },
            "computeProcGradBoundary"
        );
    }

    parallelFor(
        exec,
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx celli) {
            surfGradPhi[celli] *= operatorScaling[celli] / surfV[celli];
        },
        "computeGradCells"
    );
}

template<typename ComponentType>
void computeBoundaryGrad(
    const VolumeField<ComponentType>& phi,
    VolumeField<Vec3T<ComponentType>>& gradPhi,
    [[maybe_unused]] const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling
)
{
    const UnstructuredMesh& mesh = phi.mesh();
    const auto exec = gradPhi.exec();
    const auto boundaryConditions = phi.boundaryConditions();

    auto gradInternal = gradPhi.internalVector().view();
    auto gradBoundary = gradPhi.boundaryData().value().view();
    const auto
        [phiInternal, phiBoundaryValue, phiBoundaryRefGrad, faceCells, deltaCoeffs, normals] =
            views(
                phi.internalVector(),
                phi.boundaryData().value(),
                phi.boundaryData().refGrad(),
                mesh.boundaryMesh().faceOwners(),
                mesh.boundaryMesh().deltaCoeffs(),
                mesh.boundaryMesh().faceUnitNormals()
            );

    for (localIdx patchID = 0; patchID < mesh.nBoundaries(); ++patchID)
    {
        const auto attrs = boundaryConditions[static_cast<size_t>(patchID)].attributes();
        const auto [start, end] = phi.boundaryData().range(patchID);

        if (start == end)
        {
            continue;
        }

        if (attrs.fixesValue)
        {
            parallelFor(
                exec,
                {start, end},
                NEON_LAMBDA(const localIdx i) {
                    const auto owner = faceCells[i];

                    // Extrapolate internal gradient
                    auto g = gradInternal[owner];

                    // Compute snGrad
                    const auto snGrad =
                        (phiBoundaryValue[i] - phiInternal[owner]) * deltaCoeffs[i];
                    const Vec3 n = normals[i];

                    // Normal reconstruction
                    const auto nDotG = n[0] * g[0] + n[1] * g[1] + n[2] * g[2];

                    g += n * (snGrad - nDotG);

                    gradBoundary[i] = g;
                },
                "computeGradBoundaryFixedValue"
            );
        }
        else
        {
            parallelFor(
                exec,
                {start, end},
                NEON_LAMBDA(const localIdx i) {
                    const auto owner = faceCells[i];

                    // Extrapolate internal gradient
                    auto g = gradInternal[owner];

                    const Vec3 n = normals[i];

                    // snGrad from BC
                    const auto snGrad = phiBoundaryRefGrad[i];

                    // 2) Normal reconstruction
                    const auto nDotG = n[0] * g[0] + n[1] * g[1] + n[2] * g[2];

                    g += n * (snGrad - nDotG);

                    gradBoundary[i] = g;
                },
                "computeGradBoundaryRefGrad"
            );
        }
    }
}

template<typename ComponentType>
GaussGreenGradT<ComponentType>::GaussGreenGradT(const Executor& exec, const UnstructuredMesh& mesh)
    : Base(exec, mesh),
      surfaceInterpolation_(exec, mesh, std::make_unique<Linear<ComponentType>>(exec, mesh, Dictionary())),
      surfaceInterpolationVec_(
          exec, mesh, std::make_unique<Linear<Vec3T<ComponentType>>>(exec, mesh, Dictionary())
      ) {};

template<typename ComponentType>
GaussGreenGradT<ComponentType>::GaussGreenGradT(
    const Executor& exec, const UnstructuredMesh& mesh, const Input& /* inputs */
)
    : GaussGreenGradT(exec, mesh) {};


template<typename ComponentType>
void GaussGreenGradT<ComponentType>::grad(
    const VolumeField<ComponentType>& phi,
    const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling,
    Vector<Vec3T<ComponentType>>& gradPhi
) const
{
    computeGrad(phi, surfaceInterpolation_, gradPhi, operatorScaling);
};

template<typename ComponentType>
void GaussGreenGradT<ComponentType>::grad(
    const VolumeField<ComponentType>& phi,
    VolumeField<Vec3T<ComponentType>>& gradPhi,
    const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling
) const
{
    fill(gradPhi.internalVector(), zero<Vec3T<ComponentType>>());

    computeGrad(phi, surfaceInterpolation_, gradPhi.internalVector(), operatorScaling);
    computeBoundaryGrad(phi, gradPhi, operatorScaling);
}

template<typename ComponentType>
VolumeField<Vec3T<ComponentType>> GaussGreenGradT<ComponentType>::grad(
    const VolumeField<ComponentType>& phi, const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling
) const
{
    // Proc-aware calculated BCs: processor patches carry the halo-exchange BC so the corrected /
    // limitedCorrected face-normal gradient can pull the neighbour cell gradient across the rank
    // boundary with a single correctBoundaryConditions(). Physical patches stay 'calculated'.
    auto gradBCs = createCalculatedProcBCs<VolumeBoundary<Vec3T<ComponentType>>>(phi.mesh());
    VolumeField<Vec3T<ComponentType>> gradPhi = VolumeField<Vec3T<ComponentType>>(phi.exec(), "gradPhi", phi.mesh(), gradBCs);
    fill(gradPhi.internalVector(), zero<Vec3T<ComponentType>>());
    computeGrad(phi, surfaceInterpolation_, gradPhi.internalVector(), operatorScaling);
    computeBoundaryGrad(phi, gradPhi, operatorScaling);
    return gradPhi;
}

// ---- Tensor gradient implementation ----------------------------------------

template<typename ComponentType>
KOKKOS_INLINE_FUNCTION
void atomicAddTensor(TensorT<ComponentType>* target, size_t row, size_t col, ComponentType value)
{
    Kokkos::atomic_add(&(*target)(row, col), value);
}

template<typename ComponentType>
KOKKOS_INLINE_FUNCTION
void atomicSubTensor(TensorT<ComponentType>* target, size_t row, size_t col, ComponentType value)
{
    Kokkos::atomic_sub(&(*target)(row, col), value);
}

template<typename ComponentType>
void computeGradTensor(
    const VolumeField<Vec3T<ComponentType>>& u,
    const SurfaceInterpolation<Vec3T<ComponentType>>& surfInterpVec,
    Vector<TensorT<ComponentType>>& gradU,
    const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling
)
{
    const UnstructuredMesh& mesh = u.mesh();
    const auto exec = gradU.exec();

    SurfaceField<Vec3T<ComponentType>> uf(exec, "Uf", mesh, createCalculatedBCs<SurfaceBoundary<Vec3T<ComponentType>>>(mesh));
    surfInterpVec.interpolate(u, uf);

    auto gT = gradU.view();

    const auto [owner, nei, SfAll, V, bFaceCells] = views(
        mesh.faceOwners(),
        mesh.faceNeighbors(),
        mesh.faceNormals(),
        mesh.cellVolumes(),
        mesh.boundaryMesh().faceOwners()
    );
    const auto ufInt = uf.internalVector().view();
    const auto ufBound = uf.boundaryData().value().view();

    const localIdx nInt = mesh.nInternalFaces();
    const localIdx nBnd = mesh.nBoundaryFaces();

    parallelFor(
        exec,
        {0, nInt},
        NEON_LAMBDA(const localIdx f) {
            const Vec3 sf = SfAll[f];
            const auto faceU = ufInt[f];
            const auto o = owner[f];
            const auto n = nei[f];
            // gradU(row,col) += Sf[col] * U[row]  (Gauss-Green)
            for (size_t row = 0; row < 3; ++row)
            {
                for (size_t col = 0; col < 3; ++col)
                {
                    const auto c = sf[col] * faceU[row];
                    atomicAddTensor(&gT[o], row, col, c);
                    atomicSubTensor(&gT[n], row, col, c);
                }
            }
        },
        "computeGradTensorInternal"
    );

    const auto bFaceNormals = mesh.boundaryMesh().faceNormals().view();
    parallelFor(
        exec,
        {0, nBnd},
        NEON_LAMBDA(const localIdx bi) {
            const auto o = bFaceCells[bi];
            const Vec3 sf = bFaceNormals[bi];
            const auto faceU = ufBound[bi];
            for (size_t row = 0; row < 3; ++row)
            {
                for (size_t col = 0; col < 3; ++col)
                {
                    atomicAddTensor(&gT[o], row, col, sf[col] * faceU[row]);
                }
            }
        },
        "computeGradTensorBoundary"
    );

    // Processor faces: add the proc-face flux to the owner cell's gradient, exactly as the scalar
    // computeGradScalar does. This block was MISSING from the tensor path, so the cell gradient at
    // every processor-adjacent cell omitted its proc-face contribution — corrupting the Vec3
    // corrected/limited snGrad at proc-adjacent internal faces (the uncorrected scheme, which does
    // not use the cell gradient, was unaffected). Proc faces are compressed: use the boundary
    // mesh's own faceNormals indexed by nBoundaryFaces+procFacei, NOT the OF-full SfAll.
    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
    if (nProcBoundaryFaces > 0)
    {
        const auto bSf = mesh.boundaryMesh().faceNormals().view();
        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                const auto bcfacei = nBnd + procFacei;
                const auto o = bFaceCells[bcfacei];
                const Vec3 sf = bSf[bcfacei];
                const auto faceU = ufBound[bcfacei];
                for (size_t row = 0; row < 3; ++row)
                {
                    for (size_t col = 0; col < 3; ++col)
                    {
                        atomicAddTensor(&gT[o], row, col, sf[col] * faceU[row]);
                    }
                }
            },
            "computeGradTensorProcBoundary"
        );
    }

    parallelFor(
        exec,
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx c) {
            const auto s = operatorScaling[c] / V[c];
            gT[c] *= s;
        },
        "computeGradTensorCells"
    );
}

template<typename ComponentType>
void computeBoundaryGradTensor(const VolumeField<Vec3T<ComponentType>>& u, VolumeField<TensorT<ComponentType>>& gradU)
{
    const auto& mesh = u.mesh();
    const auto exec = u.exec();
    const auto& offsets = mesh.boundaryMesh().offset();

    const auto bcs = u.boundaryConditions();

    auto gTInt = gradU.internalVector().view();
    auto gTB = gradU.boundaryData().value().view();

    const auto [UInt, UB, URefGradB, faceCells, deltaCoeffs, nHat] = views(
        u.internalVector(),
        u.boundaryData().value(),
        u.boundaryData().refGrad(),
        mesh.boundaryMesh().faceOwners(),
        mesh.boundaryMesh().deltaCoeffs(),
        mesh.boundaryMesh().faceUnitNormals()
    );

    for (localIdx patchID = 0; patchID < static_cast<localIdx>(offsets.size() - 1); ++patchID)
    {
        const localIdx start = offsets[static_cast<size_t>(patchID)];
        const localIdx end = offsets[static_cast<size_t>(patchID + 1)];
        if (start == end) continue;

        const auto attrs = bcs[static_cast<size_t>(patchID)].attributes();

        parallelFor(
            exec,
            {static_cast<size_t>(start), static_cast<size_t>(end)},
            NEON_LAMBDA(const localIdx i) {
                const auto owner = faceCells[i];
                const Vec3 n = nHat[i];
                auto g = gTInt[owner];

                Vec3T<ComponentType> snGrad;
                if (attrs.fixesValue) snGrad = (UB[i] - UInt[owner]) * deltaCoeffs[i];
                else
                    snGrad = URefGradB[i];

                // Reconstruct each row: g(row,:) += n * (snGrad[row] - n · g(row,:))
                for (size_t row = 0; row < 3; ++row)
                {
                    const Vec3T<ComponentType> gRow(g(row, 0), g(row, 1), g(row, 2));
                    const auto nDotG = n[0] * gRow[0] + n[1] * gRow[1] + n[2] * gRow[2];
                    const auto corrected = gRow + n * (snGrad[row] - nDotG);
                    g(row, 0) = corrected[0];
                    g(row, 1) = corrected[1];
                    g(row, 2) = corrected[2];
                }
                gTB[i] = g;
            },
            "computeGradTensorBoundaryReconstruct"
        );
    }
}

template<typename ComponentType>
void GaussGreenGradT<ComponentType>::gradTensor(
    const VolumeField<Vec3T<ComponentType>>& u,
    VolumeField<TensorT<ComponentType>>& gradU,
    const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling
) const
{
    fill(gradU.internalVector(), zero<TensorT<ComponentType>>());
    computeGradTensor(u, surfaceInterpolationVec_, gradU.internalVector(), operatorScaling);
    computeBoundaryGradTensor(u, gradU);
}

template<typename ComponentType>
VolumeField<TensorT<ComponentType>> GaussGreenGradT<ComponentType>::gradTensor(
    const VolumeField<Vec3T<ComponentType>>& u,
    const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling
) const
{
    // Proc-aware calculated BCs (see grad()): processor patches carry the halo-exchange BC so the
    // tensor gradient's neighbour value can be fetched via correctBoundaryConditions().
    auto calcBC = createCalculatedProcBCs<VolumeBoundary<TensorT<ComponentType>>>(u.mesh());
    VolumeField<TensorT<ComponentType>> gradU(u.exec(), "gradU", u.mesh(), calcBC);
    fill(gradU.internalVector(), zero<TensorT<ComponentType>>());

    computeGradTensor(u, surfaceInterpolationVec_, gradU.internalVector(), operatorScaling);
    computeBoundaryGradTensor(u, gradU);
    return gradU;
}

#if NEON_INSTANTIATE_PASSIVE
template class GaussGreenGradT<scalar>;
#endif
#if NEON_INSTANTIATE_ACTIVE
template class GaussGreenGradT<ad::instantiation::Scalar>;
#endif

} // namespace NeoN
