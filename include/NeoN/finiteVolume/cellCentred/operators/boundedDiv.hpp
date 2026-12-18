// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/input.hpp"
#include "NeoN/dsl/spatialOperator.hpp"
#include "NeoN/fields/field.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/divOperator.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

/* @brief Bounded convection div scheme wrapper.
 *
 * Mirrors OpenFOAM's Foam::fv::boundedConvectionScheme: wraps an inner div
 * scheme and adds an Sp-style correction proportional to the local
 * continuity error, -fvc::surfaceIntegrate(faceFlux) * psi (explicit) or
 * -fvm::Sp(fvc::surfaceIntegrate(faceFlux), psi) (implicit).
 *
 * Reads as `bounded <innerScheme...>`, e.g. `bounded Gauss upwind`.
 */
template<
    typename FieldValueType,
    typename AssemblyType = FieldValueType,
    typename FluxType = scalar>
class BoundedDiv :
    public DivOperatorFactory<FieldValueType, AssemblyType, FluxType>::template Register<
        BoundedDiv<FieldValueType, AssemblyType, FluxType>>
{
    using Base =
        typename DivOperatorFactory<FieldValueType, AssemblyType, FluxType>::template Register<
            BoundedDiv<FieldValueType, AssemblyType, FluxType>>;

public:

    static std::string name() { return "bounded"; }

    static std::string doc()
    {
        return "Bounded convection scheme wrapper. Reads `bounded <inner>` "
               "and adds -fvm::Sp(surfaceIntegrate(faceFlux), psi) to the inner "
               "scheme's discretisation so continuity-error noise can't push "
               "ψ negative cell-to-cell.";
    }

    static std::string schema() { return "none"; }

    BoundedDiv(const Executor& exec, const UnstructuredMesh& mesh, const Input& inputs);

    void
    div(VolumeField<FieldValueType>& divPhi,
        const SurfaceField<FluxType>& faceFlux,
        const VolumeField<FieldValueType>& phi,
        const dsl::CoeffFor<FieldValueType> operatorScaling) const override;

    void
    div(Vector<FieldValueType>& divPhi,
        const SurfaceField<FluxType>& faceFlux,
        const VolumeField<FieldValueType>& phi,
        const dsl::CoeffFor<FieldValueType> operatorScaling) const override;

    void
    div(la::LinearSystem<AssemblyType, FieldValueType>& ls,
        const SurfaceField<FluxType>& faceFlux,
        const VolumeField<FieldValueType>& phi,
        const dsl::CoeffFor<FieldValueType> operatorScaling) const override;

    VolumeField<FieldValueType>
    div(const SurfaceField<FluxType>& faceFlux,
        const VolumeField<FieldValueType>& phi,
        const dsl::CoeffFor<FieldValueType> operatorScaling) const override;

    std::unique_ptr<DivOperatorFactory<FieldValueType, AssemblyType, FluxType>>
    clone() const override;

private:

    /* @brief Wraps an already-built inner div scheme, used by clone(). */
    BoundedDiv(
        const Executor& exec,
        const UnstructuredMesh& mesh,
        std::unique_ptr<DivOperatorFactory<FieldValueType, AssemblyType, FluxType>> inner
    );

    std::unique_ptr<DivOperatorFactory<FieldValueType, AssemblyType, FluxType>> inner_;
};

/* @brief Applies the bounded-convection Sp diagonal correction,
 * A[i,i] -= (sum of faceFlux over cell i) * scaling[i], over internal,
 * physical-boundary and processor-boundary faces to an already-assembled
 * linear system.
 */
template<
    typename FieldValueType,
    typename AssemblyType = FieldValueType,
    typename FluxType = scalar>
void applyBoundedDivDiagonal(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<FluxType>& faceFlux,
    const UnstructuredMesh& mesh,
    const dsl::CoeffFor<FieldValueType> scaling
);

extern template class BoundedDiv<scalar>;
extern template class BoundedDiv<Vec3>;
extern template class BoundedDiv<Vec3, scalar>;
#if NEON_BUILD_DEFAULT_AD
extern template class BoundedDiv<ad::Scalar>;
extern template class BoundedDiv<ad::Vec3>;
extern template class BoundedDiv<ad::Vec3, ad::Scalar>;
extern template class BoundedDiv<ad::Scalar, ad::Scalar, ad::Scalar>;
extern template class BoundedDiv<ad::Vec3, ad::Vec3, ad::Scalar>;
extern template class BoundedDiv<ad::Vec3, ad::Scalar, ad::Scalar>;
#endif

} // namespace NeoN::finiteVolume::cellCentred
