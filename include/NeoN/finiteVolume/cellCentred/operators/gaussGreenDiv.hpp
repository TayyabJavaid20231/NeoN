// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/fields/field.hpp"
#include "NeoN/ad/vec3.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/divOperator.hpp"
#include "NeoN/finiteVolume/cellCentred/interpolation/surfaceInterpolation.hpp"
#include "NeoN/linearAlgebra/meshIterationStrategies.hpp"

namespace NeoN::finiteVolume::cellCentred
{

/* @brief
 *
 */
template<
    typename FieldValueType,
    typename AssemblyType = FieldValueType,
    typename FluxType = scalar>
class GaussGreenDiv :
    public DivOperatorFactory<FieldValueType, AssemblyType, FluxType>::template Register<
        GaussGreenDiv<FieldValueType, AssemblyType, FluxType>>
{
    using Base = DivOperatorFactory<FieldValueType, AssemblyType, FluxType>::template Register<
        GaussGreenDiv<FieldValueType, AssemblyType, FluxType>>;

public:

    static std::string name() { return "Gauss"; }

    static std::string doc() { return "Gauss-Green Divergence"; }

    static std::string schema() { return "none"; }

    GaussGreenDiv(const Executor& exec, const UnstructuredMesh& mesh, const Input& inputs)
        : Base(exec, mesh), surfaceInterpolation_(exec, mesh, inputs) {};

    virtual VolumeField<FieldValueType>
    div(const SurfaceField<FluxType>& faceFlux,
        const VolumeField<FieldValueType>& phi,
        const dsl::CoeffFor<FieldValueType> operatorScaling) const override;

    virtual void
    div(VolumeField<FieldValueType>& divPhi,
        const SurfaceField<FluxType>& faceFlux,
        const VolumeField<FieldValueType>& phi,
        const dsl::CoeffFor<FieldValueType> operatorScaling) const override;

    virtual void
    div(Vector<FieldValueType>& divPhi,
        const SurfaceField<FluxType>& faceFlux,
        const VolumeField<FieldValueType>& phi,
        const dsl::CoeffFor<FieldValueType> operatorScaling) const override;

    virtual void
    div(la::LinearSystem<AssemblyType, FieldValueType>& ls,
        const SurfaceField<FluxType>& faceFlux,
        const VolumeField<FieldValueType>& phi,
        const dsl::CoeffFor<FieldValueType> operatorScaling) const override;

    std::unique_ptr<DivOperatorFactory<FieldValueType, AssemblyType, FluxType>>
    clone() const override
    {
        return std::make_unique<GaussGreenDiv<FieldValueType, AssemblyType, FluxType>>(*this);
    }

private:

    SurfaceInterpolation<FieldValueType, FluxType> surfaceInterpolation_;
};

// Required on MSVC: without extern template, each TU (DLL and EXE) gets its own
// instantiation of table() static local, so the DLL's addSubType() inserts into
// a different map than the one the test binary queries.
extern template class GaussGreenDiv<scalar>;
extern template class GaussGreenDiv<Vec3>;
extern template class GaussGreenDiv<Vec3, scalar>;
#if NEON_BUILD_DEFAULT_AD
extern template class GaussGreenDiv<ad::Scalar>;
extern template class GaussGreenDiv<ad::Vec3>;
extern template class GaussGreenDiv<ad::Vec3, ad::Scalar>;
extern template class GaussGreenDiv<ad::Scalar, ad::Scalar, ad::Scalar>;
extern template class GaussGreenDiv<ad::Vec3, ad::Vec3, ad::Scalar>;
extern template class GaussGreenDiv<ad::Vec3, ad::Scalar, ad::Scalar>;
#endif

/* @brief Adds the explicit (deferred) divergence correction of a corrected interpolation scheme
 * to the linear-system rhs. Shared with the fused div-laplacian operator so both implicit div
 * paths apply linearUpwind identically. Defined and instantiated in gaussGreenDiv.cpp.
 */
template<typename FieldValueType, typename AssemblyType, typename FluxType>
void addDivCorrectionToRhs(
    la::LinearSystem<AssemblyType, FieldValueType>& ls,
    const SurfaceField<FluxType>& faceFlux,
    const SurfaceField<FieldValueType>& correction,
    const dsl::CoeffFor<FieldValueType> operatorScaling
);

extern template void addDivCorrectionToRhs(
    la::LinearSystem<scalar, scalar>&,
    const SurfaceField<scalar>&,
    const SurfaceField<scalar>&,
    const dsl::CoeffFor<scalar>
);
extern template void addDivCorrectionToRhs(
    la::LinearSystem<Vec3, Vec3>&,
    const SurfaceField<scalar>&,
    const SurfaceField<Vec3>&,
    const dsl::CoeffFor<Vec3>
);
extern template void addDivCorrectionToRhs(
    la::LinearSystem<scalar, Vec3>&,
    const SurfaceField<scalar>&,
    const SurfaceField<Vec3>&,
    const dsl::CoeffFor<Vec3>
);

} // namespace NeoN
