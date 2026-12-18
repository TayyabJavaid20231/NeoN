// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/executor/executor.hpp"
#include "NeoN/ad/tensor.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gradOperator.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/interpolation/surfaceInterpolation.hpp"

namespace NeoN::finiteVolume::cellCentred
{

template<typename ComponentType>
class GaussGreenGradT : public GradOperatorFactory<Vec3T<ComponentType>>::template Register<GaussGreenGradT<ComponentType>>
{

    using Base = GradOperatorFactory<Vec3T<ComponentType>>::template Register<GaussGreenGradT<ComponentType>>;

public:

    static std::string name() { return "Gauss"; }

    static std::string doc() { return "Gauss-Green Gradient"; }

    static std::string schema() { return "none"; }

    GaussGreenGradT(const Executor& exec, const UnstructuredMesh& mesh);

    /* @brief Factory-registered constructor.
     *
     * The factory threads the scheme Input through to every registered grad
     * operator. Gauss-Green uses linear face interpolation unconditionally, so
     * any trailing interpolation tokens (e.g. "linear") are accepted and ignored.
     */
    GaussGreenGradT(const Executor& exec, const UnstructuredMesh& mesh, const Input& inputs);

    // fvcc::VolumeField<Vec3T<ComponentType>> grad(const fvcc::VolumeField<ComponentType>& phi);

    /* @brief compute implicit gradient operator contribution
     *
     * @param phi [in] - field for which the gradient is computed
     * @param operatorScaling [in] - scales operator by a coefficient
     * @param ls [in,out] - assemble gradient operator into the given linear system
     */
    virtual void grad(
        const VolumeField<ComponentType>&,
        const dsl::CoeffFor<Vec3T<ComponentType>>,
        la::LinearSystem<Vec3T<ComponentType>>&
    ) const override
    {
        NF_ERROR_EXIT("Not implemented");
    };

    virtual void grad(
        const VolumeField<ComponentType>& phi,
        const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling,
        Vector<Vec3T<ComponentType>>& gradPhi
    ) const override;

    /* @brief compute grad
     *
     * @param phi [in] - field for which the gradient is computed
     * @param gradPhi [in,out] - resulting gradient field
     * @param operatorScaling [in] - scales operator by a coefficient
     */
    virtual void grad(
        const VolumeField<ComponentType>& phi,
        VolumeField<Vec3T<ComponentType>>& gradPhi,
        const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling =
            dsl::CoeffFor<Vec3T<ComponentType>> {}
    ) const;

    /* @brief compute explicit gradient operator and return result
     *
     * @param phi [in]
     * @param operatorScaling [in] - scales operator by a coefficient
     * @return gradPhi - resulting gradient field
     */
    VolumeField<Vec3T<ComponentType>> grad(
        const VolumeField<ComponentType>& phi,
        const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling =
            dsl::CoeffFor<Vec3T<ComponentType>> {}
    ) const override;

    void gradTensor(
        const VolumeField<Vec3T<ComponentType>>& u,
        VolumeField<TensorT<ComponentType>>& gradU,
        const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling =
            dsl::CoeffFor<Vec3T<ComponentType>> {}
    ) const override;

    VolumeField<TensorT<ComponentType>> gradTensor(
        const VolumeField<Vec3T<ComponentType>>& u,
        const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling =
            dsl::CoeffFor<Vec3T<ComponentType>> {}
    ) const;

    virtual std::unique_ptr<GradOperatorFactory<Vec3T<ComponentType>>> clone() const override
    {
        return std::make_unique<GaussGreenGradT>(*this);
    };

private:

    SurfaceInterpolation<ComponentType> surfaceInterpolation_;
    SurfaceInterpolation<Vec3T<ComponentType>> surfaceInterpolationVec_;
};

using GaussGreenGrad = GaussGreenGradT<scalar>;

extern template class GaussGreenGradT<scalar>;
#if NEON_BUILD_DEFAULT_AD
extern template class GaussGreenGradT<ad::Scalar>;
#endif

} // namespace NeoN
