// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>

#include "NeoN/core/error.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/input.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/segmentedVector.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gradOperator.hpp"
#include "NeoN/finiteVolume/cellCentred/stencil/geometryScheme.hpp"

namespace NeoN::finiteVolume::cellCentred
{

/* @class CellLimitedGradT
 * @brief Slope-limited cell gradient.
 *
 * Wraps a runtime-selected base gradient scheme and clips its reconstructed
 * gradient so that values extrapolated from the cell centre to the surrounding
 * faces stay bounded by the minimum and maximum of the cell's own value and its
 * face-neighbour cell values. Uses the minmod limiter, limiter(r) = min(r, 1),
 * applied identically to every gradient component.
 *
 * Scheme specification (gradSchemes / TokenList):
 *   cellLimited <baseScheme ...> <k>
 * e.g.  cellLimited Gauss linear 1
 * where 0 <= k <= 1 sets the limiting strength: k = 0 disables limiting (returns
 * the unlimited base gradient), k = 1 is the strongest, most stable limiting,
 * and intermediate values widen the admissible bounds accordingly.
 *
 * Scheme specification (Dictionary): the base scheme cannot be looked up under
 * the same "GradOperator" key used to select "cellLimited" (that would recurse),
 * so it is nested under a separate "baseGradOperator" sub-dictionary:
 *   { GradOperator: cellLimited, baseGradOperator: { GradOperator: Gauss }, cellLimitedCoeff: 1 }
 * "cellLimitedCoeff" defaults to DEFAULT_COEFF (1) when omitted.
 *
 * Both the scalar gradient (grad of a scalar field -> Vec3) and the tensor
 * gradient (grad of a vector field -> Tensor, e.g. grad(U)) are limited. For the
 * tensor case the limiter is per-component (three independent minmod limiters,
 * one per field component), matching the standard cell-limited vector gradient.
 *
 * GPU-first: the tensor limiter uses a cell-based gather over each cell's
 * internal-face stencil (atomic-free, coalesced writes) for the bulk of the work;
 * only the small physical/processor boundary-face set uses an atomic scatter.
 *
 * v1 assembles the explicit gradient on cell-centred fields; the implicit
 * (LinearSystem) path is not provided. CPU-serial is validated in v1.
 */
template<typename ComponentType>
class CellLimitedGradT :
    public GradOperatorFactory<Vec3T<ComponentType>>::template Register<
        CellLimitedGradT<ComponentType>>
{
    using Base = GradOperatorFactory<Vec3T<ComponentType>>::template Register<
        CellLimitedGradT<ComponentType>>;

    // Limiter strength used when no coefficient is supplied (strongest limiting).
    static constexpr scalar DEFAULT_COEFF = scalar(1);

public:

    static std::string name() { return "cellLimited"; }

    static std::string doc() { return "Cell limited gradient (minmod slope limiter)"; }

    static std::string schema() { return "none"; }

    CellLimitedGradT(const Executor& exec, const UnstructuredMesh& mesh, const Input& inputs);

    CellLimitedGradT(const CellLimitedGradT& other)
        : Base(other), baseGradScheme_(other.baseGradScheme_->clone()), coeff_(other.coeff_),
          geometryScheme_(other.geometryScheme_), cellInternalFaces_(other.cellInternalFaces_),
          cellBoundaryFaces_(other.cellBoundaryFaces_)
    {}

    /* @brief implicit gradient assembly — not supported for the cell-limited scheme */
    virtual void grad(
        const VolumeField<ComponentType>&,
        const dsl::CoeffFor<Vec3T<ComponentType>>,
        la::LinearSystem<Vec3T<ComponentType>>&
    ) const override
    {
        NF_ERROR_EXIT("Not implemented");
    };

    /* @brief explicit limited gradient assembled into the supplied vector */
    virtual void grad(
        const VolumeField<ComponentType>& phi,
        const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling,
        Vector<Vec3T<ComponentType>>& gradPhi
    ) const override;

    /* @brief explicit limited gradient returned as a new VolumeField */
    VolumeField<Vec3T<ComponentType>> grad(
        const VolumeField<ComponentType>& phi,
        const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling =
            dsl::CoeffFor<Vec3T<ComponentType>> {}
    ) const override;

    /* @brief slope-limited tensor gradient of a vector field (e.g. grad(U)) */
    void gradTensor(
        const VolumeField<Vec3T<ComponentType>>& u,
        VolumeField<TensorT<ComponentType>>& gradU,
        const dsl::CoeffFor<Vec3T<ComponentType>> operatorScaling
    ) const override;

    virtual std::unique_ptr<GradOperatorFactory<Vec3T<ComponentType>>> clone() const override
    {
        return std::make_unique<CellLimitedGradT>(*this);
    };

private:

    /* @brief read the limiter coefficient k from the scheme Input */
    static scalar readCoeff(const Input& inputs);

    /* @brief construct the wrapped base gradient scheme from the scheme Input
     *
     * For TokenList input the base scheme reads its own tokens directly off the
     * shared cursor. For Dictionary input the same key ("GradOperator") that
     * selected "cellLimited" cannot be reused, so the base scheme is looked up
     * under a separate "baseGradOperator" sub-dictionary instead.
     */
    static std::unique_ptr<GradOperatorFactory<Vec3T<ComponentType>>>
    readBaseGradScheme(const Executor& exec, const UnstructuredMesh& mesh, const Input& inputs);

    // Declared before coeff_ so the base scheme consumes its tokens from the
    // shared Input cursor before readCoeff reads the trailing coefficient.
    std::unique_ptr<GradOperatorFactory<Vec3T<ComponentType>>> baseGradScheme_;
    scalar coeff_;
    // Supplies the cached internal-face cell-to-face displacement vectors; the raw
    // mesh centres are freed once the geometry scheme is built.
    std::shared_ptr<GeometryScheme> geometryScheme_;
    // Per-cell internal-face stencil for the atomic-free cell-based tensor gather.
    SegmentedVector<localIdx, localIdx> cellInternalFaces_;
    SegmentedVector<localIdx, localIdx> cellBoundaryFaces_;
};

using CellLimitedGrad = CellLimitedGradT<scalar>;
extern template class CellLimitedGradT<scalar>;
#if NEON_BUILD_DEFAULT_AD
extern template class CellLimitedGradT<ad::Scalar>;
#endif

} // namespace NeoN::finiteVolume::cellCentred
