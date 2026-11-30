// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <stdexcept>
#include <any>
#include <type_traits>
#include <string>
#include <unordered_map>

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/primitives/tensor.hpp"

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType>
class VolumeField;

template<typename ValueType>
class SurfaceField;

/**
 * @class BoundaryContext
 * @brief Carries named field references for context-aware boundary conditions.
 *
 * Boundary conditions that need auxiliary fields (U, nu, nearWallDist, omega, k …)
 * look up what they need by name instead of accepting a fixed argument list.
 * Volume fields cover wall functions; the surface-scalar slot carries the face
 * flux phi consumed by flux-dependent BCs such as inletOutlet.
 * All fields are stored as non-owning const pointers; the caller is responsible
 * for ensuring the lifetime of the referenced fields exceeds the context.
 */
class BoundaryContext
{
public:

    template<typename T>
    void insert(std::string name, const VolumeField<T>& field)
    {
        if constexpr (
            std::is_same_v<T, scalar> || std::is_same_v<T, Vec3> || std::is_same_v<T, Tensor>
        )
            insert(std::move(name), field);
        else
            activeVolumes_[std::move(name)] = &field;
    }
    template<typename T>
    void insert(std::string name, const SurfaceField<T>& field)
    {
        if constexpr (std::is_same_v<T, scalar>) insert(std::move(name), field);
        else
            activeSurfaces_[std::move(name)] = &field;
    }
    template<typename T>
    bool hasSurfaceField(const std::string& name) const
    {
        if constexpr (std::is_same_v<T, scalar>) return hasSurfaceScalar(name);
        auto it = activeSurfaces_.find(name);
        return it != activeSurfaces_.end()
            && std::any_cast<const SurfaceField<T>*>(&it->second) != nullptr;
    }
    template<typename T>
    const SurfaceField<T>& surfaceField(const std::string& name) const
    {
        if constexpr (std::is_same_v<T, scalar>) return surfaceScalarField(name);
        else
            return *std::any_cast<const SurfaceField<T>*>(activeSurfaces_.at(name));
    }
    template<typename T>
    const VolumeField<T>& volumeField(const std::string& name) const
    {
        if constexpr (std::is_same_v<T, scalar>) return scalarFieldPtr(name);
        else if constexpr (std::is_same_v<T, Vec3>)
            return vectorFieldPtr(name);
        else if constexpr (std::is_same_v<T, Tensor>)
            return tensorFieldPtr(name);
        else
            return *std::any_cast<const VolumeField<T>*>(activeVolumes_.at(name));
    }

    void insert(std::string name, const VolumeField<scalar>& f);
    void insert(std::string name, const VolumeField<Vec3>& f);
    void insert(std::string name, const VolumeField<Tensor>& f);
    void insert(std::string name, const SurfaceField<scalar>& f);

    const VolumeField<scalar>& scalarFieldPtr(const std::string& name) const;
    const VolumeField<Vec3>& vectorFieldPtr(const std::string& name) const;
    const VolumeField<Tensor>& tensorFieldPtr(const std::string& name) const;
    const SurfaceField<scalar>& surfaceScalarField(const std::string& name) const;

    bool hasScalar(const std::string& name) const noexcept;
    bool hasVector(const std::string& name) const noexcept;
    bool hasTensor(const std::string& name) const noexcept;
    bool hasSurfaceScalar(const std::string& name) const noexcept;

private:

    std::unordered_map<std::string, std::any> activeVolumes_, activeSurfaces_;

    std::unordered_map<std::string, const VolumeField<NeoN::scalar>*> scalarFields_;
    std::unordered_map<std::string, const VolumeField<Vec3>*> vectorFields_;
    std::unordered_map<std::string, const VolumeField<Tensor>*> tensorFields_;
    std::unordered_map<std::string, const SurfaceField<NeoN::scalar>*> surfaceScalarFields_;
};

} // namespace NeoN::finiteVolume::cellCentred
