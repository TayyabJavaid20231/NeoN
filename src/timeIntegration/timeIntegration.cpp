// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "ad/instantiationTypes.hpp"
#include "NeoN/timeIntegration/timeIntegration.hpp"
#include "NeoN/ad/vec3.hpp"
#include "NeoN/timeIntegration/forwardEuler.hpp"
#include "NeoN/timeIntegration/backwardEuler.hpp"
#include "NeoN/timeIntegration/steadyState.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace NeoN::timeIntegration
{

#if NEON_INSTANTIATE_PASSIVE
template class ForwardEuler<fvcc::VolumeField<scalar>>;
template class ForwardEuler<fvcc::VolumeField<Vec3>>;

template class BackwardEuler<fvcc::VolumeField<scalar>>;
template class BackwardEuler<fvcc::VolumeField<Vec3>>;

template class SteadyState<fvcc::VolumeField<scalar>>;
template class SteadyState<fvcc::VolumeField<Vec3>>;
#endif

#if NEON_INSTANTIATE_ACTIVE
template class ForwardEuler<fvcc::VolumeField<ad::instantiation::Scalar>>;
template class ForwardEuler<fvcc::VolumeField<ad::instantiation::Vec3>>;
template class BackwardEuler<fvcc::VolumeField<ad::instantiation::Scalar>>;
template class BackwardEuler<fvcc::VolumeField<ad::instantiation::Vec3>>;
template class SteadyState<fvcc::VolumeField<ad::instantiation::Scalar>>;
template class SteadyState<fvcc::VolumeField<ad::instantiation::Vec3>>;
#endif

} // namespace NeoN::dsl
