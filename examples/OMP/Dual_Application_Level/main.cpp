// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <iostream>
#include <stdexcept>
#include <type_traits>

#include <Kokkos_Core.hpp>
#include <omp.h>

#include "NeoN/linearAlgebra/ginkgo.hpp"

#include "diffusion.hpp"

int main()
{
    static_assert(
        std::is_same_v<NeoN::CPUExecutor::exec, Kokkos::OpenMP>,
        "NeoN's CPU executor must use Kokkos OpenMP"
    );

    omp_set_dynamic(0);
    const int threads = omp_get_max_threads();
    const Kokkos::ScopeGuard guard(Kokkos::InitializationSettings().set_num_threads(threads));
    const NeoN::Executor exec {NeoN::CPUExecutor {}};
    const auto ginkgoExecutor = NeoN::la::ginkgo::getGkoExecutor(exec);
    if (!dynamic_cast<const gko::OmpExecutor*>(ginkgoExecutor.get()))
    {
        throw std::runtime_error("Expected Ginkgo's OpenMP executor");
    }
    if (Kokkos::OpenMP().concurrency() != threads || gko::OmpExecutor::get_num_omp_threads() != threads)
    {
        throw std::runtime_error("Kokkos or Ginkgo did not use the requested OpenMP thread count");
    }

    std::cout << "OpenMP threads " << threads << '\n';
    applicationWidthExample::solveDiffusion<NEON_APPLICATION_AD_WIDTH>(exec);
}
