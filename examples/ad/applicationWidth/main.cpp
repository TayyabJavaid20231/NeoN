// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <Kokkos_Core.hpp>

#include "diffusion.hpp"

int main(int argc, char** argv)
{
    const Kokkos::ScopeGuard guard(argc, argv);
    const NeoN::Executor exec {NeoN::SerialExecutor {}};
    applicationWidthExample::solveDiffusion<NEON_APPLICATION_AD_WIDTH>(exec);
}
