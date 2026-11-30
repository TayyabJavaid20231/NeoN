# SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
#
# SPDX-License-Identifier: Unlicense

neon_unit_test(ddtOperator)
neon_unit_test(laplacianOperator)
if(NeoN_WITH_GINKGO)
  neon_unit_test(vectorDiffusion)
  neon_unit_test(adOperators)
endif()
neon_unit_test(cellLimitedGrad)
neon_unit_test(gaussGreenDiv)
neon_unit_test(boundedDiv)
neon_unit_test(gaussGreenDivLaplacian)
neon_unit_test(sourceTerm)
if(NeoN_WITH_GINKGO)
  neon_unit_test(adRegistered)
endif()
