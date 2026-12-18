# SPDX-License-Identifier: Unlicense
# SPDX-FileCopyrightText: 2026 NeoN authors

# SPDX-License-Identifier: Unlicense
# SPDX-FileCopyrightText: 2026 NeoN authors

# Relative to the src directory in both the checkout and the installed package.
set(NeoN_AD_SOURCES
    "core/vector/vector.cpp"
    "core/vector/vectorFreeFunctions.cpp"
    "finiteVolume/cellCentred/boundary/boundary.cpp"
    "finiteVolume/cellCentred/boundary/surface/processor.cpp"
    "finiteVolume/cellCentred/boundary/volume/processor.cpp"
    "finiteVolume/cellCentred/faceNormalGradient/corrected.cpp"
    "finiteVolume/cellCentred/faceNormalGradient/limitedCorrected.cpp"
    "finiteVolume/cellCentred/faceNormalGradient/uncorrected.cpp"
    "finiteVolume/cellCentred/fields/volumeField.cpp"
    "finiteVolume/cellCentred/interpolation/linear.cpp"
    "finiteVolume/cellCentred/interpolation/linearUpwind.cpp"
    "finiteVolume/cellCentred/interpolation/upwind.cpp"
    "finiteVolume/cellCentred/operators/boundedDiv.cpp"
    "finiteVolume/cellCentred/operators/cellLimitedGrad.cpp"
    "finiteVolume/cellCentred/operators/ddtOperator.cpp"
    "finiteVolume/cellCentred/operators/gaussGreenDiv.cpp"
    "finiteVolume/cellCentred/operators/gaussGreenGrad.cpp"
    "finiteVolume/cellCentred/operators/gaussGreenLaplacian.cpp"
    "finiteVolume/cellCentred/operators/sourceTerm.cpp"
    "finiteVolume/cellCentred/operators/surfaceIntegrate.cpp"
    "linearAlgebra/matrix.cpp"
    "linearAlgebra/utilities.cpp"
    "timeIntegration/timeIntegration.cpp"
)
