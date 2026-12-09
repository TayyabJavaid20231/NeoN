#!/usr/bin/env bash
# SPDX-License-Identifier: Unlicense

#SBATCH --job-name=heat-diffusion-multi
#SBATCH --partition=pc-gpu-3060
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --time=00:05:00

set -euo pipefail

if (( $# == 0 )); then
    set -- forwardSim dualSim
elif (( $# != 1 )) || [[ $1 != forwardSim && $1 != dualSim && $1 != benchmark ]]; then
    printf 'Usage: sbatch run.sh [forwardSim|dualSim|benchmark]\n' >&2
    exit 2
fi

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'Submit with sbatch from examples/GPU/multi.\n' >&2
    exit 2
fi

build=${HEAT_BUILD_DIR:-"$PWD/build"}
for executable in "$@"; do
    if [[ ! -x "$build/$executable" ]]; then
        printf 'Executable %s is missing. Run bash build.sh from examples/GPU/multi first.\n' \
            "$build/$executable" >&2
        exit 1
    fi
done
build=$(cd -- "$build" && pwd)

# The bundled Ginkgo build and NeoN's halo exchange can both stage through host memory.
export NEON_FORCE_HOST_BUFFER=1

for executable in "$@"; do
    srun --mpi=pmix --ntasks="$SLURM_NTASKS" --gpus-per-task=1 "$build/$executable"
done
