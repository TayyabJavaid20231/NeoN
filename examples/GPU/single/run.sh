#!/usr/bin/env bash
# SPDX-License-Identifier: Unlicense

#SBATCH --job-name=heat-diffusion
#SBATCH --partition=pc-gpu-3060
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --time=00:05:00

set -euo pipefail

if (( $# == 0 )); then
    set -- forwardSim dualSim benchmark
elif (( $# != 1 )) || [[ $1 != forwardSim && $1 != dualSim && $1 != benchmark ]]; then
    printf 'Usage: sbatch run.sh [forwardSim|dualSim|benchmark]\n' >&2
    exit 2
fi

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'Submit with sbatch from examples/GPU/single.\n' >&2
    exit 2
fi

results="$PWD/results"
build=${HEAT_BUILD_DIR:-"$PWD/build"}
for executable in "$@"; do
    if [[ ! -x "$build/$executable" ]]; then
        printf 'Executable %s is missing. Run bash build.sh from examples/GPU/single first.\n' \
            "$build/$executable" >&2
        exit 1
    fi
done
build=$(cd -- "$build" && pwd)

scratch_root=$(cd -- "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}" && pwd)
scratch=$(mktemp -d -- "$scratch_root/heat-diffusion.${SLURM_JOB_ID}.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
mkdir -- "$scratch/results"
if [[ -d $results ]]; then
    cp -a -- "$results/." "$scratch/results/"
fi

cd -- "$scratch"
for executable in "$@"; do
    srun --ntasks=1 "$build/$executable"
done

if ! mkdir -p -- "$results" || ! cp -au -- "$scratch/results/." "$results/"; then
    trap - EXIT
    printf 'Could not copy results to %s. Staged files are in %s/results.\n' "$results" "$scratch" >&2
    exit 1
fi
