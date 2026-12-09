#!/usr/bin/env bash
# SPDX-License-Identifier: Unlicense

#SBATCH --job-name=heat-diffusion-benchmark
#SBATCH --time=00:05:00
#SBATCH --partition=pc-gpu-3060
#SBATCH --nodelist=ant10,ant11
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1

set -euo pipefail

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'Submit with sbatch benchmark.sh from examples/GPU/multi.\n' >&2
    exit 2
fi

build=${HEAT_BUILD_DIR:-"$PWD/build"}
if [[ ! -x "$build/benchmark" ]]; then
    printf 'Executable %s is missing. Run bash build.sh from examples/GPU/multi first.\n' \
        "$build/benchmark" >&2
    exit 1
fi

export NEON_FORCE_HOST_BUFFER=1
mkdir -p results
csv=$(mktemp results/.benchmark.XXXXXXXX)
trap 'rm -f -- "$csv"' EXIT
printf 'ranks,passive_ms,active_ms\n' > "$csv"

if ! row=$(srun --mpi=pmix --exact --nodes=2 --ntasks=2 --ntasks-per-node=1 \
    --gpus-per-task=1 "$build/benchmark"); then
    printf '%s\n' "$row" >&2
    exit 1
fi
printf '%s\n' "$row"
if [[ ! $row =~ ^2,[0-9]+[.][0-9]+,[0-9]+[.][0-9]+$ ]]; then
    printf 'Expected one CSV timing row for 2 ranks.\n' >&2
    exit 1
fi
printf '%s\n' "$row" >> "$csv"

mv -- "$csv" results/benchmark.csv
