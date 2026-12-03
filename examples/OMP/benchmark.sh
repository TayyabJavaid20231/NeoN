#!/usr/bin/env bash
# SPDX-License-Identifier: Unlicense

set -euo pipefail

example=$(cd -- "$(dirname -- "$0")" && pwd)
benchmark="$example/build/neon/bin/benchmark"
results="$example/results"

if [[ ! -x "$benchmark" ]]; then
    printf 'Run bash build.sh in %s first.\n' "$example" >&2
    exit 1
fi

export OMP_PROC_BIND=${OMP_PROC_BIND:-spread}
export OMP_PLACES=${OMP_PLACES:-cores}

mkdir -p -- "$results"
csv=$(mktemp "$results/.benchmark.XXXXXX")
trap 'rm -f -- "$csv"' EXIT
printf 'threads,passive_ms,active_ms\n' > "$csv"
for threads in 1 2 4 8; do
    if (( threads > 1 )); then
        sleep 2
    fi
    "$benchmark" "$threads" >> "$csv"
done

mv -- "$csv" "$results/benchmark.csv"
cat -- "$results/benchmark.csv"
