#!/usr/bin/env bash
# SPDX-License-Identifier: Unlicense

set -euo pipefail

example=$(cd -- "$(dirname -- "$0")" && pwd)
build=${HEAT_BUILD_DIR:-"$example/build"}
bin=$(cd -- "$build/neon/bin" && pwd)
launcher=${MPIEXEC:-mpiexec}
cooldown=${HEAT_COOLDOWN_SECONDS:-25}
export OMP_NUM_THREADS=1 OMP_DYNAMIC=false OMP_PROC_BIND=false KOKKOS_NUM_THREADS=1
cd -- "$example"

case "${1:-}" in
    fit)
        [[ $# -le 3 ]] || exit 2
        forward_ranks=${2:-4}
        inverse_ranks=${3:-$forward_ranks}
        "$launcher" -n "$forward_ranks" "$bin/forwardSim"
        sleep "$cooldown"
        "$launcher" -n "$inverse_ranks" "$bin/dualSim"
        ;;
    benchmark)
        [[ $# -eq 1 ]] || exit 2
        mkdir -p results
        csv=$(mktemp results/.benchmark.XXXXXX)
        trap 'rm -f -- "$csv"' EXIT
        printf 'ranks,passive_ms,active_ms\n' > "$csv"
        for ranks in 1 2 4 8; do
            if (( ranks > 1 )); then sleep "$cooldown"; fi
            "$launcher" -n "$ranks" "$bin/benchmark" | tee -a "$csv"
        done
        mv -- "$csv" results/benchmark.csv
        ;;
    *)
        printf '%s\n' 'Usage: bash run.sh fit [FORWARD_RANKS [INVERSE_RANKS]] | benchmark' >&2
        exit 2
        ;;
esac
