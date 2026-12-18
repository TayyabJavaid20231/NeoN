#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )) || [[ ${1:-} == --help ]]; then
    printf 'Usage: bash run_benchmark.sh [OUTPUT_CSV]\n'
    printf 'Set BENCHMARK_COOLDOWN_SECONDS to change the 10-second cooldown.\n'
    exit "$(( $# > 1 ))"
fi

benchmark_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
example_dir=$(dirname -- "$benchmark_dir")
parent_build="$example_dir/build/neon"
database="$parent_build/compile_commands.json"
output=${1:-"$benchmark_dir/benchmark.csv"}
cooldown=${BENCHMARK_COOLDOWN_SECONDS:-10}

if [[ ! "$cooldown" =~ ^[0-9]+$ ]]; then
    printf 'BENCHMARK_COOLDOWN_SECONDS must be a non-negative integer.\n' >&2
    exit 2
fi
if [[ ! -r "$database" ]]; then
    printf 'The existing OMP build is missing %s.\n' "$database" >&2
    exit 1
fi
if ! command -v jq >/dev/null; then
    printf 'Install jq to read the parent build’s compilation database.\n' >&2
    exit 1
fi

replace_argument() {
    local -n arguments=$1
    local index
    for index in "${!arguments[@]}"; do
        if [[ ${arguments[index]} == "$2" ]]; then
            arguments[index]=$3
            return
        fi
    done
    printf 'Missing argument %s in the parent benchmark build command.\n' "$2" >&2
    exit 1
}

# Reuse the parent target's flags and link dependencies without building it.
parent_source=$(realpath -- "$example_dir/benchmark.cpp")
entry=$(jq -ce --arg source "$parent_source" '
    [.[] | select(.file == $source)] |
    if length == 1 then .[0] else error("expected one parent benchmark compile command") end
' "$database")
compile_dir=$(jq -er '.directory' <<< "$entry")
original_object=$(jq -er '.output' <<< "$entry")
compile_command=$(jq -er '.command' <<< "$entry")
link_commands=$(ninja -C "$parent_build" -t commands bin/benchmark)
link_command=${link_commands##*$'\n'}
link_command=${link_command#': && '}
link_command=${link_command%' && :'}

# Tokenize the generated commands and run them as argument arrays.
compile_words=$(xargs -r printf '%s\n' <<< "$compile_command")
link_words=$(xargs -r printf '%s\n' <<< "$link_command")
mapfile -t compile_args <<< "$compile_words"
mapfile -t link_args <<< "$link_words"

local_build="$benchmark_dir/build"
mkdir -p -- "$local_build"
object="$local_build/benchmark.o"
binary="$local_build/dual_heat_benchmark"
replace_argument compile_args "$original_object" "$object"
replace_argument compile_args "$parent_source" "$benchmark_dir/benchmark.cpp"
replace_argument link_args "$original_object" "$object"
replace_argument link_args 'bin/benchmark' "$binary"

(cd -- "$compile_dir" && "${compile_args[@]}" -I "$example_dir")
sleep "$cooldown"
(cd -- "$parent_build" && "${link_args[@]}")

mkdir -p -- "$(dirname -- "$output")"
temporary_csv=$(mktemp -- "${output}.XXXXXX")
trap 'rm -f -- "$temporary_csv"' EXIT
printf '%s\n' 'omp_threads,passive_assembly_ms,passive_solve_ms,passive_total_ms,active_assembly_ms,active_solve_ms,active_total_ms' > "$temporary_csv"

for threads in 1 2 4 8; do
    sleep "$cooldown"
    printf 'Benchmarking %d OpenMP thread(s)\n' "$threads" >&2
    row=$(OMP_NUM_THREADS="$threads" OMP_PROC_BIND="${OMP_PROC_BIND:-false}" timeout 120 "$binary" "$threads") || {
        status=$?
        printf 'Benchmark failed for %d OpenMP thread(s) with exit status %d.\n' "$threads" "$status" >&2
        exit "$status"
    }
    if [[ ! "$row" =~ ^${threads}(,[0-9]+\.[0-9]+){6}$ ]]; then
        printf 'Expected one timing row for %d OpenMP thread(s).\n' "$threads" >&2
        exit 1
    fi
    printf '%s\n' "$row" >> "$temporary_csv"
done

mv -fT -- "$temporary_csv" "$output"
printf 'Saved %s\n' "$output"
