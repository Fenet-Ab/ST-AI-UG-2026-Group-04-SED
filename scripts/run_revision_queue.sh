#!/usr/bin/env bash
# Runs the experiments of the revised paper one after another.
# Every step is resumable: rerunning this script continues where it stopped.
# STEPS selects a subset of the experiments.
# Usage: STEPS="feynman" SEEDS="0 1 2" BUDGET=10000 WORKERS=4 bash scripts/run_revision_queue.sh
set -u
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
SEEDS=${SEEDS:-0}
BUDGET=${BUDGET:-10000}
WORKERS=${WORKERS:-4}
STEPS=${STEPS:-feynman srbench feynman_noise nguyen}
GROUP=${GROUP:-all}  # methods for the noise-free feynman and nguyen steps
COMPARISON=${COMPARISON:-comparison}  # methods for the other steps
OUT=${OUT:-results/revision/budget_$BUDGET}
mkdir -p "$OUT"

run() {  # run <seed> <name> <benchmark> <method group> <noise>
    local dir="$OUT/$2/seed_$1"
    mkdir -p "$dir"
    echo "$(date '+%F %T') start $2 seed $1"
    .venv/bin/python scripts/run_full_baseline_benchmark.py \
        --benchmarks "$3" --method-group "$4" --sigmas "$5" \
        --seeds "$1" --budget "$BUDGET" --subset-size 1000 \
        --max-workers "$WORKERS" --julia-workers 1 --container-workers "${CONTAINER_WORKERS:-1}" \
        --output-dir "$dir" > "$dir/run.log" 2>&1
    echo "$(date '+%F %T') end $2 seed $1 (exit $?)"
}

for seed in $SEEDS; do
    for step in $STEPS; do
        case $step in
            feynman)       run "$seed" feynman       feynman "$GROUP"   0.0 ;;
            srbench)       run "$seed" srbench       srbench "$COMPARISON" 0.0 ;;
            feynman_noise) run "$seed" feynman_noise feynman "$COMPARISON" 0.1 ;;
            nguyen)        run "$seed" nguyen        nguyen  "$GROUP"   0.0 ;;
            *) echo "unknown step: $step"; exit 1 ;;
        esac
    done
done
