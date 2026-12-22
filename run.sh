#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

plan=$(mktemp "${TMPDIR:-/tmp}/XXXXXXXX")
trap 'rm -f "$plan"' EXIT

run_wanda() {
    python3 -m experiments.allocate "$@" --plan "$plan"
    python3 -m experiments.evaluate "$plan" --output-dir "${OUT_DIR:-results}"
}

if [ "$#" -gt 0 ]; then
    run_wanda "$@"
    exit
fi

for s in 0.7 0.6 0.5 0.4; do
    for q in 40 80 160; do
        for delta in 0.20 0.10 0.15; do
            run_wanda "$s" "$q" "$delta"
        done
    done
done
