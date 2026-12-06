#!/usr/bin/env bash
#
# run_test_evals.sh -- one-time held-out TEST evaluation for every completed
# cell. Runs SEQUENTIALLY on one GPU (evals are ~1-2 min each; sequential
# keeps results_test.csv appends race-free). Idempotent-ish: it appends one
# row per invocation, so only run it ONCE per cell (delete results_test.csv
# to redo the whole set cleanly).
#
# Usage:
#   rm -f outputs/tables/results_test.csv   # start clean
#   nohup bash tools/run_test_evals.sh > runs/test_evals.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"
GPU=0
PORT=29650

cells=(
  "heads 10 0" "heads 10 1" "heads 10 2"
  "decoder_heads 10 0" "decoder_heads 10 1" "decoder_heads 10 2"
  "full 10 0" "full 10 1" "full 10 2"
  "heads 100 0" "full 100 0"
)

for c in "${cells[@]}"; do
  set -- $c
  echo "[$(date '+%H:%M:%S')] TEST eval: $1 $2% seed$3"
  cd "$ROOT/tools" && CUDA_VISIBLE_DEVICES="$GPU" "$PY" -m torch.distributed.run \
    --nproc_per_node=1 --master_port="$PORT" \
    eval_test.py --strategy "$1" --budget "$2" --seed "$3" 2>&1 | grep -E "\[TEST\]|Error|error" || true
done
echo "[$(date '+%H:%M:%S')] all test evals done -> outputs/tables/results_test.csv"
