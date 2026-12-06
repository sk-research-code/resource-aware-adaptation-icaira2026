#!/usr/bin/env bash
# Sequentially populate outputs/tables/results_per_class_test.csv.
# Idempotent per cell: eval_per_class_test.py replaces existing rows for the
# same strategy/budget/seed. Sequential execution avoids CSV races and keeps
# the GPU memory footprint predictable.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"
GPU=0
PORT=29680

cells=(
  "heads 10 0" "heads 10 1" "heads 10 2"
  "decoder_heads 10 0" "decoder_heads 10 1" "decoder_heads 10 2"
  "full 10 0" "full 10 1" "full 10 2"
  "heads 100 0" "full 100 0"
)

for cell in "${cells[@]}"; do
  set -- $cell
  echo "[$(date '+%H:%M:%S')] per-class test: $1 $2% seed$3"
  cd "$ROOT" && CUDA_VISIBLE_DEVICES="$GPU" "$PY" -m torch.distributed.run \
    --nproc_per_node=1 --master_port="$PORT" \
    tools/eval_per_class_test.py --strategy "$1" --budget "$2" --seed "$3" \
    --device cuda:0 2>&1 | grep -E "\[PER_CLASS_TEST\]|AP=|Error|error" || true
done

echo "[$(date '+%H:%M:%S')] all per-class test evaluations done"
