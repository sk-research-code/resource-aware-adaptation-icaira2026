#!/usr/bin/env bash
#
# run_campaign.sh -- self-driving orchestrator for the remaining 11-run matrix.
#
# Runs unattended (nohup) overnight. Two independent GPU lanes; each lane runs
# its jobs sequentially and only starts a job once ITS gpu is free -- so it
# naturally "adopts" the already-running calibration jobs (waits them out on
# that GPU, no idle stalling of the other GPU). Short 10% runs are front-loaded
# for fast feedback; the two heavy 100% runs go last. Idempotent: any run that
# already produced resource_metrics.json is skipped, so this is safe to re-run.
# Each job auto-retries once if it dies without completing (the transient
# DataLoader-worker startup crash we saw).
#
# All 11 runs of the matrix (calibration heads/full @10% s0 are included and
# will simply be skipped if already complete):
#   10%: {heads, decoder_heads, full} x seeds {0,1,2}
#   100%: {heads, full} x seed 0
#
# Usage:
#   nohup bash tools/run_campaign.sh > runs/campaign.log 2>&1 &
#   tail -f runs/campaign.log
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="$ROOT/tools"
PY="${PYTHON:-python}"
mkdir -p "$ROOT/runs"
EPOCHS=72
MAX_ATTEMPTS=2

ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(ts)] $*"; }

# Belt-and-suspenders for the DataLoader-worker FD-exhaustion crash: raise the
# soft open-file limit (the in-process fix in run_pilot_train.py is the real
# one; this covers torchrun's own FDs too). Hard limit here is 1048576.
ulimit -n 65536 2>/dev/null || true

run_dir_name() { echo "rtv4_s_hituav_${1}_${2}pct_seed${3}"; }  # strategy budget seed

is_done() {  # strategy budget seed -- true only if a NON-smoke run completed
  local f="$ROOT/runs/$(run_dir_name "$1" "$2" "$3")/resource_metrics.json"
  [ -f "$f" ] && ! grep -q '"smoke_test": true' "$f"
}

wait_gpu_free() {  # gpu_index -- block until no compute app is on that GPU
  local gpu="$1"
  while nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q '[0-9]'; do
    sleep 30
  done
}

run_one() {  # gpu strategy budget seed port
  local gpu="$1" strat="$2" budget="$3" seed="$4" port="$5"
  local name; name="$(run_dir_name "$strat" "$budget" "$seed")"
  local attempt=1
  while [ "$attempt" -le "$MAX_ATTEMPTS" ]; do
    wait_gpu_free "$gpu"
    # Re-check AFTER the gpu frees: a calibration job for this exact cell may
    # have just finished while we were waiting -- don't launch a duplicate.
    if is_done "$strat" "$budget" "$seed"; then
      log "GPU$gpu SKIP  $name (already complete)"; return 0
    fi
    log "GPU$gpu START $name (epochs=$EPOCHS, attempt $attempt, port $port)"
    ( cd "$TOOLS" && CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m torch.distributed.run \
        --nproc_per_node=1 --master_port="$port" \
        run_pilot_train.py --strategy "$strat" --budget "$budget" --seed "$seed" \
        --epochs "$EPOCHS" ) >> "$ROOT/runs/${name}.out" 2>&1
    if is_done "$strat" "$budget" "$seed"; then
      log "GPU$gpu DONE  $name"; return 0
    fi
    log "GPU$gpu FAILED $name (attempt $attempt, no resource_metrics.json) -- retrying after 30s"
    attempt=$((attempt + 1)); sleep 30
  done
  log "GPU$gpu GIVEUP $name after $MAX_ATTEMPTS attempts"; return 1
}

# --- lane definitions (strategy budget seed), shorts first, heavy 100% last ---
# The two calibration cells (heads/full @10% seed0) are included FIRST and are
# skipped by is_done if calibration already finished -- if calibration instead
# crashed, the campaign self-heals by running them. Balanced ~evenly by
# estimated wall-time across the two GPU lanes.
lane0=(
  "heads 10 0"
  "decoder_heads 10 0"
  "heads 10 1"
  "full 100 0"
)
lane1=(
  "full 10 0"
  "heads 10 2"
  "full 10 2"
  "decoder_heads 10 1"
  "decoder_heads 10 2"
  "full 10 1"
  "heads 100 0"
)

gpu_lane() {  # gpu port  job...   (jobs passed as remaining args, space-split)
  local gpu="$1"; shift
  local port="$1"; shift
  for job in "$@"; do
    # shellcheck disable=SC2086
    run_one "$gpu" $job "$port"
  done
  log "GPU$gpu lane complete"
}

log "=== campaign start: EPOCHS=$EPOCHS, 2 GPU lanes ==="
log "lane0 (GPU0): ${lane0[*]}"
log "lane1 (GPU1): ${lane1[*]}"

# Launch both lanes; stagger GPU1 by 60s so the two lanes never spawn their
# first job's DataLoader workers at the same instant (the collision we hit).
gpu_lane 0 29601 "${lane0[@]}" &
P0=$!
sleep 60
gpu_lane 1 29602 "${lane1[@]}" &
P1=$!

wait "$P0" "$P1"
log "=== all lanes finished; aggregating results ==="

( cd "$TOOLS/../experiment_tools" && "$PY" collect_results.py ) >> "$ROOT/runs/campaign.log" 2>&1 || true
( cd "$TOOLS/../experiment_tools" && "$PY" make_figures.py --tables-dir "$ROOT/outputs/tables" ) >> "$ROOT/runs/campaign.log" 2>&1 || true

log "=== campaign complete. See outputs/tables/results_val.csv and outputs/figures/ ==="
