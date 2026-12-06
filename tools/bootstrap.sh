#!/usr/bin/env bash
#
# bootstrap.sh -- fetch/regenerate everything that is NOT committed to git.
#
# A fresh `git clone` of this research repo contains only code, configs, docs,
# and splits/. This script pulls the heavy, external "starter stuff":
#   1. upstream RT-DETRv4 code clone
#   2. HIT-UAV dataset clone + image symlinks
#   3. official RT-DETRv4-S checkpoint (Google Drive, via gdown)
#   4. regenerates the COCO annotations + 10% subset + budget ann files
#
# The HGNetv2 ImageNet backbone weight (tools/pretrain/hgnetv2/*.pth) is NOT
# fetched here -- the first training run auto-downloads it from
# https://github.com/Peterande/storage/releases/download/dfinev1.0/PPHGNetV2_B0_stage1.pth
# (needs network; on an offline box, pre-place it under the run CWD's ./pretrain/hgnetv2/).
#
# Idempotent: each step is skipped if its output already exists.
# Run from anywhere; paths are anchored to this script's location.
#
# Usage:
#   bash tools/bootstrap.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"
cd "$ROOT"

# Pinned upstream revisions (what Day 1 was built against). Remove the
# `--branch`/checkout lines if you deliberately want latest main.
RTDETR_REPO="https://github.com/RT-DETRs/RT-DETRv4.git"
RTDETR_COMMIT="55fefaa"
HITUAV_REPO="https://github.com/suojiashun/hit-uav-infrared-thermal-dataset.git"
HITUAV_COMMIT="6692596"

CKPT_DRIVE_ID="1jDAVxblqRPEWed7Hxm6GwcEl7zn72U6z"
CKPT_MD5="119a9d6d5b026df3fa2d07941a15dab6"
CKPT_PATH="$ROOT/checkpoints/rtv4_hgnetv2_s_coco.pth"

echo "== research root: $ROOT =="

# --- 1. upstream RT-DETRv4 code ---
if [ -d "$ROOT/RT-DETRv4/engine" ]; then
  echo "[1/4] RT-DETRv4 clone present -- skip"
else
  echo "[1/4] cloning RT-DETRv4 ..."
  git clone "$RTDETR_REPO" "$ROOT/RT-DETRv4"
  git -C "$ROOT/RT-DETRv4" checkout --detach "$RTDETR_COMMIT"
fi

# --- 2. HIT-UAV dataset + symlinks ---
if [ -d "$ROOT/dataset/HIT-UAV-src/normal_json" ]; then
  echo "[2/4] HIT-UAV clone present -- skip"
else
  echo "[2/4] cloning HIT-UAV dataset (~1.2GB) ..."
  git clone "$HITUAV_REPO" "$ROOT/dataset/HIT-UAV-src"
  git -C "$ROOT/dataset/HIT-UAV-src" checkout --detach "$HITUAV_COMMIT"
fi
# Existing clones must also match the recorded revisions; never silently use latest.
for spec in "RT-DETRv4:$RTDETR_COMMIT" "dataset/HIT-UAV-src:$HITUAV_COMMIT"; do
  repo="${spec%:*}"
  revision="${spec##*:}"
  expected="$(git -C "$ROOT/$repo" rev-parse "$revision^{commit}")"
  actual="$(git -C "$ROOT/$repo" rev-parse HEAD)"
  if [ "$actual" != "$expected" ] || [ -n "$(git -C "$ROOT/$repo" status --porcelain)" ]; then
    echo "Expected a clean $repo checkout at $revision; refusing to continue." >&2
    exit 1
  fi
done
mkdir -p "$ROOT/dataset/HIT-UAV"
ln -sfn ../HIT-UAV-src/normal_json/train "$ROOT/dataset/HIT-UAV/images_train"
ln -sfn ../HIT-UAV-src/normal_json/val   "$ROOT/dataset/HIT-UAV/images_val"
ln -sfn ../HIT-UAV-src/normal_json/test  "$ROOT/dataset/HIT-UAV/images_test"
echo "      image symlinks ok"

# --- 3. official RT-DETRv4-S checkpoint ---
if [ -f "$CKPT_PATH" ]; then
  echo "[3/4] checkpoint present -- skip"
else
  echo "[3/4] downloading RT-DETRv4-S checkpoint via gdown ..."
  mkdir -p "$ROOT/checkpoints"
  "$PY" -m gdown "$CKPT_DRIVE_ID" -O "$CKPT_PATH"
fi
echo "      verifying checkpoint md5 (expect $CKPT_MD5) ..."
GOT_MD5="$(md5sum "$CKPT_PATH" | awk '{print $1}')"
if [ "$GOT_MD5" != "$CKPT_MD5" ]; then
  echo "  !! MD5 MISMATCH: got $GOT_MD5 -- checkpoint may be corrupt/wrong" >&2
  exit 1
fi
echo "      md5 ok"

# --- 4. regenerate COCO annotations + subset + budget files ---
echo "[4/4] regenerating annotations + subset ..."
"$PY" "$ROOT/data_tools/convert_to_coco.py" \
  --src-dir "$ROOT/dataset/HIT-UAV-src/normal_json/annotations" \
  --out-dir "$ROOT/dataset/HIT-UAV/annotations"
"$PY" "$ROOT/data_tools/validate_coco.py" --all
# Preserve the released subsets and prepare every seed used in the paper.
"$PY" "$ROOT/data_tools/build_budget_annotations.py" --budget 100
for seed in 0 1 2; do
  if [ ! -f "$ROOT/splits/train_10_seed${seed}_ids.json" ]; then
    echo "Missing released subset for seed $seed; restore splits/ first." >&2
    exit 1
  fi
  "$PY" "$ROOT/data_tools/build_budget_annotations.py" --budget 10 --seed "$seed"
done

echo
echo "== bootstrap complete. See REPRODUCE.md for training and evaluation commands. =="
