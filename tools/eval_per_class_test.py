"""
Evaluate one val-selected checkpoint on the held-out HIT-UAV test split and
write per-class COCO bbox metrics. This reuses the exact RT-DETRv4 evaluator
used by eval_test.py, then extracts class-wise AP@[.50:.95] and AP50 from the
COCO precision tensor (area=all, maxDets=100).

This is analysis of the already-selected checkpoints, not checkpoint selection:
test is never used to choose a model. The output is idempotent per run -- an
existing row for the same run/strategy/budget/seed is replaced.

Usage:
    python -m torch.distributed.run --nproc_per_node=1 --master_port=29680 \
        eval_per_class_test.py --strategy full --budget 100 --seed 0
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

RESEARCH_ROOT = Path(__file__).parent.parent
TOOLS_DIR = Path(__file__).parent
REPO_ROOT = RESEARCH_ROOT / "RT-DETRv4"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(TOOLS_DIR))

from release_config import load_config  # noqa: E402
from engine.misc import dist_utils  # noqa: E402
from engine.solver import TASKS  # noqa: E402
from engine.solver.det_engine import evaluate  # noqa: E402
from eval_test import fix_pos_embed, run_name  # noqa: E402
from verify_no_distillation import verify_no_distillation  # noqa: E402

CONFIG_PATH = RESEARCH_ROOT / "configs/hit_uav/rtv4_s_hituav.yml"
TEST_ANN = RESEARCH_ROOT / "dataset/HIT-UAV/annotations/instances_test.json"
IMG_TEST = RESEARCH_ROOT / "dataset/HIT-UAV/images_test"
OUTPUT_CSV = RESEARCH_ROOT / "outputs/tables/results_per_class_test.csv"
CSV_COLUMNS = ["strategy", "budget", "seed", "class", "AP", "AP50"]

# Keep the same matrix as the completed aggregate test evaluation.
ALL_CELLS = [
    ("heads", 10, 0), ("heads", 10, 1), ("heads", 10, 2),
    ("decoder_heads", 10, 0), ("decoder_heads", 10, 1),
    ("decoder_heads", 10, 2),
    ("full", 10, 0), ("full", 10, 1), ("full", 10, 2),
    ("heads", 100, 0), ("full", 100, 0),
]


def checkpoint_for(run_dir: Path) -> Path:
    best2 = run_dir / "best_stg2.pth"
    best1 = run_dir / "best_stg1.pth"
    checkpoint = best2 if best2.exists() else best1
    if not checkpoint.exists():
        raise FileNotFoundError(f"No best checkpoint in {run_dir}")
    return checkpoint


def class_metric_rows(coco_eval) -> list[dict]:
    """Extract AP and AP50 from precision[T,R,K,A,M]."""
    precision = np.asarray(coco_eval.eval["precision"])
    cat_ids = list(coco_eval.params.catIds)
    iou_thrs = np.asarray(coco_eval.params.iouThrs)
    ap50_index = int(np.flatnonzero(np.isclose(iou_thrs, 0.50))[0])

    rows = []
    for category_index, category_id in enumerate(cat_ids):
        category = coco_eval.cocoGt.loadCats([category_id])[0]
        # A=0 is area=all; M=-1 is maxDets=100 in COCOeval's precision tensor.
        all_iou = precision[:, :, category_index, 0, -1]
        ap_values = all_iou[all_iou > -1]
        at_50 = precision[ap50_index, :, category_index, 0, -1]
        ap50_values = at_50[at_50 > -1]
        rows.append({
            "class": category["name"],
            "AP": round(float(ap_values.mean()) if len(ap_values) else 0.0, 4),
            "AP50": round(float(ap50_values.mean()) if len(ap50_values) else 0.0, 4),
        })
    return rows


def write_rows(new_rows: list[dict]):
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    old_rows = []
    if OUTPUT_CSV.exists():
        with OUTPUT_CSV.open() as handle:
            old_rows = list(csv.DictReader(handle))
    key = {(r["strategy"], int(r["budget"]), int(r["seed"])) for r in new_rows}
    old_rows = [
        row for row in old_rows
        if (row["strategy"], int(row["budget"]), int(row["seed"])) not in key
    ]
    rows = old_rows + new_rows
    rows.sort(key=lambda r: (
        int(r["budget"]), r["strategy"], int(r["seed"]), r["class"]
    ))
    with OUTPUT_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", required=True, choices=["heads", "decoder_heads", "full"])
    parser.add_argument("--budget", required=True, type=int, choices=[10, 100])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    dist_utils.setup_distributed(print_rank=0, print_method="builtin", seed=args.seed)
    run = run_name(args.strategy, args.budget, args.seed)
    run_dir = RESEARCH_ROOT / "runs" / run
    checkpoint = checkpoint_for(run_dir)

    overrides = {
        "tuning": str(checkpoint),
        "device": args.device,
        "output_dir": str(run_dir),
        "val_dataloader": {"dataset": {
            "img_folder": str(IMG_TEST),
            "ann_file": str(TEST_ANN),
        }},
    }
    cfg = load_config(CONFIG_PATH, **overrides)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    _ = cfg.model
    fix_pos_embed(cfg.model, args.device)
    verify_no_distillation(cfg, cfg.model, cfg.criterion)

    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.eval()
    fix_pos_embed(dist_utils.de_parallel(solver.model), args.device)
    _, evaluator = evaluate(
        solver.model,
        solver.criterion,
        solver.postprocessor,
        solver.val_dataloader,
        solver.evaluator,
        solver.device,
    )
    rows = [
        {"strategy": args.strategy, "budget": args.budget, "seed": args.seed, **metrics}
        for metrics in class_metric_rows(evaluator.coco_eval["bbox"])
    ]
    write_rows(rows)
    print(f"[PER_CLASS_TEST] {run} ({checkpoint.name})")
    for row in rows:
        print(f"  {row['class']:>14s}: AP={row['AP']:.4f} AP50={row['AP50']:.4f}")
    print(f"[PER_CLASS_TEST] wrote {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
