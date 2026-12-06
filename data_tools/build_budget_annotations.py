"""
Materialize a budget-specific training annotation file (e.g.
instances_train_10_seed0.json) by filtering the full instances_train.json
down to the image ids saved by create_subset.py. Also writes an
instances_train_100.json alias (=full training set) so every run, regardless
of budget, points at an explicitly-named annotation file rather than some
runs using the "default" file implicitly -- keeps the run manifest honest
per the plan's fairness-controls section.

Usage:
    python build_budget_annotations.py --budget 10 --seed 0
    python build_budget_annotations.py --budget 100
"""

import argparse
import json
from pathlib import Path

ANN_DIR = Path(__file__).parent.parent / "dataset/HIT-UAV/annotations"
SPLITS_DIR = Path(__file__).parent.parent / "splits"


def filter_to_subset(full: dict, image_ids: set) -> dict:
    images = [img for img in full["images"] if img["id"] in image_ids]
    annotations = [a for a in full["annotations"] if a["image_id"] in image_ids]
    return {
        "info": full.get("info", {}),
        "licenses": full.get("licenses", []),
        "images": images,
        "annotations": annotations,
        "categories": full["categories"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, required=True, help="10, 30, or 100")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    full = json.loads((ANN_DIR / "instances_train.json").read_text())

    if args.budget == 100:
        out_path = ANN_DIR / "instances_train_100.json"
        out_path.write_text(json.dumps(full))
        print(f"100% budget = full training set: {len(full['images'])} images -> {out_path}")
        return

    ids_path = SPLITS_DIR / f"train_{args.budget}_seed{args.seed}_ids.json"
    image_ids = set(json.loads(ids_path.read_text()))
    subset = filter_to_subset(full, image_ids)

    out_path = ANN_DIR / f"instances_train_{args.budget}_seed{args.seed}.json"
    out_path.write_text(json.dumps(subset))
    print(f"{args.budget}% budget seed {args.seed}: {len(subset['images'])} images, "
          f"{len(subset['annotations'])} annotations -> {out_path}")


if __name__ == "__main__":
    main()
