"""
Build a fixed, class-aware 10% (or arbitrary %) subset of the HIT-UAV
training set, per the research plan's Data Preparation section.

Method (rarity-first greedy stratified sampling -- a pragmatic, documented
approximation, not a claim of perfect statistical stratification):
  1. For each class, find all images containing at least one instance.
  2. Walk classes rarest-first (OtherVehicle is rarest at 79/2029 images).
     For each class, sample round(10% of that class's image pool) images,
     preferring images not yet selected.
  3. Top up with uniformly random images (from the remaining pool) until the
     overall image-count target is hit.
  4. Save selected image ids + a stats report (per-class image/instance
     counts, so under/over-representation is visible and honestly reported).

This subset is TRAINING IMAGES ONLY -- val/test are never touched here.

Usage:
    python create_subset.py --budget 0.10 --seed 0
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_ANN = Path(__file__).parent.parent / "dataset/HIT-UAV/annotations/instances_train.json"
DEFAULT_OUT_DIR = Path(__file__).parent.parent / "splits"
CATEGORY_NAMES = {0: "Person", 1: "Car", 2: "Bicycle", 3: "OtherVehicle"}


def build_subset(data: dict, budget: float, seed: int) -> list:
    rng = random.Random(seed)

    images_by_id = {img["id"]: img for img in data["images"]}
    all_ids = list(images_by_id.keys())

    class_images = defaultdict(set)
    for ann in data["annotations"]:
        class_images[ann["category_id"]].add(ann["image_id"])

    target_total = round(len(all_ids) * budget)

    selected: set = set()
    # rarest class first, so rare classes get first claim on the budget
    # before Person/Car (the common classes) can consume it all.
    for cat_id in sorted(class_images, key=lambda c: len(class_images[c])):
        if len(selected) >= target_total:
            break
        pool = list(class_images[cat_id])
        rng.shuffle(pool)
        target_for_class = round(len(pool) * budget)
        needed = target_for_class
        for img_id in pool:
            if needed <= 0 or len(selected) >= target_total:
                break
            if img_id not in selected:
                selected.add(img_id)
                needed -= 1

    # top up to overall target with uniformly random remaining images
    remaining = [i for i in all_ids if i not in selected]
    rng.shuffle(remaining)
    while len(selected) < target_total and remaining:
        selected.add(remaining.pop())

    return sorted(selected)


def summarize(data: dict, selected_ids: set) -> dict:
    total_images = len(data["images"])
    total_anns = len(data["annotations"])

    sel_anns = [a for a in data["annotations"] if a["image_id"] in selected_ids]
    per_class_full = Counter(a["category_id"] for a in data["annotations"])
    per_class_sub = Counter(a["category_id"] for a in sel_anns)

    report = {
        "seed": None,  # filled in by caller
        "full_train_images": total_images,
        "full_train_annotations": total_anns,
        "subset_images": len(selected_ids),
        "subset_annotations": len(sel_anns),
        "per_class": {},
    }
    for cat_id, name in CATEGORY_NAMES.items():
        full_n = per_class_full.get(cat_id, 0)
        sub_n = per_class_sub.get(cat_id, 0)
        report["per_class"][name] = {
            "full_instances": full_n,
            "subset_instances": sub_n,
            "subset_pct_of_full": round(100 * sub_n / full_n, 2) if full_n else None,
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ann", type=str, default=str(DEFAULT_ANN))
    parser.add_argument("--budget", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    data = json.loads(Path(args.ann).read_text())
    selected_ids = build_subset(data, args.budget, args.seed)

    report = summarize(data, set(selected_ids))
    report["seed"] = args.seed
    report["budget"] = args.budget

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pct_tag = int(round(args.budget * 100))
    ids_path = out_dir / f"train_{pct_tag}_seed{args.seed}_ids.json"
    stats_path = out_dir / f"train_{pct_tag}_seed{args.seed}_stats.json"

    ids_path.write_text(json.dumps(selected_ids))
    stats_path.write_text(json.dumps(report, indent=2))

    print(f"Selected {len(selected_ids)} / {report['full_train_images']} images "
          f"(target {report['budget']*100:.0f}%) -> {ids_path}")
    print(json.dumps(report["per_class"], indent=2))


if __name__ == "__main__":
    main()
