"""
Validate a converted HIT-UAV COCO annotation file against the checks listed
in the research plan's Data Preparation section:
  - no negative/zero box widths or heights
  - boxes lie within image bounds after clipping
  - no invalid category ids
  - no missing image references (every annotation.image_id exists in images)
  - no duplicate annotation ids
  - reports per-category instance counts

Cross-split checks (train/val/test overlap, low-data subset containment) are
handled separately once the subset exists (see create_subset.py), since a
single-file validator can't see across splits.

Usage:
    python validate_coco.py --ann ../dataset/HIT-UAV/annotations/instances_train.json
    python validate_coco.py --all   # validates train/val/test in one go
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

VALID_CATEGORY_IDS = {0, 1, 2, 3}
DEFAULT_ANN_DIR = Path(__file__).parent.parent / "dataset/HIT-UAV/annotations"


def validate(ann_path: Path) -> bool:
    data = json.loads(ann_path.read_text())
    images = {img["id"]: img for img in data["images"]}
    annotations = data["annotations"]

    errors = []

    # duplicate annotation ids
    ann_ids = [a["id"] for a in annotations]
    dup_ids = [aid for aid, c in Counter(ann_ids).items() if c > 1]
    if dup_ids:
        errors.append(f"{len(dup_ids)} duplicate annotation ids, e.g. {dup_ids[:5]}")

    missing_image_refs = 0
    bad_boxes = 0
    out_of_bounds = 0
    bad_categories = 0

    for ann in annotations:
        img = images.get(ann["image_id"])
        if img is None:
            missing_image_refs += 1
            continue

        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            bad_boxes += 1

        if x < 0 or y < 0 or (x + w) > img["width"] or (y + h) > img["height"]:
            out_of_bounds += 1

        if ann["category_id"] not in VALID_CATEGORY_IDS:
            bad_categories += 1

    if missing_image_refs:
        errors.append(f"{missing_image_refs} annotations reference a missing image_id")
    if bad_boxes:
        errors.append(f"{bad_boxes} annotations have non-positive width/height")
    if out_of_bounds:
        errors.append(f"{out_of_bounds} annotations lie outside image bounds")
    if bad_categories:
        errors.append(f"{bad_categories} annotations use an invalid category_id")

    cat_names = {c["id"]: c["name"] for c in data["categories"]}
    per_cat = Counter(ann["category_id"] for ann in annotations)
    counts_str = ", ".join(f"{cat_names.get(k, k)}={v}" for k, v in sorted(per_cat.items()))

    print(f"--- {ann_path.name} ---")
    print(f"  images={len(images)} annotations={len(annotations)}")
    print(f"  per-category: {counts_str}")

    if errors:
        print("  FAILED:")
        for e in errors:
            print(f"    - {e}")
        return False

    print("  OK: all checks passed")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ann", type=str, default=None)
    parser.add_argument("--all", action="store_true", help="validate instances_{train,val,test}.json")
    parser.add_argument("--ann-dir", type=str, default=str(DEFAULT_ANN_DIR))
    args = parser.parse_args()

    if args.all:
        paths = [Path(args.ann_dir) / f"instances_{s}.json" for s in ("train", "val", "test")]
    elif args.ann:
        paths = [Path(args.ann)]
    else:
        parser.error("pass --ann <file> or --all")

    all_ok = True
    for p in paths:
        all_ok &= validate(p)

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
