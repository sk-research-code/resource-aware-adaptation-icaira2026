"""
Convert raw HIT-UAV annotation JSONs (normal_json/annotations/*.json) into
standard COCO-format instance files RT-DETRv4's CocoDetection loader expects.

Raw HIT-UAV quirks handled by this converter:
  - top-level key "annotation" (singular) -> "annotations"
  - image entries use "filename" -> "file_name"
  - DontCare (category_id=4) annotations are DROPPED, not remapped. This is a
    disclosed simplification: DontCare is <1% of annotations in every split,
    and standard pycocotools crowd/ignore semantics don't suppress
    false-positives across a *different* category id anyway, so keeping
    DontCare with iscrowd=1 would not achieve real ignore-region behavior
    without patching the eval library. Document this in the paper's limitations.
  - every kept annotation gets iscrowd=0 (required by torchvision's loader,
    which drops annotations where iscrowd != 0)
  - categories list is trimmed to the 4 real classes only, ids kept as the
    original contiguous 0..3 (Person=0, Car=1, Bicycle=2, OtherVehicle=3) so
    num_classes=4 / remap_mscoco_category=False works with zero remapping.

Usage:
    python convert_to_coco.py --src-dir ../dataset/HIT-UAV-src/normal_json/annotations \
                               --out-dir ../dataset/HIT-UAV/annotations
"""

import argparse
import json
from pathlib import Path

DONTCARE_ID = 4
KEPT_CATEGORIES = [
    {"id": 0, "name": "Person", "supercategory": "Person"},
    {"id": 1, "name": "Car", "supercategory": "Vehicle"},
    {"id": 2, "name": "Bicycle", "supercategory": "Vehicle"},
    {"id": 3, "name": "OtherVehicle", "supercategory": "Vehicle"},
]
SPLITS = ["train", "val", "test"]


def convert_split(src_path: Path, out_path: Path) -> dict:
    raw = json.loads(src_path.read_text())

    images = []
    for img in raw["images"]:
        img = dict(img)
        img["file_name"] = img.pop("filename")
        images.append(img)

    dropped_dontcare = 0
    annotations = []
    for ann in raw["annotation"]:
        if ann["category_id"] == DONTCARE_ID:
            dropped_dontcare += 1
            continue
        ann = dict(ann)
        ann["iscrowd"] = 0
        annotations.append(ann)

    out = {
        "info": raw.get("info", {}),
        "licenses": raw.get("licenses", []),
        "images": images,
        "annotations": annotations,
        "categories": KEPT_CATEGORIES,
    }
    out_path.write_text(json.dumps(out))

    return {
        "split": src_path.stem,
        "num_images": len(images),
        "num_annotations": len(annotations),
        "dropped_dontcare": dropped_dontcare,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-dir", default="../dataset/HIT-UAV-src/normal_json/annotations")
    parser.add_argument("--out-dir", default="../dataset/HIT-UAV/annotations")
    args = parser.parse_args()

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reports = []
    for split in SPLITS:
        src = src_dir / f"{split}.json"
        out = out_dir / f"instances_{split}.json"
        report = convert_split(src, out)
        reports.append(report)
        print(f"[{split}] images={report['num_images']} "
              f"annotations={report['num_annotations']} "
              f"dropped_dontcare={report['dropped_dontcare']} -> {out}")

    (out_dir / "conversion_report.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
