"""Export HIT-UAV training-subset composition and COCO object-size statistics."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
ANN_DIR = ROOT / "dataset/HIT-UAV/annotations"
OUTPUT_CSV = ROOT / "outputs/tables/subset_annotation_stats.csv"
OUTPUT_MD = ROOT / "outputs/notes/subset_annotation_stats.md"
CATEGORIES = ["Person", "Car", "Bicycle", "OtherVehicle"]
SIZES = ["small", "medium", "large"]


def size_name(area):
    if area < 32**2:
        return "small"
    if area <= 96**2:
        return "medium"
    return "large"


def summarize(path, label, seed=""):
    data = json.loads(path.read_text())
    names = {category["id"]: category["name"] for category in data["categories"]}
    class_counts = {name: 0 for name in CATEGORIES}
    size_counts = {name: 0 for name in SIZES}
    per_class_size = {(category, size): 0 for category in CATEGORIES for size in SIZES}
    for annotation in data["annotations"]:
        category = names[annotation["category_id"]]
        size = size_name(float(annotation["area"]))
        class_counts[category] += 1
        size_counts[size] += 1
        per_class_size[(category, size)] += 1

    total = len(data["annotations"])
    row = {
        "split": label,
        "seed": seed,
        "images": len(data["images"]),
        "annotations": total,
        **class_counts,
        **size_counts,
        "small_pct": round(100 * size_counts["small"] / total, 2),
        "medium_pct": round(100 * size_counts["medium"] / total, 2),
        "large_pct": round(100 * size_counts["large"] / total, 2),
    }
    for category in CATEGORIES:
        for size in SIZES:
            row[f"{category}_{size}"] = per_class_size[(category, size)]
    return row


def markdown(rows):
    lines = [
        "# HIT-UAV training subset composition",
        "",
        "COCO object-size buckets use the standard annotation-area thresholds:",
        "small `< 32²` pixels, medium `32²–96²` pixels inclusive, and large `> 96²` pixels.",
        "Counts are computed from the actual generated COCO annotation files used by training.",
        "",
        "## Image and class counts",
        "",
        "| Split | Images | Annotations | Person | Car | Bicycle | OtherVehicle |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['split']} | {row['images']} | {row['annotations']} | "
            f"{row['Person']} | {row['Car']} | {row['Bicycle']} | {row['OtherVehicle']} |"
        )
    lines += [
        "",
        "## Object-size counts",
        "",
        "| Split | Small | Small % | Medium | Medium % | Large | Large % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['split']} | {row['small']} | {row['small_pct']}% | "
            f"{row['medium']} | {row['medium_pct']}% | {row['large']} | {row['large_pct']}% |"
        )
    lines += [
        "",
        "The three 10% subsets all contain exactly 203 images. Their annotation totals vary",
        "because image sampling is fixed, not instance-count fixed. The rarity-first sampler",
        "retains OtherVehicle at a higher fraction of its full-set count than a naive random",
        "sample would be expected to preserve, while keeping all four classes represented.",
        "",
        "The machine-readable source is `outputs/tables/subset_annotation_stats.csv`; regenerate",
        "with `python data_tools/report_subset_stats.py`.",
    ]
    return "\n".join(lines) + "\n"


def main():
    paths = [("full", "", ANN_DIR / "instances_train.json")]
    paths += [(f"10% seed{seed}", str(seed), ANN_DIR / f"instances_train_10_seed{seed}.json")
              for seed in (0, 1, 2)]
    rows = [summarize(path, label, seed) for label, seed, path in paths]
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with OUTPUT_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    OUTPUT_MD.write_text(markdown(rows))
    print(f"wrote {OUTPUT_CSV}")
    print(f"wrote {OUTPUT_MD}")


if __name__ == "__main__":
    main()
