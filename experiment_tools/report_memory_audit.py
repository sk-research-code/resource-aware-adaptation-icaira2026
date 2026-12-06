"""Collect existing-run and controlled-profile CUDA memory measurements."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUTPUT = ROOT / "outputs/tables/memory_measurements.csv"
COLUMNS = [
    "measurement", "run", "strategy", "budget", "seed", "epochs",
    "peak_allocated_gb", "peak_reserved_gb",
]


def parse_run(name):
    prefix, strategy, budget_seed = name.split("_", 2)
    # run names are rtv4_s_hituav_<strategy>_<budget>pct_seed<seed>; use regex
    import re
    match = re.fullmatch(r"rtv4_s_hituav_(?P<strategy>[a-z_]+)_(?P<budget>\d+)pct_seed(?P<seed>\d+)", name)
    return match.group("strategy"), int(match.group("budget")), int(match.group("seed"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles-dir", type=Path, default=ROOT / "artifacts/memory_profile",
                        help="directory containing the controlled memory profiles")
    args = parser.parse_args()
    rows = []
    for path in sorted((ROOT / "runs").glob("rtv4_s_hituav_*/resource_metrics.json")):
        name = path.parent.name
        strategy, budget, seed = parse_run(name)
        data = json.loads(path.read_text())
        rows.append({
            "measurement": "72_epoch_campaign",
            "run": name,
            "strategy": strategy,
            "budget": budget,
            "seed": seed,
            "epochs": data.get("num_epochs_recorded"),
            "peak_allocated_gb": data.get("peak_allocated_memory_gb"),
            "peak_reserved_gb": data.get("peak_reserved_memory_gb"),
        })

    for path in sorted(args.profiles_dir.glob("*/resource_metrics.json")):
        data = json.loads(path.read_text())
        rows.append({
            "measurement": "controlled_3_epoch_profile",
            "run": path.parent.name,
            "strategy": data["strategy"],
            "budget": data["label_budget"],
            "seed": data["seed"],
            "epochs": data.get("epochs_requested"),
            "peak_allocated_gb": data.get("peak_allocated_memory_gb"),
            "peak_reserved_gb": data.get("peak_reserved_memory_gb"),
        })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUTPUT}: {len(rows)} rows")


if __name__ == "__main__":
    main()
