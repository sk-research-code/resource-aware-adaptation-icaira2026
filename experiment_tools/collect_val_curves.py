"""
Export validation AP by epoch from the completed RT-DETRv4 run logs.

Outputs:
  outputs/tables/results_val_curves.csv
      run,strategy,budget,seed,epoch,val_AP
      One row per validation epoch for every completed run.
  outputs/tables/results_val_curves_10pct_summary.csv
      strategy,epoch,mean_val_AP,sd_val_AP,n_seeds
      Mean/population-SD across the three 10% seeds, ready for plotting.

Retry-aware: uses collect_results.read_val_epochs(), which keeps only the
final contiguous attempt when a retried run appended a new epoch-0 sequence to
its existing log.txt.

Usage:
    python collect_val_curves.py
"""

import csv
import json
import statistics
from pathlib import Path

from collect_results import RUNS_DIR, RUN_RE, TABLES_DIR, read_val_epochs

RAW_CSV = TABLES_DIR / "results_val_curves.csv"
SUMMARY_CSV = TABLES_DIR / "results_val_curves_10pct_summary.csv"
RAW_COLUMNS = ["run", "strategy", "budget", "seed", "epoch", "val_AP"]
SUMMARY_COLUMNS = ["strategy", "epoch", "mean_val_AP", "sd_val_AP", "n_seeds"]
STRATEGY_ORDER = {"heads": 0, "decoder_heads": 1, "full": 2}


def completed_run_rows():
    rows = []
    for run_dir in sorted(RUNS_DIR.glob("rtv4_s_hituav_*")):
        match = RUN_RE.fullmatch(run_dir.name)
        if not match:
            continue
        metrics_path = run_dir / "resource_metrics.json"
        if not metrics_path.exists():
            continue
        try:
            resource_metrics = json.loads(metrics_path.read_text())
        except json.JSONDecodeError:
            continue
        if not resource_metrics or resource_metrics.get("smoke_test", False):
            continue
        epochs = read_val_epochs(run_dir / "log.txt")
        for record in epochs:
            rows.append({
                "run": run_dir.name,
                "strategy": match.group("strategy"),
                "budget": int(match.group("budget")),
                "seed": int(match.group("seed")),
                "epoch": int(record["epoch"]),
                "val_AP": round(float(record["test_coco_eval_bbox"][0]), 6),
            })
    return sorted(rows, key=lambda row: (
        row["budget"], STRATEGY_ORDER.get(row["strategy"], 9),
        row["seed"], row["epoch"],
    ))


def write_raw(rows):
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with RAW_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_10pct_summary(rows):
    grouped = {}
    for row in rows:
        if row["budget"] != 10:
            continue
        key = (row["strategy"], row["epoch"])
        grouped.setdefault(key, []).append(row["val_AP"])

    summary = []
    for (strategy, epoch), values in sorted(
        grouped.items(), key=lambda item: (STRATEGY_ORDER.get(item[0][0], 9), item[0][1])
    ):
        summary.append({
            "strategy": strategy,
            "epoch": epoch,
            "mean_val_AP": round(statistics.mean(values), 6),
            "sd_val_AP": round(statistics.pstdev(values), 6) if len(values) > 1 else 0.0,
            "n_seeds": len(values),
        })

    with SUMMARY_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary)


def main():
    rows = completed_run_rows()
    write_raw(rows)
    write_10pct_summary(rows)
    run_count = len({row["run"] for row in rows})
    print(f"wrote {RAW_CSV}: {len(rows)} rows from {run_count} runs")
    print(f"wrote {SUMMARY_CSV}: 10% mean/SD summary")


if __name__ == "__main__":
    main()
