"""
Aggregate all HIT-UAV pilot runs under runs/ into one machine-readable table
(outputs/tables/results_val.csv) + a Markdown table you can drop into
outputs/results.md.

For each run it parses log.txt, selects the epoch with the best VALIDATION AP
(test_coco_eval_bbox[0] -- the `test_` prefix is a naming artifact of the
upstream logger; `evaluate()` runs on the VAL loader, so this is legitimate
select-on-val hygiene), and records all 12 COCO metrics at that epoch plus
resource stats. The held-out TEST numbers come from a separate one-time step
(tools/eval_test.py) and live in results_test.csv -- never mixed in here.

Handles in-progress runs (reports best-so-far, marks status). Ignores smoke
tests (resource_metrics.json smoke_test=true).

Usage:
    python collect_results.py                 # print md table + write csv
    python collect_results.py --write-md      # also refresh the auto block in results.md
"""

import argparse
import json
import re
from pathlib import Path

from coco_metrics import COCO_METRIC_NAMES, PRIMARY_METRIC_INDEX

ROOT = Path(__file__).parent.parent
RUNS_DIR = ROOT / "runs"
TABLES_DIR = ROOT / "outputs/tables"
RESULTS_MD = ROOT / "outputs/results.md"
RUN_RE = re.compile(r"rtv4_s_hituav_(?P<strategy>[a-z_]+)_(?P<budget>\d+)pct_seed(?P<seed>\d+)")

AUTO_BEGIN = "<!-- AUTO:VAL_RESULTS:BEGIN -->"
AUTO_END = "<!-- AUTO:VAL_RESULTS:END -->"


def read_val_epochs(log_path: Path) -> list[dict]:
    """Read only the final contiguous attempt from a run's JSONL log.

    The orchestrator can retry a cell and append a fresh epoch-0 sequence to
    the same log.txt. Splitting whenever the epoch counter drops prevents a
    crashed/older attempt from contaminating either best-checkpoint summaries
    or epoch-curve exports.
    """
    if not log_path.exists():
        return []
    epochs = []
    for line in log_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record.get("test_coco_eval_bbox"), list):
            epochs.append(record)

    last_segment_start = 0
    for i in range(1, len(epochs)):
        if epochs[i].get("epoch", 0) <= epochs[i - 1].get("epoch", 0):
            last_segment_start = i
    return epochs[last_segment_start:]


def parse_run(run_dir: Path) -> dict | None:
    m = RUN_RE.fullmatch(run_dir.name)
    if not m:
        return None
    log = run_dir / "log.txt"
    if not log.exists():
        return None

    val_epochs = read_val_epochs(log)
    if not val_epochs:
        return None

    best = max(val_epochs, key=lambda e: e["test_coco_eval_bbox"][PRIMARY_METRIC_INDEX])
    metrics = {name: round(best["test_coco_eval_bbox"][i], 4)
               for i, name in enumerate(COCO_METRIC_NAMES)}

    res = {}
    res_path = run_dir / "resource_metrics.json"
    if res_path.exists():
        res = json.loads(res_path.read_text())
    tp = {}
    tp_path = run_dir / "trainable_parameters.json"
    if tp_path.exists():
        tp = json.loads(tp_path.read_text())

    complete = bool(res) and not res.get("smoke_test", False)
    if res.get("smoke_test"):
        return None  # never report smoke tests

    return {
        "run": run_dir.name,
        "strategy": m.group("strategy"),
        "budget_pct": int(m.group("budget")),
        "seed": int(m.group("seed")),
        "best_epoch": best.get("epoch"),
        "epochs_logged": len(val_epochs),
        "status": "complete" if complete else "in-progress",
        **metrics,
        "trainable_params": tp.get("trainable_parameters"),
        "total_params": tp.get("total_parameters"),
        "trainable_pct": tp.get("trainable_percent"),
        "peak_mem_gb": res.get("peak_reserved_memory_gb"),
        "wall_time_h": res.get("total_wall_time_hours"),
    }


def collect() -> list[dict]:
    rows = []
    for d in sorted(RUNS_DIR.glob("rtv4_s_hituav_*")):
        if d.is_dir():
            row = parse_run(d)
            if row:
                rows.append(row)
    # sort: budget, then strategy order heads<decoder_heads<full, then seed
    order = {"heads": 0, "decoder_heads": 1, "full": 2}
    rows.sort(key=lambda r: (r["budget_pct"], order.get(r["strategy"], 9), r["seed"]))
    return rows


CSV_COLS = ["run", "strategy", "budget_pct", "seed", "status", "best_epoch",
            "epochs_logged", *COCO_METRIC_NAMES, "trainable_params",
            "total_params", "trainable_pct", "peak_mem_gb", "wall_time_h"]


def write_csv(rows: list[dict]):
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out = TABLES_DIR / "results_val.csv"
    lines = [",".join(CSV_COLS)]
    for r in rows:
        lines.append(",".join(str(r.get(c, "")) for c in CSV_COLS))
    out.write_text("\n".join(lines) + "\n")
    return out


def markdown_table(rows: list[dict]) -> str:
    if not rows:
        return "_No runs collected yet._"
    cols = ["strategy", "budget_pct", "seed", "status", "best_epoch",
            "AP", "AP50", "AP75", "AP_small", "AP_medium", "AR100",
            "trainable_pct", "peak_mem_gb", "wall_time_h"]
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for r in rows:
        body.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join([head, sep, *body])


def refresh_results_md(md_table: str):
    if not RESULTS_MD.exists():
        print(f"  (skip --write-md: {RESULTS_MD} not found)")
        return
    text = RESULTS_MD.read_text()
    block = f"{AUTO_BEGIN}\n{md_table}\n{AUTO_END}"
    if AUTO_BEGIN in text and AUTO_END in text:
        text = re.sub(re.escape(AUTO_BEGIN) + r".*?" + re.escape(AUTO_END),
                      block, text, flags=re.DOTALL)
    else:
        text += f"\n\n## Auto-generated val results table\n{block}\n"
    RESULTS_MD.write_text(text)
    print(f"  refreshed auto block in {RESULTS_MD}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-md", action="store_true",
                        help="refresh the AUTO:VAL_RESULTS block in outputs/results.md")
    args = parser.parse_args()

    rows = collect()
    csv_path = write_csv(rows)
    md = markdown_table(rows)
    print(md)
    print(f"\nwrote {csv_path} ({len(rows)} runs)")
    if args.write_md:
        refresh_results_md(md)


if __name__ == "__main__":
    main()
