"""Plot the three 10% validation-AP curves with mean +/- SD across seeds.

Read the reference tables by default. Output:
  outputs/figures/fig_val_ap_vs_epoch_10pct.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

ROOT = Path(__file__).parent.parent
REFERENCE_TABLES = ROOT / "artifacts/tables"
OUTPUT = ROOT / "outputs/figures/fig_val_ap_vs_epoch_10pct.png"
LABELS = {"heads": "Heads", "decoder_heads": "Decoder+Heads", "full": "Full"}
ORDER = ["heads", "decoder_heads", "full"]

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.05,
    rc={"axes.titleweight": "bold", "legend.frameon": False},
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables-dir", type=Path, default=REFERENCE_TABLES,
                        help="directory containing the validation-curve summary CSV")
    args = parser.parse_args()
    summary_csv = args.tables_dir / "results_val_curves_10pct_summary.csv"
    if not summary_csv.exists():
        raise SystemExit(f"Missing {summary_csv}; run collect_val_curves.py for new experiments.")
    frame = pd.read_csv(summary_csv)
    frame["label"] = frame["strategy"].map(LABELS)
    palette = dict(zip(ORDER, sns.color_palette("colorblind", n_colors=len(ORDER))))

    fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
    for strategy in ORDER:
        subset = frame[frame["strategy"].eq(strategy)].sort_values("epoch")
        if subset.empty:
            continue
        color = palette[strategy]
        x = subset["epoch"].to_numpy()
        mean = subset["mean_val_AP"].to_numpy()
        sd = subset["sd_val_AP"].to_numpy()
        ax.plot(x, mean, label=LABELS[strategy], color=color, linewidth=2.2)
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.18, linewidth=0)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation AP @[.50:.95]")
    ax.set_title("Validation AP over training at the 10% annotation budget")
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="both", alpha=0.25)
    ax.legend(title="Fine-tuning strategy")
    sns.despine(ax=ax)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
