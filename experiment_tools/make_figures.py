"""
Plot validation AP from the reference CSV or from a new run.

Figures:
  fig_ap_vs_params.png  -- validation AP vs trainable-parameter cost, one
                           mean point per strategy/budget with seed error bars.
  fig_ap_by_strategy.png -- Seaborn grouped bars of validation AP by strategy,
                            with standard-deviation error bars across seeds.

The script reads the reference tables by default and writes to outputs/figures/.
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
FIG_DIR = ROOT / "outputs/figures"

STRATEGY_ORDER = ["heads", "decoder_heads", "full"]
STRATEGY_LABEL = {
    "heads": "Heads",
    "decoder_heads": "Decoder+Heads",
    "full": "Full",
}

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.05,
    rc={
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "legend.frameon": False,
        "figure.dpi": 120,
    },
)


def load_rows(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise SystemExit(f"No results CSV at {csv_path}; run collect_results.py for new experiments.")

    frame = pd.read_csv(csv_path)
    frame = frame[frame["status"].eq("complete")].copy()
    if frame.empty:
        raise SystemExit("No completed runs found in results_val.csv.")

    for column in ("AP", "trainable_params", "peak_mem_gb", "trainable_pct"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["budget_pct"] = pd.to_numeric(frame["budget_pct"], errors="coerce").astype(int)
    frame["strategy_label"] = frame["strategy"].map(STRATEGY_LABEL)
    frame["budget_label"] = frame["budget_pct"].map(lambda x: f"{x}% labels")
    frame["trainable_m"] = frame["trainable_params"] / 1e6
    return frame.dropna(subset=["AP", "trainable_m"])


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    summary = (
        frame.groupby(["budget_pct", "budget_label", "strategy", "strategy_label"],
                      as_index=False)
        .agg(
            AP=("AP", "mean"),
            AP_std=("AP", lambda values: values.std(ddof=0)),
            trainable_m=("trainable_m", "mean"),
        )
    )
    return summary.sort_values(["budget_pct", "trainable_m"])


def save_figure(fig, filename: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / filename
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def fig_ap_vs_params(summary: pd.DataFrame) -> Path:
    budget_order = sorted(summary["budget_label"].unique())
    colors = sns.color_palette("colorblind", n_colors=len(budget_order))
    palette = dict(zip(budget_order, colors))

    fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
    sns.lineplot(
        data=summary,
        x="trainable_m",
        y="AP",
        hue="budget_label",
        hue_order=budget_order,
        palette=palette,
        marker="o",
        markersize=8,
        linewidth=2.2,
        dashes=False,
        errorbar=None,
        ax=ax,
    )

    # Add explicit seed-variation whiskers without making Seaborn infer the
    # error bars from repeated x values on the connecting line.
    for _, row in summary.iterrows():
        ax.errorbar(
            row["trainable_m"],
            row["AP"],
            yerr=row["AP_std"],
            fmt="none",
            ecolor=palette[row["budget_label"]],
            elinewidth=1.3,
            capsize=4,
            alpha=0.9,
        )
        ax.annotate(
            row["strategy_label"],
            (row["trainable_m"], row["AP"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            color="#333333",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters (millions, log scale)")
    ax.set_ylabel("Validation AP @[.50:.95]")
    ax.set_title("Accuracy vs. fine-tuning cost")
    ax.set_ylim(bottom=0)
    ax.grid(True, which="both", alpha=0.25)
    sns.despine(ax=ax)
    return save_figure(fig, "fig_ap_vs_params.png")


def fig_ap_by_strategy(frame: pd.DataFrame) -> Path:
    budget_order = sorted(frame["budget_label"].unique(), key=lambda x: int(x.split("%", 1)[0]))
    palette = dict(zip(budget_order, sns.color_palette("colorblind", n_colors=len(budget_order))))

    fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
    sns.barplot(
        data=frame,
        x="strategy_label",
        y="AP",
        hue="budget_label",
        order=[STRATEGY_LABEL[s] for s in STRATEGY_ORDER],
        hue_order=budget_order,
        palette=palette,
        estimator="mean",
        errorbar="sd",
        capsize=0.08,
        err_kws={"linewidth": 1.2, "color": "#333333"},
        edgecolor="white",
        linewidth=0.8,
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Validation AP @[.50:.95]")
    ax.set_title("Validation AP by fine-tuning strategy")
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", alpha=0.25)
    sns.despine(ax=ax)
    return save_figure(fig, "fig_ap_by_strategy.png")


def main():
    parser = argparse.ArgumentParser(description="Plot validation AP from saved results.")
    parser.add_argument("--tables-dir", type=Path, default=REFERENCE_TABLES,
                        help="directory containing results_val.csv")
    args = parser.parse_args()
    frame = load_rows(args.tables_dir / "results_val.csv")
    summary = summarize(frame)
    for output in (fig_ap_vs_params(summary), fig_ap_by_strategy(frame)):
        print(f"wrote {output}")


if __name__ == "__main__":
    main()
