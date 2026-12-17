# plot_recent.py
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {
    "branch_full": "Full",
    "branch_no_force": "No-force",
    "FCN": "FCN",
    "DCT": "DCT",
    "GPR_2023": "GPR",
}
BLUE, ORANGE = "#4477AA", "#EE7733"


def require(condition, message):
    if not condition:
        raise ValueError(message)

def load_metrics(path):
    d = pd.read_csv(path, float_precision="round_trip")
    require({"model", "MAE", "RMSE"} <= set(d.columns),
            "Missing metric columns")

    d = d[d["model"].isin(LABELS)].copy()
    require(d["model"].is_unique, "Duplicate model rows")
    require(set(d["model"]) == set(LABELS), "Missing required models")

    d = d.set_index("model").loc[list(LABELS)].reset_index()
    d["label"] = d["model"].map(LABELS)

    values = d[["MAE", "RMSE"]].to_numpy(float)
    require(np.isfinite(values).all(), "Nonfinite metrics")
    require((values >= 0).all(), "Negative errors")
    require((d["MAE"] > 0).all(), "Undefined percentage reduction")

    full = d.loc[d["model"].eq("branch_full"), "MAE"].item()
    d["MAE_reduction_pct"] = 100.*(d["MAE"]-full)/d["MAE"]

    return d

def plot_errors(ax, d):
    x = np.arange(len(d))

    for metric, color, offset in (
            ("MAE", BLUE, -.18), ("RMSE", ORANGE, .18)):
        bars = ax.bar(x+offset, d[metric], width=.34,
                      color=color, label=metric)

        bars[0].set_edgecolor("black")
        bars[0].set_linewidth(1.6)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)

    ax.set_xticks(x, d["label"])
    ax.set_ylabel("Error (SpO$_2$ percentage points)")
    ax.set_title("(a) Person-macro prediction errors")
    ax.set_ylim(0, d[["MAE", "RMSE"]].to_numpy().max()*1.25)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

def plot_reduction(ax, d):
    g = d[d["model"].ne("branch_full")]
    x = np.arange(len(g))
    values = g["MAE_reduction_pct"].to_numpy()

    bars = ax.bar(x, values, width=.55, color=BLUE)
    ax.bar_label(bars, labels=[f"{v:+.1f}%" for v in values],
                 padding=4, fontsize=10)

    margin = max(np.max(np.abs(values))*.18, 2.)
    ax.set_ylim(min(0., values.min())-margin,
                max(0., values.max())+margin)

    ax.axhline(0., color="black", linewidth=.9)
    ax.set_xticks(x, g["label"])
    ax.set_ylabel("MAE reduction (%)")
    ax.set_title("(b) Full MAE reduction vs. comparators")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

def plot(d, out):
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4.5),
        gridspec_kw={"width_ratios": [1.3, 1.]},
        constrained_layout=True)

    plot_errors(axes[0], d)
    plot_reduction(axes[1], d)

    for ext in ("png", "pdf"):
        fig.savefig(out/f"recent_comparison.{ext}",
                    dpi=300, bbox_inches="tight")

    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    d = load_metrics(args.csv)
    args.out.mkdir(parents=True, exist_ok=True)
    plot(d, args.out)

    columns = ["model", "label", "MAE", "RMSE", "MAE_reduction_pct"]
    d[columns].to_csv(args.out/"plot_metrics.csv", index=False)

    print(d[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
