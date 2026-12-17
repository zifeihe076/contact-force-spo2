# compare_lit.py
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASELINE = "branch_full"
METRICS = ("MAE", "RMSE")
N_BOOT = 10000
SEED = 2026


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_metrics(path, source):
    d = pd.read_csv(path, float_precision="round_trip")
    cols = ["model", "subject", "MAE", "RMSE"]

    require(set(cols) <= set(d.columns), f"Missing columns: {path}")
    require(d[cols].notna().all().all(), "Missing person metrics")
    require(not d.duplicated(["model", "subject"]).any(),
            "Duplicate model/person metrics")
    require(np.isfinite(d[list(METRICS)]).all().all(),
            "Nonfinite metrics")
    require(d[list(METRICS)].ge(0.).all().all(), "Negative errors")

    d = d.copy()
    d["source"] = source
    return d

def combine_metrics(runs, controls):
    lit = load_metrics(runs/"test_person_metrics.csv", "literature")
    ctrl = load_metrics(
        controls/"seed_averaged_subject_metrics.csv", "control")

    require(not set(lit["model"]) & set(ctrl["model"]),
            "Duplicate model names across studies")

    d = pd.concat([lit, ctrl], ignore_index=True)
    base = d[d["model"].eq(BASELINE)]
    require(not base.empty, "Missing branch_full baseline")

    subjects = sorted(base["subject"].unique())

    for model, g in d.groupby("model"):
        require(set(g["subject"]) == set(subjects),
                f"Unmatched subject support: {model}")

    return d, subjects

def macro_metrics(d):
    result = (
        d.groupby(["model", "source"], as_index=False)
        .agg(
            n_subjects=("subject", "nunique"),
            MAE=("MAE", "mean"),
            RMSE=("RMSE", "mean"),
            MAE_SD=("MAE", "std"),
            RMSE_SD=("RMSE", "std")))

    return result.sort_values("MAE").reset_index(drop=True)


def bootstrap_indices(n):
    require(n >= 2, "Insufficient subjects for bootstrap")
    rng = np.random.default_rng(SEED)
    return rng.integers(0, n, size=(N_BOOT, n))

def paired_bootstrap(d, subjects):
    draws = bootstrap_indices(len(subjects))
    base = d[d["model"].eq(BASELINE)].set_index("subject").loc[subjects]
    rows, gains = [], []

    for model, g in d.groupby("model"):
        if model == BASELINE:
            continue

        g = g.set_index("subject").loc[subjects]

        for metric in METRICS:
            delta = base[metric].to_numpy()-g[metric].to_numpy()
            boot = delta[draws].mean(axis=1)
            lo, hi = np.quantile(boot, [.025, .975])

            rows.append(dict(
                baseline=BASELINE, model=model, metric=metric,
                n_subjects=len(subjects), gain=float(delta.mean()),
                CI95_low=float(lo), CI95_high=float(hi),
                bootstrap_positive_fraction=float(np.mean(boot > 0.)),
                n_improved=int(np.sum(delta > 0.)),
                n_worsened=int(np.sum(delta < 0.)),
                n_tied=int(np.sum(delta == 0.))))

            for subject, value in zip(subjects, delta):
                gains.append(dict(
                    baseline=BASELINE,
                    model=model,
                    subject=subject,
                    metric=metric,
                    baseline_error=float(base.loc[subject, metric]),
                    model_error=float(g.loc[subject, metric]),
                    gain=float(value)))

    return pd.DataFrame(rows), pd.DataFrame(gains)


def save_figure(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out/f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

MODEL_LABELS = {
    "branch_full": "Full",
    "branch_ppg": "PPG Only",
    "SVR_ACDC": "SVR (AC/DC)",
    "kNN_FFT_RMS": "kNN (FFT/RMS)",
    "OLS_FFT_RMS": "OLS (FFT/RMS)",
    "OLS_R_linear": "Linear R",
    "OLS_R_quadratic": "Quadratic R",
}

METRIC_COLORS = {"MAE": "#4477AA", "RMSE": "#EE7733"}


def model_label(name):
    return MODEL_LABELS.get(name, name.replace("_", " ").title())

def plot_metrics(macro, out):
    d = macro.sort_values("MAE").reset_index(drop=True)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(9, max(4, .55*len(d)+1)))

    for metric, offset in (("MAE", -.18), ("RMSE", .18)):
        bars = ax.barh(
            y+offset, d[metric], height=.32,
            color=METRIC_COLORS[metric], label=metric)

        for i, (bar, value) in enumerate(zip(bars, d[metric])):
            if d.loc[i, "model"] == BASELINE:
                bar.set_edgecolor("black")
                bar.set_linewidth(1.8)

            ax.text(value, y[i]+offset, f" {value:.3f}",
                    va="center", fontsize=9)

    ax.set_yticks(y, d["model"].map(model_label))
    ax.invert_yaxis()
    ax.set_xlabel("Person-macro error (SpO₂ percentage points)")
    ax.set_xlim(0., max(d[list(METRICS)].max())*1.18+.01)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, out, "model_comparison")

def plot_bootstrap(bootstrap, out):
    d = bootstrap.copy()

    # Stored gain = Full error - comparator error.
    # Reverse both estimates and confidence interval endpoints.
    d["difference"] = -d["gain"]
    d["lower"] = -d["CI95_high"]
    d["upper"] = -d["CI95_low"]

    order = (d[d["metric"].eq("MAE")]
             .sort_values("difference")["model"].tolist())

    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9, max(4, .55*len(order)+1)))

    for metric, offset in (("MAE", -.18), ("RMSE", .18)):
        g = d[d["metric"].eq(metric)].set_index("model").loc[order]
        color = METRIC_COLORS[metric]

        ax.barh(y+offset, g["difference"], height=.30,
                color=color, alpha=.85, label=metric)
        ax.hlines(y+offset, g["lower"], g["upper"],
                  color="black", linewidth=1.2, zorder=4)
        for col in ("lower", "upper"):
            ax.scatter(g[col], y+offset, marker="|",
                       color="black", s=45, zorder=5)

    ax.axvline(0., color="black", linestyle="--", linewidth=1.)
    ax.set_yticks(y, [model_label(m) for m in order])
    ax.invert_yaxis()
    ax.set_xlabel("Comparator error − Full error (SpO₂ percentage points)")
    ax.set_title("Paired subject bootstrap (95% CI)")

    limit = max(abs(d["lower"]).max(), abs(d["upper"]).max(), .01)
    ax.set_xlim(-1.15*limit, 1.15*limit)

    ax.text(.02, -.16, "Comparator better",
            transform=ax.transAxes, ha="left", fontsize=9)
    ax.text(.98, -.16, "Full better",
            transform=ax.transAxes, ha="right", fontsize=9)

    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, out, "paired_bootstrap")

def main():
    parser = argparse.ArgumentParser()
    for name in ("runs", "controls", "out"):
        parser.add_argument("--"+name, type=Path, required=True)

    args = parser.parse_args()
    out = args.out.resolve()

    require(not out.exists() or not any(out.iterdir()),
            "Output directory must be fresh")
    out.mkdir(parents=True, exist_ok=True)

    inputs = dict(
        literature=args.runs/"test_person_metrics.csv",
        controls=args.controls/"seed_averaged_subject_metrics.csv",
        comparator=Path(__file__).resolve())

    hashes = {k: sha256(p) for k, p in inputs.items()}

    d, subjects = combine_metrics(args.runs, args.controls)
    macro = macro_metrics(d)
    bootstrap, gains = paired_bootstrap(d, subjects)

    tables = dict(
        person_metrics=d,
        macro_metrics=macro,
        paired_bootstrap=bootstrap,
        paired_person_gains=gains)

    for name, table in tables.items():
        table.to_csv(out/f"{name}.csv", index=False)

    plot_metrics(macro, out)
    plot_bootstrap(bootstrap, out)

    require(hashes == {k: sha256(p) for k, p in inputs.items()},
            "Inputs changed during comparison")

    summary = dict(
        status="pass",
        baseline=BASELINE,
        n_models=int(d["model"].nunique()),
        n_subjects=len(subjects),
        bootstrap_repeats=N_BOOT,
        bootstrap_seed=SEED,
        bootstrap_unit="subject",
        shared_bootstrap_draws=True,
        matched_subject_support_verified=True,
        matched_row_support_verified=False,

        aggregation="equal_person_mean",
        gain_definition="baseline_error_minus_model_error",
        confidence_interval="percentile_95",
        model_refitting_performed=False,
        inputs={
            k: dict(path=str(p.resolve()), sha256=hashes[k])
            for k, p in inputs.items()},
        outputs={
            p.name: sha256(p)
            for p in sorted(out.iterdir()) if p.is_file()})

    (out/"summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8")

    print(macro.to_string(index=False))
    print("\nPaired bootstrap:")
    print(bootstrap.to_string(index=False))


if __name__ == "__main__":
    main()
