# Chrome-authored stage summaries and scientific figures.
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
SEEDS = (2026, 2027, 2028)
MODELS = ("branch_full", "branch_r_only", "branch_no_force")
LABELS = dict(zip(MODELS, ("Full", "R-only", "No force")))
PROBES = ("zero_correction", "train_mean_correction", "force_neutral")
N_SUBJECTS, N_BOOT, BOOT_SEED, ATOL = 27, 10000, 2026, 1e-5
KEYS = ["model", "seed", "Fold", "subject"]
STAGES = {"raw_R_physics": "zero_correction_spo2_phys", "corrected_physics": "spo2_phys", "final": "y"}
for p in PROBES:
    STAGES.update({f"{p}_physics": f"{p}_spo2_phys", f"{p}_final": f"{p}_y"})
SD_COLS = dict(R_SD="r_raw", Rc_SD="r_corr", y_true_SD="y_true", spo2_phys_SD="spo2_phys", delta_SD="delta", y_SD="y")
STATS = [*SD_COLS, "dRc_dR_median", "dRc_dR_mean_abs", "dRc_dR_negative_fraction"]
PAIRS = {
    "force_effect_physics": ("force_neutral_physics", "corrected_physics"),
    "force_effect_final": ("force_neutral_final", "final"),
    "residual_gain": ("corrected_physics", "final"),
    **{f"{p}_residual_gain": (f"{p}_physics", f"{p}_final") for p in PROBES}}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_input(path):
    d = pd.read_csv(path, float_precision="round_trip")
    required = set(KEYS + ["row_id", "split", "force", "alpha", "beta", "dRc_dR"] + list(SD_COLS.values()) + list(STAGES.values()))
    require(required <= set(d), f"Missing columns: {required - set(d)}")
    require(not d.empty and not d[list(required)].isna().any().any(), "Invalid input")
    require(d.split.eq("test").all(), "Expected test rows only")
    require(set(d.model) == set(MODELS) and set(d.seed) == set(SEEDS), "Run coverage")
    require(not d.duplicated(["model", "seed", "row_id"]).any(), "Duplicate rows")
    require(np.isfinite(d[sorted(required - {"model", "split"})].to_numpy(float)).all(), "Nonfinite input")
    for k in ("seed", "Fold", "subject", "row_id"):
        require(d[k].mod(1).eq(0).all(), f"Noninteger {k}")
    require(d.row_id.ge(0).all() and d.alpha.gt(0).all(), "Invalid IDs or alpha")
    canonical = None
    for _, g in d.groupby(["model", "seed"]):
        require(g.subject.nunique() == 27 and set(g.Fold) == set(range(1, 28)), "Coverage")
        require(g.groupby("Fold").subject.nunique().eq(1).all(), "Fold mapping")
        require(g.groupby("subject").Fold.nunique().eq(1).all(), "Subject mapping")
        x = g[["Fold", "subject", "row_id", "y_true", "r_raw", "force"]]
        x = x.sort_values("row_id").reset_index(drop=True)
        if canonical is None:
            canonical = x
        else:
            pd.testing.assert_frame_equal(x, canonical, check_exact=True)
    require(len(d) == 9 * len(canonical), "Incomplete run coverage")
    np.testing.assert_array_equal(canonical.row_id, np.arange(len(canonical)))
    require(d.groupby(KEYS)[["alpha", "beta"]].nunique().eq(1).all().all(), "Parameters vary")
    for r, p in (("r_corr", "spo2_phys"), ("r_raw", "zero_correction_spo2_phys")):
        expected = 85 + 15 * expit(-(d.alpha * d[r] + d.beta))
        np.testing.assert_allclose(expected, d[p], atol=ATOL, rtol=0, err_msg=p)
    for col in set(STAGES.values()):
        require(d[col].between(85 - ATOL, 100 + ATOL).all(), f"Invalid bounds: {col}")
    return d

def subject_metrics(d):
    errors, stats = [], []
    for identity, g in d.groupby(KEYS, sort=True):
        base = dict(zip(KEYS, identity), n_rows=len(g))
        require(len(g) >= 2, "Insufficient rows for sample SD")
        for stage, col in STAGES.items():
            e = g[col].to_numpy(float) - g.y_true.to_numpy(float)
            errors.append(dict(base, stage=stage, MAE=np.abs(e).mean(), RMSE=np.sqrt(np.mean(e ** 2)), bias=e.mean()))
        v = g.dRc_dR.to_numpy(float)
        stats.append(dict(base, **{k: g[c].std(ddof=1) for k, c in SD_COLS.items()},
                          dRc_dR_median=np.median(v), dRc_dR_mean_abs=np.abs(v).mean(), dRc_dR_negative_fraction=np.mean(v < 0)))
    return pd.DataFrame(errors), pd.DataFrame(stats)

def average_seeds(d, metrics, stage=False):
    keys = ["model", "subject"] + (["stage"] if stage else [])
    for _, g in d.groupby(keys):
        require(tuple(sorted(g.seed)) == SEEDS, "Incomplete seeds")
        require(g.Fold.nunique() == g.n_rows.nunique() == 1, "Split mismatch")
    return d.groupby(keys, as_index=False).agg(Fold=("Fold", "first"), n_rows=("n_rows", "first"),
        n_seeds=("seed", "nunique"), **{k: (k, "mean") for k in metrics})

def macro(d, metrics, stage=False):
    keys = ["model"] + (["stage"] if stage else [])
    rows = []
    for identity, g in d.groupby(keys):
        identity = identity if isinstance(identity, tuple) else (identity,)
        require(len(g) == g.subject.nunique() == N_SUBJECTS, "Subject coverage")
        row = dict(zip(keys, identity), n_subjects=N_SUBJECTS, n_seeds=3)
        for k in metrics:
            row.update({k: g[k].mean(), f"{k}_between_subject_SD": g[k].std(ddof=1), f"{k}_between_subject_median": g[k].median()})
        rows.append(row)
    return pd.DataFrame(rows)

def paired_bootstrap(d):
    rng = np.random.default_rng(BOOT_SEED)
    indices = rng.integers(0, N_SUBJECTS, size=(N_BOOT, N_SUBJECTS))
    intervals, persons = [], []
    for model in MODELS:
        g = d.loc[d.model.eq(model)]
        for name, (baseline, candidate) in PAIRS.items():
            a = g.loc[g.stage.eq(baseline)].sort_values("subject")
            b = g.loc[g.stage.eq(candidate)].sort_values("subject")
            require(len(a) == len(b) == N_SUBJECTS, "Incomplete pair")
            np.testing.assert_array_equal(a[["subject", "Fold", "n_rows"]], b[["subject", "Fold", "n_rows"]])
            for metric in ("MAE", "RMSE"):
                av, bv = a[metric].to_numpy(float), b[metric].to_numpy(float)
                gain = av - bv
                lo, hi = np.quantile(gain[indices].mean(axis=1), [.025, .975])
                base = dict(model=model, comparison=name, metric=metric, baseline=baseline, candidate=candidate)
                intervals.append(dict(base, baseline_mean=av.mean(), candidate_mean=bv.mean(),
                    mean_gain=gain.mean(), median_gain=np.median(gain), ci_low=lo, ci_high=hi,
                    n_subjects=27, n_bootstrap=N_BOOT, bootstrap_seed=BOOT_SEED, n_improved=int((gain > 0).sum()),
                    n_unchanged=int((gain == 0).sum()), n_worsened=int((gain < 0).sum()), ci_excludes_zero=bool(lo > 0 or hi < 0)))
                persons.extend(dict(base, subject=int(s), baseline_value=x, candidate_value=y, gain=z)
                               for s, x, y, z in zip(a.subject, av, bv, gain))
    return pd.DataFrame(intervals), pd.DataFrame(persons)

def save_plot(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_stages(d, out):
    fig, ax = plt.subplots(figsize=(12, 6))
    x, w = np.arange(len(STAGES)), .25
    for i, model in enumerate(MODELS):
        g = d.loc[d.model.eq(model)].set_index("stage").loc[list(STAGES)]
        ax.bar(x + (i - 1) * w, g.MAE, w, label=LABELS[model])
    ax.set_xticks(x, [s.replace("_", " ") for s in STAGES], rotation=35, ha="right")
    ax.set(ylabel="Macro MAE (percentage points)", title="Prediction-stage comparison")
    ax.legend()
    save_plot(fig, out, "stage_MAE")

def plot_spread(d, out):
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(3)
    g = d.set_index("model").loc[list(MODELS)]
    ax.bar(x - .18, g.R_SD, .36, label="Raw R")
    ax.bar(x + .18, g.Rc_SD, .36, label="Corrected R")
    ax.set_xticks(x, [LABELS[m] for m in MODELS])
    ax.set(ylabel="Mean within-person SD", title="Raw and corrected R variability")
    ax.legend()
    save_plot(fig, out, "R_Rc_spread")

def plot_force_ci(d, out):
    for metric in ("MAE", "RMSE"):
        g = d.loc[d.metric.eq(metric) & d.comparison.str.startswith("force_effect")]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, model in enumerate(MODELS):
            for j, stage in enumerate(("physics", "final")):
                r = g.loc[g.model.eq(model) & g.comparison.eq(f"force_effect_{stage}")].iloc[0]
                y = i * 3 + j
                ax.hlines(y, r.ci_low, r.ci_high, color=f"C{j}", linewidth=2)
                ax.plot(r.mean_gain, y, "o", color=f"C{j}", label=stage.title() if i == 0 else None)
        ax.axvline(0, color="gray", linestyle="--")
        ax.set_yticks([0.5, 3.5, 6.5], [LABELS[m] for m in MODELS])
        ax.invert_yaxis()
        ax.set(xlabel=f"{metric} gain (percentage points)", title="Force effect: paired 95% bootstrap CIs")
        ax.legend()
        save_plot(fig, out, f"force_effect_CI_{metric}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    require(not a.out.exists(), "Output directory must be fresh")
    digest = sha256(a.input)
    d = load_input(a.input)
    e, s = subject_metrics(d)
    metrics = ["MAE", "RMSE", "bias"]
    ea, sa = average_seeds(e, metrics, True), average_seeds(s, STATS)
    em, sm = macro(ea, metrics, True), macro(sa, STATS)
    ci, gains = paired_bootstrap(ea)
    require((len(e), len(s), len(ea), len(sa), len(em), len(sm)) == (2187, 243, 729, 81, 27, 3), "Report coverage")
    require(len(ci) == 36 and len(gains) == 972, "Bootstrap coverage")
    require(ci.ci_low.le(ci.ci_high).all(), "Invalid CI")
    require(ci[["n_improved", "n_unchanged", "n_worsened"]].sum(axis=1).eq(27).all(), "Counts")
    require(sha256(a.input) == digest, "Input changed")
    a.out.mkdir(parents=True)
    tables = dict(subject_metrics=e, seed_averaged_subject_metrics=ea, macro_metrics=em,
        subject_r_statistics=s, seed_averaged_subject_r_statistics=sa, macro_r_statistics=sm,
        paired_bootstrap=ci, paired_subject_gains=gains)
    for k in ("MAE", "RMSE"):
        tables[f"macro_{k}"] = em.pivot(index="stage", columns="model", values=k).reindex(index=list(STAGES), columns=list(MODELS)).reset_index()
    for name, table in tables.items():
        require(np.isfinite(table.select_dtypes(include=[np.number])).all().all(), name)
        table.to_csv(a.out / f"{name}.csv", index=False, float_format="%.17g")
    plot_stages(em, a.out)
    plot_spread(sm, a.out)
    plot_force_ci(ci, a.out)
    summary = dict(status="pass", models=list(MODELS), seeds=list(SEEDS), n_subjects=27,
        n_rows=len(d), n_checkpoints=243, stages=STAGES, physics="85+15*sigmoid(-(alpha*R+beta))",
        raw_R_source="zero_correction_spo2_phys", physics_verified=True, physics_atol=ATOL,
        aggregation="person_seed_metrics_then_seed_mean_then_person_mean", SD_ddof=1,
        derivative_negative_fraction="mean(dRc_dR<0)", bootstrap_draws=N_BOOT, bootstrap_seed=BOOT_SEED,
        confidence_level=.95, bootstrap_unit="paired_person", bootstrap_method="percentile", comparisons=PAIRS,
        gain="baseline_minus_candidate", conditional_on_three_seeds=True, multiplicity_adjustment=False,
        screening=False, extra_clipping=False, retraining=False)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    require(sha256(a.input) == digest, "Input changed")
    manifest = dict(input=dict(path=str(a.input.resolve()), sha256=digest),
        outputs={f.name: sha256(f) for f in sorted(a.out.iterdir()) if f.is_file()})
    (a.out / "hashes.json").write_text(json.dumps(manifest, indent=2))
    print(em[["model", "stage", "MAE", "RMSE"]].round(6).to_string(index=False))
    print(ci[["model", "comparison", "metric", "mean_gain", "ci_low", "ci_high"]].round(6).to_string(index=False))

if __name__ == "__main__":
    main()
