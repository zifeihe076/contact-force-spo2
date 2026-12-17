# compare_routes.py
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = (2026, 2027, 2028)
MODELS = ("branch_full", "branch_r_only", "branch_no_force")
METRICS = ("MAE", "RMSE")
KEYS = ["seed", "Fold", "subject", "row_id"]
N_SUBJECTS = 27
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 2026
COLORS = {"MAE": "#1f77b4", "RMSE": "#ff7f0e"}
LABELS = {"branch_full": "Full model", "branch_r_only": "R-only routing", "branch_no_force": "No force"}
SOURCE_MODELS = {"branch_full": "branch_full", "branch_r_only": "branch_full", "branch_no_force": "branch_no_force"}
COMPARISONS = (("branch_full", "branch_r_only"), ("branch_no_force", "branch_full"), ("branch_no_force", "branch_r_only"))
HATCHES = ("", "//", "xx")
MARKERS = ("o", "s", "^")
LINESTYLES = ("-", "--", ":")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prediction_path(args, model, seed):
    if model == "branch_r_only":
        return args.r_only / "runs" / f"seed_{seed}" / "predictions.csv"
    mode = "full" if model == "branch_full" else "ppg"
    return args.controls / "runs" / "wf" / mode / f"seed_{seed}" / "predictions.csv"


def load_reference(path):
    with np.load(path, allow_pickle=False) as f:
        required = {"Sub", "SpO2_mean", "contact_force_mean", "phys_feat_segments"}
        require(required.issubset(f.files), "Missing NPZ arrays")
        subject = f["Sub"].reshape(-1)
        y = f["SpO2_mean"].reshape(-1).astype(np.float32)
        F = f["contact_force_mean"].reshape(-1).astype(np.float32)
        X = f["phys_feat_segments"].astype(np.float32)
    n = len(subject)
    require(n > 0, "Empty reference")
    require(X.shape == (n, 5), "Invalid reference feature shape")
    require(len(y) == len(F) == n, "Reference row count mismatch")
    require(all(np.isfinite(v).all() for v in (subject, y, F, X)), "Nonfinite reference data")
    require(len(np.unique(subject)) == N_SUBJECTS, "Expected exactly 27 reference subjects")
    return pd.DataFrame({"row_id": np.arange(n, dtype=np.int64), "subject": subject, "y": y, "F": F, "R": X[:, 4]})


def load_predictions(path, model, seed):
    df = pd.read_csv(path, float_precision="round_trip")
    require("force" in df.columns, f"Missing force column: {path}")
    require("F" not in df.columns, f"Ambiguous force columns: {path}")
    df = df.rename(columns={"force": "F"})
    required = set(KEYS) | {"model", "split", "y", "y_hat", "F", "R"}
    require(required.issubset(df.columns), f"Missing columns: {path}")
    require(not df.split.isna().any(), f"Missing split: {path}")
    require(df.split.isin(["train", "test"]).all(), f"Unexpected split: {path}")
    df = df.loc[df.split.eq("test")].copy()
    require(not df.empty, f"No test predictions: {path}")
    require(not df[list(required)].isna().any().any(), f"Missing test values: {path}")
    require(df.seed.eq(seed).all(), f"Seed mismatch: {path}")
    require(df.split.eq("test").all(), f"Non-test rows: {path}")
    require(not df.row_id.duplicated().any(), f"Duplicate test row IDs: {path}")
    require(not df.duplicated(KEYS).any(), f"Duplicate test identities: {path}")
    numeric = KEYS + ["y", "y_hat", "F", "R"]
    require(np.isfinite(df[numeric].to_numpy(dtype=np.float64)).all(), f"Nonfinite test values: {path}")
    require(df.y_hat.between(85., 100.).all(), f"WF prediction outside [85, 100]: {path}")
    for key in ("row_id", "Fold"):
        values = df[key].to_numpy(dtype=np.float64)
        require((values == np.floor(values)).all(), f"Noninteger {key}: {path}")
        df[key] = values.astype(np.int64)
    require(df.row_id.ge(0).all(), f"Negative row IDs: {path}")
    require(df.model.eq(SOURCE_MODELS[model]).all(), f"Unexpected source model ID: {path}")
    df["source_model"] = df["model"].copy()
    df["model"] = model
    df["source_file"] = str(path.resolve())
    df["error"] = df.y_hat.astype(np.float64) - df.y.astype(np.float64)
    return df.sort_values(KEYS).reset_index(drop=True)


def verify_reference(df, reference):
    ids = df.row_id.to_numpy(dtype=np.int64)
    np.testing.assert_array_equal(np.sort(ids), reference.row_id.to_numpy(), err_msg="Incomplete or invalid reference row IDs")
    expected = reference.iloc[ids].reset_index(drop=True)
    np.testing.assert_array_equal(df.subject.to_numpy(), expected.subject.to_numpy(), err_msg="Subject mismatch")
    for key in ("y", "F", "R"):
        np.testing.assert_array_equal(df[key].to_numpy(dtype=np.float32), expected[key].to_numpy(dtype=np.float32), err_msg=f"NPZ mismatch: {key}")
    require(df.split.eq("test").all(), "Unexpected split")
    require(np.isfinite(df.y_hat).all(), "Nonfinite predictions")
    require(df.y_hat.between(85., 100.).all(), "Invalid prediction range")
    require(reference.subject.nunique() == N_SUBJECTS, "Expected exactly 27 reference subjects")
    require(df.subject.nunique() == N_SUBJECTS, "Expected exactly 27 test subjects")
    require(df.Fold.nunique() == N_SUBJECTS, "Expected exactly 27 LOSO folds")
    np.testing.assert_array_equal(np.sort(df.subject.unique()), np.sort(reference.subject.unique()), err_msg="Reference subject coverage mismatch")
    require(df.groupby("Fold").subject.nunique().eq(1).all(), "Multiple held-out subjects in one fold")
    require(df.groupby("subject").Fold.nunique().eq(1).all(), "Subject assigned to multiple test folds")


def load_all(args, reference):
    frames, hashes = [], {}
    canonical = None
    for seed in SEEDS:
        for model in MODELS:
            path = prediction_path(args, model, seed)
            digest = sha256(path)
            df = load_predictions(path, model, seed)
            verify_reference(df, reference)
            identity = df[["Fold", "subject", "row_id", "split"]].copy()
            if canonical is None:
                canonical = identity
            else:
                pd.testing.assert_frame_equal(identity, canonical, check_dtype=False, obj=f"Test alignment: {model}, seed {seed}")
            require(sha256(path) == digest, f"Input changed: {path}")
            hashes[f"{model}/seed_{seed}"] = {"path": str(path.resolve()), "sha256": digest}
            frames.append(df)
            print(f"Verified {model}, seed {seed}: {len(df):,} test rows, {df.subject.nunique()} subjects", flush=True)
    predictions = pd.concat(frames, ignore_index=True)
    expected = len(reference) * len(SEEDS) * len(MODELS)
    require(len(predictions) == expected, "Incomplete test coverage")
    require(not predictions.duplicated(["model", *KEYS]).any(), "Duplicate combined predictions")
    require(predictions.split.eq("test").all(), "Combined table contains non-test rows")
    return predictions, hashes


def subject_metrics(predictions):
    rows = []
    for (model, seed, fold, subject), g in predictions.groupby(["model", "seed", "Fold", "subject"], sort=True):
        e = g.error.to_numpy(dtype=np.float64)
        require(len(e) > 0, "Empty subject predictions")
        require(np.isfinite(e).all(), "Nonfinite errors")
        rows.append(dict(model=model, seed=int(seed), Fold=int(fold), subject=subject, n_rows=len(e),
            MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt(np.mean(e ** 2))), bias=float(e.mean())))
    result = pd.DataFrame(rows)
    require(not result.duplicated(["model", "seed", "subject"]).any(), "Duplicate per-seed subject metrics")
    return result


def average_seeds(persons):
    groups = persons.groupby(["model", "subject"], sort=True)
    for _, g in groups:
        require(tuple(sorted(g.seed)) == SEEDS, "Incomplete or duplicate seed coverage")
        require(g.n_rows.nunique() == 1, "Subject row count changed across seeds")
        require(g.Fold.nunique() == 1, "Subject fold changed across seeds")
    result = groups.agg(Fold=("Fold", "first"), n_rows=("n_rows", "first"), n_seeds=("seed", "nunique"),
        MAE=("MAE", "mean"), RMSE=("RMSE", "mean"), bias=("bias", "mean")).reset_index()
    require(result.n_seeds.eq(len(SEEDS)).all(), "Incomplete seed averaging")
    require(not result.duplicated(["model", "subject"]).any(), "Duplicate seed-averaged subject metrics")
    return result


def macro_metrics(persons):
    rows, canonical = [], None
    for model in MODELS:
        g = persons.loc[persons.model.eq(model)].sort_values("subject")
        subjects = g.subject.to_numpy()
        require(len(g) == N_SUBJECTS, f"Expected 27 subjects: {model}")
        require(g.subject.nunique() == N_SUBJECTS, f"Duplicate subjects: {model}")
        if canonical is None:
            canonical = subjects
        else:
            np.testing.assert_array_equal(subjects, canonical, err_msg=f"Macro subject mismatch: {model}")
        row = dict(model=model, n_subjects=len(g), n_seeds=len(SEEDS))
        for metric in (*METRICS, "bias"):
            x = g[metric].to_numpy(dtype=np.float64)
            require(np.isfinite(x).all(), f"Nonfinite macro input: {model}/{metric}")
            row[metric] = float(x.mean())
            row[f"{metric}_SD"] = float(x.std(ddof=1))
            row[f"{metric}_median"] = float(np.median(x))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_bootstrap(gains):
    gains = np.asarray(gains, dtype=np.float64)
    require(gains.shape == (N_SUBJECTS,), "Expected exactly 27 paired gains")
    require(np.isfinite(gains).all(), "Nonfinite paired gains")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, N_SUBJECTS, size=(N_BOOTSTRAP, N_SUBJECTS))
    estimates = gains[indices].mean(axis=1)
    lo, hi = np.quantile(estimates, [.025, .975])
    return dict(mean_gain=float(gains.mean()), median_gain=float(np.median(gains)), gain_SD=float(gains.std(ddof=1)),
        ci_lower=float(lo), ci_upper=float(hi), n_subjects=N_SUBJECTS, n_bootstrap=N_BOOTSTRAP,
        bootstrap_seed=BOOTSTRAP_SEED, confidence_level=.95, n_improved=int((gains > 0).sum()),
        n_unchanged=int((gains == 0).sum()), n_worsened=int((gains < 0).sum()),
        improvement_fraction=float((gains > 0).mean()), ci_excludes_zero=bool(lo > 0 or hi < 0))


def compare_pairs(persons):
    intervals, subject_gains = [], []
    require(not persons.duplicated(["model", "subject"]).any(), "Duplicate seed-averaged subject metrics")
    for baseline, candidate in COMPARISONS:
        a = persons.loc[persons.model.eq(baseline)].sort_values("subject")
        b = persons.loc[persons.model.eq(candidate)].sort_values("subject")
        require(len(a) == len(b) == N_SUBJECTS, f"Expected 27 matched subjects: {baseline}/{candidate}")
        require(a.subject.nunique() == N_SUBJECTS, "Duplicate baseline subjects")
        require(b.subject.nunique() == N_SUBJECTS, "Duplicate candidate subjects")
        for key in ("subject", "Fold", "n_rows", "n_seeds"):
            np.testing.assert_array_equal(a[key].to_numpy(), b[key].to_numpy(), err_msg=f"Pairing mismatch: {key}")
        require(a.n_seeds.eq(len(SEEDS)).all(), "Incomplete paired seed coverage")
        comparison = f"{baseline}_vs_{candidate}"
        for metric in METRICS:
            x, y = a[metric].to_numpy(dtype=np.float64), b[metric].to_numpy(dtype=np.float64)
            require(np.isfinite(x).all() and np.isfinite(y).all(), "Nonfinite paired metrics")
            require((x >= 0).all() and (y >= 0).all(), "Negative MAE/RMSE")
            gains = x - y
            intervals.append(dict(comparison=comparison, baseline=baseline, candidate=candidate, metric=metric,
                baseline_mean=float(x.mean()), candidate_mean=float(y.mean()),
                relative_improvement_pct=float(100 * gains.mean() / x.mean()) if x.mean() > 0 else None,
                **paired_bootstrap(gains)))
            subject_gains.append(pd.DataFrame({"comparison": comparison, "baseline": baseline, "candidate": candidate,
                "metric": metric, "subject": a.subject.to_numpy(), "Fold": a.Fold.to_numpy(),
                "n_rows": a.n_rows.to_numpy(), "n_seeds": a.n_seeds.to_numpy(),
                "baseline_error": x, "candidate_error": y, "gain": gains}))
    return pd.DataFrame(intervals), pd.concat(subject_gains, ignore_index=True)


def validate_reports(reference, predictions, persons, averaged, macro, intervals, gains):
    n = int(reference.subject.nunique())
    require(n == N_SUBJECTS, "Expected exactly 27 reference subjects")
    require(len(predictions) == len(reference) * 9, "Incomplete prediction coverage")
    require(len(persons) == 243, "Expected 243 model-seed-subject rows")
    require(len(averaged) == 81, "Expected 81 seed-averaged subject rows")
    require(len(macro) == 3, "Expected three macro model rows")
    require(len(intervals) == 6, "Expected six paired confidence intervals")
    require(len(gains) == 162, "Expected 162 paired subject gains")
    require(intervals.n_subjects.eq(N_SUBJECTS).all(), "Incomplete paired bootstrap coverage")
    require(intervals.n_bootstrap.eq(N_BOOTSTRAP).all(), "Incorrect bootstrap draw count")
    require(intervals.bootstrap_seed.eq(BOOTSTRAP_SEED).all(), "Incorrect bootstrap seed")
    require(macro.n_subjects.eq(N_SUBJECTS).all(), "Incomplete macro subject coverage")
    require(not gains.duplicated(["comparison", "metric", "subject"]).any(), "Duplicate paired subject gains")
    for row in intervals.itertuples(index=False):
        require(row.ci_lower <= row.ci_upper, "Invalid confidence interval")
        require(row.n_improved + row.n_unchanged + row.n_worsened == N_SUBJECTS, "Incorrect paired gain counts")
        selected = gains.loc[gains.comparison.eq(row.comparison) & gains.metric.eq(row.metric)]
        require(len(selected) == N_SUBJECTS, "Incomplete comparison-specific gains")
        np.testing.assert_allclose(selected.gain, selected.baseline_error - selected.candidate_error, atol=0, rtol=0)
        np.testing.assert_allclose(row.mean_gain, row.baseline_mean - row.candidate_mean, atol=1e-12, rtol=0)


def save_figure(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def comparison_label(baseline, candidate):
    return f"{LABELS[baseline]} − {LABELS[candidate]}"


def plot_macro(macro, metric, out):
    g = macro.set_index("model").loc[list(MODELS)]
    x = np.arange(len(g))
    values = g[metric].to_numpy(dtype=np.float64)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars = ax.bar(x, values, width=.58, color=COLORS[metric], edgecolor="black", linewidth=.6)
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in MODELS])
    ax.set_ylabel(f"Subject-averaged {metric} (percentage points)")
    ax.set_title(f"WF force-routing ablation: {metric}")
    ax.set_ylim(0, max(values.max() * 1.2, 1e-8))
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    save_figure(fig, out, f"macro_{metric}")


def plot_intervals(intervals, metric, out):
    g = intervals.loc[intervals.metric.eq(metric)].reset_index(drop=True)
    require(len(g) == len(COMPARISONS), "Incomplete confidence interval plot")
    y = np.arange(len(g))
    color = COLORS[metric]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hlines(y, g.ci_lower, g.ci_upper, color=color, linewidth=2)
    ax.scatter(g.mean_gain, y, color=color, s=45, zorder=3)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([comparison_label(row.baseline, row.candidate) for row in g.itertuples(index=False)])
    ax.invert_yaxis()
    ax.set_xlabel(f"{metric} gain (percentage points)")
    ax.set_title(f"{metric} paired-person gains with 95% bootstrap CIs")
    ax.grid(axis="x", alpha=.25)
    save_figure(fig, out, f"paired_ci_{metric}")


def plot_subject_gains(gains, metric, out):
    g = gains.loc[gains.metric.eq(metric)]
    subjects = sorted(g.subject.unique())
    require(len(subjects) == N_SUBJECTS, "Incomplete subject gain plot")
    x, width = np.arange(len(subjects)), .25
    fig, ax = plt.subplots(figsize=(max(12, .5 * len(subjects)), 5.5))
    for i, (baseline, candidate) in enumerate(COMPARISONS):
        pair = g.loc[g.baseline.eq(baseline) & g.candidate.eq(candidate)].set_index("subject")
        require(len(pair) == N_SUBJECTS, "Incomplete plotted comparison")
        values = pair.loc[subjects, "gain"].to_numpy()
        ax.bar(x + (i - 1) * width, values, width, color=COLORS[metric], edgecolor="black", linewidth=.5,
            hatch=HATCHES[i], label=comparison_label(baseline, candidate))
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, rotation=90)
    ax.set_xlabel("Subject")
    ax.set_ylabel(f"{metric} gain (percentage points)")
    ax.set_title(f"Subject-level force-routing gains: {metric}")
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    ax.legend()
    save_figure(fig, out, f"subject_gains_{metric}")


def plot_subject_metrics(persons, metric, out):
    subjects = sorted(persons.subject.unique())
    require(len(subjects) == N_SUBJECTS, "Incomplete subject metric plot")
    x = np.arange(len(subjects))
    fig, ax = plt.subplots(figsize=(max(12, .5 * len(subjects)), 5.5))
    for i, model in enumerate(MODELS):
        g = persons.loc[persons.model.eq(model)].set_index("subject")
        require(len(g) == N_SUBJECTS, f"Incomplete plotted model: {model}")
        ax.plot(x, g.loc[subjects, metric].to_numpy(), color=COLORS[metric], marker=MARKERS[i],
            linestyle=LINESTYLES[i], markersize=4, linewidth=1.2, label=LABELS[model])
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, rotation=90)
    ax.set_xlabel("Subject")
    ax.set_ylabel(f"Seed-averaged {metric} (percentage points)")
    ax.set_title(f"Subject-level model comparison: {metric}")
    ax.grid(alpha=.25)
    ax.legend()
    save_figure(fig, out, f"subject_metrics_{metric}")


def write_csv(path, frame):
    frame.to_csv(path, index=False, float_format="%.17g")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def verify_hashes(args, npz_hash, hashes):
    require(sha256(args.npz) == npz_hash, "Reference NPZ changed")
    for entry in hashes.values():
        require(sha256(entry["path"]) == entry["sha256"], f"Prediction file changed: {entry['path']}")


def main():
    parser = argparse.ArgumentParser(description="Compare WF force-routing ablations.")
    for key in ("r-only", "controls", "npz", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    require(not args.out.exists(), "Output directory must be fresh")
    npz_hash = sha256(args.npz)
    reference = load_reference(args.npz)
    predictions, hashes = load_all(args, reference)
    persons = subject_metrics(predictions)
    averaged = average_seeds(persons)
    macro = macro_metrics(averaged)
    intervals, gains = compare_pairs(averaged)
    validate_reports(reference, predictions, persons, averaged, macro, intervals, gains)
    verify_hashes(args, npz_hash, hashes)
    args.out.mkdir(parents=True, exist_ok=False)
    tables = {"predictions": predictions, "subject_metrics": persons, "seed_averaged_subject_metrics": averaged,
        "macro_metrics": macro, "paired_bootstrap": intervals, "paired_subject_gains": gains}
    for name, frame in tables.items():
        write_csv(args.out / f"{name}.csv", frame)
    for metric in METRICS:
        plot_macro(macro, metric, args.out)
        plot_intervals(intervals, metric, args.out)
        plot_subject_gains(gains, metric, args.out)
        plot_subject_metrics(averaged, metric, args.out)
    verify_hashes(args, npz_hash, hashes)
    summary = dict(status="pass", dataset="wf", models=list(MODELS), seeds=list(SEEDS),
        expected_subjects=N_SUBJECTS, matched_subjects=N_SUBJECTS, n_subjects=N_SUBJECTS,
        n_reference_rows=len(reference), n_prediction_rows=len(predictions), n_rows_per_model_seed=len(reference),
        n_runs=len(MODELS) * len(SEEDS), n_per_seed_subject_metrics=len(persons),
        n_seed_averaged_subject_metrics=len(averaged), n_paired_comparisons=len(intervals), n_paired_subject_gains=len(gains),
        source_model_ids=SOURCE_MODELS, source_csv_modified=False, r_only_source_model="branch_full",
        r_only_comparison_model="branch_r_only", r_only_identification="input_directory", split="test",
        test_split_verified=True, row_ids_verified=True, subject_ids_verified=True, fold_alignment_verified=True,
        labels_verified_against_npz=True, force_verified_against_npz=True, R_verified_against_npz=True,
        predictions_finite=True, prediction_bounds=[85., 100.], prediction_values_replayed=False,
        training_exclusion_independently_verified=False, reference_comparison_dtype="float32",
        error_definition="y_hat_minus_y", aggregation_order=["compute_metrics_per_subject_per_seed",
            "average_subject_metrics_across_seeds", "average_equally_across_subjects"],
        seed_aggregation="arithmetic_mean_of_metrics", macro_aggregation="equal_person", prediction_ensemble=False,
        pooled_row_rmse=False, comparisons=[dict(baseline=a, candidate=b) for a, b in COMPARISONS],
        gain_definition="baseline_minus_candidate", positive_gain_means="candidate_has_lower_error",
        bootstrap_unit="paired_person", bootstrap_method="percentile", bootstrap_replacement=True,
        bootstrap_seed=BOOTSTRAP_SEED, n_bootstrap=N_BOOTSTRAP, confidence_level=.95,
        bootstrap_conditional_on_evaluated_seeds=True, multiplicity_adjustment=False,
        screening_applied=False, n_test_rows_dropped=0, additional_prediction_clipping=False,
        model_retraining=False, checkpoint_replay=False, checkpoint_route_independently_verified=False,
        plot_language="English", plot_dpi=300, plot_formats=["png", "pdf"], plot_metric_colors=COLORS,
        plot_comparison_hatches=list(HATCHES), plot_model_markers=list(MARKERS), plot_model_linestyles=list(LINESTYLES))
    write_json(args.out / "summary.json", summary)
    manifest = {"reference_npz": {"path": str(args.npz.resolve()), "sha256": npz_hash}, "predictions": hashes,
        "outputs": {p.name: sha256(p) for p in sorted(args.out.iterdir()) if p.is_file()}}
    write_json(args.out / "hashes.json", manifest)
    print(f"\nPASS: {len(predictions):,} aligned test predictions.")
    print(f"Matched subjects: {N_SUBJECTS}")
    print(f"Seeds: {SEEDS}")
    print("\nEqual-person macro metrics:")
    print(macro[["model", "n_subjects", "MAE", "MAE_SD", "RMSE", "RMSE_SD"]].round(6).to_string(index=False))
    print("\nPaired-person bootstrap comparisons:")
    columns = ["baseline", "candidate", "metric", "baseline_mean", "candidate_mean", "mean_gain", "ci_lower", "ci_upper", "n_improved", "n_subjects"]
    print(intervals[columns].round(6).to_string(index=False))
    print("\nGain = baseline error - candidate error.")
    print("Positive gain favors the candidate model.")
    print(f"Bootstrap draws: {N_BOOTSTRAP:,}")
    print(f"Bootstrap seed: {BOOTSTRAP_SEED}")
    print(f"Saved: {args.out.resolve()}")


if __name__ == "__main__":
    main()
