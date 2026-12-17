# branch_report.py
import argparse
import json
from pathlib import Path


import matplotlib
matplotlib.use("Agg")


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SEEDS = (2026, 2027, 2028)
MODELS = ("branch_full", "branch_no_force", "branch_force_only")
CONTROLS = ("constant_mean", "constant_median")
ALL_MODELS = MODELS + CONTROLS
N_BOOT = 10000
BOOT_SEED = 2026
ATOL = 1e-6

METRICS = ("MAE", "RMSE", "bias")
COMPONENTS = (
    "phys_MAE", "phys_RMSE", "phys_bias",
    "delta_mean", "delta_abs_mean", "delta_RMS",
    "r_corr_mean", "r_corr_SD",
    "phys_to_final_MAE_gain", "phys_to_final_RMSE_gain"
)


LABELS = {
    "branch_full": "Full",
    "branch_no_force": "No force",
    "branch_force_only": "Force only",
    "constant_mean": "Train mean",
    "constant_median": "Train median"
}




def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    return p.parse_args()

def discover_runs(root):
    runs = []
    required = (
        "settings.json", "predictions.csv",
        "train_predictions.csv", "selected_params.csv",
        "fold_assignments.csv"
    )


    for path in sorted(root.rglob("settings.json")):
        folder = path.parent
        settings = json.loads(path.read_text(encoding="utf-8"))


        if settings.get("family") != "branch":
            continue


        if not all((folder / f).is_file() for f in required):
            raise ValueError(f"Incomplete run: {folder}")


        runs.append((folder, settings))


    if not runs:
        raise FileNotFoundError("No branch runs found.")

    return runs




def read_table(folder, settings, name):
    df = pd.read_csv(folder / f"{name}.csv")


    expected = {
        "dataset": settings["dataset"],
        "mode": settings["mode"],
        "seed": settings["seed"],
        "model": f"branch_{settings['mode']}"
    }


    if df.empty:
        raise ValueError(f"Empty table: {folder}/{name}")


    for key, value in expected.items():
        if not df[key].eq(value).all():
            raise ValueError(f"Metadata mismatch: {folder}/{name}/{key}")


    df["source_run"] = str(folder.resolve())
    return df

def load_runs(root):
    names = (
        "predictions", "train_predictions",
        "selected_params", "fold_assignments"
    )
    frames = {name: [] for name in names}
    settings_rows = []


    for folder, settings in discover_runs(root):
        settings_rows.append({
            **settings, "source_run": str(folder.resolve())
        })


        for name in names:
            frames[name].append(read_table(folder, settings, name))


    tables = {
        name: pd.concat(parts, ignore_index=True)
        for name, parts in frames.items()
    }


    return tables, pd.DataFrame(settings_rows)

def validate_runs(settings):
    keys = ["dataset", "mode", "seed"]


    if settings.duplicated(keys).any():
        raise ValueError("Duplicate dataset/mode/seed runs.")


    expected = {
        (mode, seed)
        for mode in ("full", "no_force", "force_only")
        for seed in SEEDS
    }


    for dataset, g in settings.groupby("dataset"):
        actual = set(g[["mode", "seed"]].itertuples(
            index=False, name=None
        ))


        if actual != expected:
            raise ValueError(f"Incomplete run coverage: {dataset}")


        for key in ("npz_sha256", "trainer_sha256", "n_subjects"):
            if g[key].nunique() != 1:
                raise ValueError(f"Inconsistent {key}: {dataset}")

def validate_fixed_selection(selected):
    keys = ["dataset", "model", "Fold"]


    for identity, g in selected.groupby(keys):
        if sorted(g["seed"].tolist()) != list(SEEDS):
            raise ValueError(f"Incomplete seed selection: {identity}")


        for key in ("grid_index", "refit_epochs", "test_subject",
                    "n_train", "n_test", "optimizer_steps"):
            if g[key].nunique() != 1:
                raise ValueError(f"Changed {key}: {identity}")


        params = [json.loads(x) for x in g["params"]]


        if any(p != params[0] for p in params[1:]):
            raise ValueError(f"Changed parameters: {identity}")


        for key in ("force_bins", "centered_support"):
            values = [json.loads(x) for x in g[key]]
            if any(v != values[0] for v in values[1:]):
                raise ValueError(f"Changed {key}: {identity}")

def canonical_splits(assignments):
    keys = ["Fold", "inner_fold", "role", "row_id", "subject"]
    references = []


    for dataset, d in assignments.groupby("dataset"):
        reference = None


        for _, g in d.groupby(["model", "seed"]):
            rows = g[keys].sort_values(keys).reset_index(drop=True)


            if rows.duplicated(keys[:-1]).any():
                raise ValueError("Duplicate split assignments.")


            if reference is None:
                reference = rows
            else:
                pd.testing.assert_frame_equal(
                    reference, rows, check_dtype=False
                )


        references.append(reference.assign(dataset=dataset))


    return pd.concat(references, ignore_index=True)

def validate_split_integrity(splits):
    for (dataset, fold), g in splits.groupby(["dataset", "Fold"]):
        tr = g.loc[g["role"].eq("outer_train")]
        te = g.loc[g["role"].eq("outer_test")]


        if tr.empty or te.empty or te["subject"].nunique() != 1:
            raise ValueError(f"Invalid LOSO fold: {dataset}/{fold}")


        if np.intersect1d(tr["subject"], te["subject"]).size:
            raise ValueError("Outer subject leakage.")


        if np.intersect1d(tr["row_id"], te["row_id"]).size:
            raise ValueError("Outer row leakage.")


        inner = g.loc[g["inner_fold"].gt(0)]
        if inner["inner_fold"].nunique() != 3:
            raise ValueError("Expected three inner folds.")


        coverage = []

        for _, h in inner.groupby("inner_fold"):
            a = h.loc[h["role"].eq("inner_train")]
            b = h.loc[h["role"].eq("inner_val")]


            if np.intersect1d(a["subject"], b["subject"]).size:
                raise ValueError("Inner subject leakage.")


            np.testing.assert_array_equal(
                np.sort(np.r_[a["row_id"], b["row_id"]]),
                np.sort(tr["row_id"])
            )


            coverage.extend(b["row_id"].tolist())


        np.testing.assert_array_equal(
            np.sort(coverage), np.sort(tr["row_id"])
        )

def validate_prediction_rows(df, splits, role):
    keys = ["Fold", "row_id", "subject"]
    numeric = ["y", "y_hat", "spo2_phys", "delta", "r_corr", "force"]


    if not np.isfinite(df[numeric].to_numpy(float)).all():
        raise ValueError("Nonfinite prediction records.")


    for (dataset, model, seed), g in df.groupby(
        ["dataset", "model", "seed"]
    ):
        expected = splits.loc[
            splits["dataset"].eq(dataset) & splits["role"].eq(role)
        ]


        a = g[keys].sort_values(keys).reset_index(drop=True)
        b = expected[keys].sort_values(keys).reset_index(drop=True)


        pd.testing.assert_frame_equal(a, b, check_dtype=False)


        if g.duplicated(["Fold", "row_id"]).any():
            raise ValueError("Duplicate prediction rows.")

def validate_matched_predictions(df):
    keys = ["Fold", "row_id", "subject"]
    columns = keys + ["y", "force", "R"]


    for dataset, d in df.groupby("dataset"):
        reference = None


        for _, g in d.groupby(["model", "seed"]):
            current = g[columns].sort_values(keys).reset_index(drop=True)


            if reference is None:
                reference = current
            else:
                pd.testing.assert_frame_equal(
                    reference, current, check_dtype=False,
                    check_exact=False, atol=ATOL, rtol=0
                )

def build_constants(train, test):
    rows = []
    keys = ["dataset", "Fold", "seed"]


    train = train.loc[train["model"].eq("branch_full")]
    test = test.loc[test["model"].eq("branch_full")]


    for identity, g in test.groupby(keys):
        dataset, fold, seed = identity


        tr = train.loc[
            train["dataset"].eq(dataset)
            & train["Fold"].eq(fold)
            & train["seed"].eq(seed)
        ]


        if tr.empty or np.intersect1d(tr["subject"], g["subject"]).size:
            raise ValueError("Invalid constant-control training split.")


        values = tr["y"].to_numpy(float)

        for name, value in (
            ("constant_mean", values.mean()),
            ("constant_median", np.median(values))
        ):
            h = g.copy()
            h["family"] = "constant"
            h["model"] = name
            h["mode"] = name
            h["view"] = name
            h["y_hat"] = float(value)
            h["y_hat_raw"] = float(value)
            h["error"] = h["y_hat"] - h["y"]
            h["constant_value"] = float(value)
            h["constant_n_train"] = len(tr)


            for key in ("spo2_phys", "delta", "r_corr"):
                h[key] = np.nan


            rows.append(h)


    return pd.concat(rows, ignore_index=True)

def error_metrics(y, pred):
    error = np.asarray(pred, float) - np.asarray(y, float)


    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean())
    }




def component_metrics(g, final):
    phys = error_metrics(g["y"], g["spo2_phys"])
    delta = g["delta"].to_numpy(float)
    r_corr = g["r_corr"].to_numpy(float)


    return {
        **{f"phys_{k}": v for k, v in phys.items()},
        "delta_mean": float(delta.mean()),
        "delta_abs_mean": float(np.abs(delta).mean()),
        "delta_RMS": float(np.sqrt(np.mean(delta**2))),

        "r_corr_mean": float(r_corr.mean()),
        "r_corr_SD": float(r_corr.std(ddof=0)),
        "phys_to_final_MAE_gain": phys["MAE"] - final["MAE"],
        "phys_to_final_RMSE_gain": phys["RMSE"] - final["RMSE"]
    }




def subject_metrics(predictions):
    keys = ["dataset", "model", "seed", "Fold", "subject"]
    rows = []


    for identity, g in predictions.groupby(keys):
        row = dict(zip(keys, identity))
        scores = error_metrics(g["y"], g["y_hat"])


        row.update({"n_samples": len(g), **scores})


        if row["model"] in MODELS:
            row.update(component_metrics(g, scores))


        rows.append(row)

    return pd.DataFrame(rows)




def validate_subject_coverage(subjects, settings):
    for dataset, g in subjects.groupby("dataset"):
        expected = settings.loc[
            settings["dataset"].eq(dataset), "n_subjects"
        ].iloc[0]


        for _, h in g.groupby(["model", "seed"]):
            if len(h) != expected or h["subject"].duplicated().any():
                raise ValueError("Invalid person-level coverage.")


        for _, h in g.groupby(["Fold", "subject"]):
            if len(h) != len(ALL_MODELS) * len(SEEDS):
                raise ValueError("Incomplete matched person records.")


            if h["n_samples"].nunique() != 1:
                raise ValueError("Unequal matched sample counts.")

def average_seeds(subjects):
    keys = ["dataset", "model", "Fold", "subject"]
    rows = []


    for identity, g in subjects.groupby(keys):
        if sorted(g["seed"].tolist()) != list(SEEDS):
            raise ValueError("Incomplete seed coverage.")


        if g["n_samples"].nunique() != 1:
            raise ValueError("Changed sample count across seeds.")


        row = {
            **dict(zip(keys, identity)),
            "n_samples": int(g["n_samples"].iloc[0]),
            "n_seeds": len(g)
        }


        columns = METRICS + (
            COMPONENTS if row["model"] in MODELS else ()
        )

        for key in columns:
            values = g[key].to_numpy(float)


            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite person metric: {key}")


            row[key] = float(values.mean())
            row[f"{key}_seed_SD"] = float(values.std(ddof=1))


        rows.append(row)


    return pd.DataFrame(rows)




def macro_metrics(subjects, include_seed=False):
    keys = ["dataset", "model"]
    if include_seed:
        keys.append("seed")


    rows = []


    for identity, g in subjects.groupby(keys):
        row = dict(zip(keys, identity))
        row["n_subjects"] = g["subject"].nunique()

        columns = METRICS + (
            COMPONENTS if row["model"] in MODELS else ()
        )


        for key in columns:
            values = g[key].to_numpy(float)
            row[f"{key}_mean"] = float(values.mean())
            row[f"{key}_std"] = float(values.std(ddof=1))


        rows.append(row)


    return pd.DataFrame(rows)

def paired_bootstrap(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    n = len(values)


    if n < 2 or not np.isfinite(values).all():
        raise ValueError("Invalid paired bootstrap sample.")


    rng = np.random.default_rng(BOOT_SEED)
    indices = rng.integers(0, n, size=(N_BOOT, n))


    estimates = values[indices].mean(axis=1)
    lo, hi = np.quantile(estimates, [0.025, 0.975])


    return {
        "mean_gain": float(values.mean()),
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "n_subjects": n,
        "n_bootstrap": N_BOOT
    }

def pair_subjects(df, baseline, candidate):
    keys = ["Fold", "subject"]


    a = df.loc[df["model"].eq(baseline)].set_index(keys).sort_index()
    b = df.loc[df["model"].eq(candidate)].set_index(keys).sort_index()


    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError("Duplicate paired person records.")


    pd.testing.assert_index_equal(a.index, b.index)


    np.testing.assert_array_equal(a["n_samples"], b["n_samples"])


    if a.empty:
        raise ValueError("Empty paired comparison.")


    return a, b

def build_paired_gains(subjects, include_seed=False):
    keys = ["dataset"] + (["seed"] if include_seed else [])
    rows = []


    comparisons = [
        (baseline, "branch_full")
        for baseline in ALL_MODELS if baseline != "branch_full"
    ]


    for identity, g in subjects.groupby(keys):
        identity = identity if isinstance(identity, tuple) else (identity,)
        meta = dict(zip(keys, identity))


        for baseline, candidate in comparisons:
            a, b = pair_subjects(g, baseline, candidate)


            for metric in ("MAE", "RMSE"):
                for index, x, z in zip(a.index, a[metric], b[metric]):
                    rows.append({
                        **meta, "baseline": baseline,
                        "candidate": candidate, "metric": metric,

                        "Fold": index[0], "subject": index[1],
                        "baseline_value": float(x),
                        "candidate_value": float(z),
                        "gain": float(x - z)
                    })


    return pd.DataFrame(rows)




def summarize_gains(gains, include_seed=False):
    keys = ["dataset", "baseline", "candidate", "metric"]
    if include_seed:
        keys.append("seed")


    rows = []


    for identity, g in gains.groupby(keys):
        g = g.sort_values(["Fold", "subject"])


        if g["subject"].duplicated().any():
            raise ValueError("Repeated bootstrap person.")

        rows.append({
            **dict(zip(keys, identity)),
            "baseline_mean": float(g["baseline_value"].mean()),
            "candidate_mean": float(g["candidate_value"].mean()),
            **paired_bootstrap(g["gain"])
        })


    return pd.DataFrame(rows)

def component_intervals(subjects):
    rows = []
    df = subjects.loc[subjects["model"].isin(MODELS)]


    for (dataset, model), g in df.groupby(["dataset", "model"]):
        g = g.sort_values(["Fold", "subject"])


        for metric in ("MAE", "RMSE"):
            phys = g[f"phys_{metric}"].to_numpy(float)
            final = g[metric].to_numpy(float)


            rows.append({
                "dataset": dataset,
                "model": model,
                "metric": metric,
                "physical_mean": float(phys.mean()),
                "final_mean": float(final.mean()),
                **paired_bootstrap(phys - final)
            })


    return pd.DataFrame(rows)

def component_table(subjects):
    df = subjects.loc[subjects["model"].isin(MODELS)]


    columns = [
        "dataset", "model", "Fold", "subject",
        "n_samples", "n_seeds", *METRICS, *COMPONENTS
    ]


    return df[columns].copy()




def build_train_test_gaps(train_subjects, test_subjects):
    keys = ["dataset", "model", "seed", "Fold"]


    train = train_subjects.groupby(keys, as_index=False).agg(
        train_MAE=("MAE", "mean"),
        train_RMSE=("RMSE", "mean"),
        train_phys_MAE=("phys_MAE", "mean"),
        train_phys_RMSE=("phys_RMSE", "mean")
    )

    test = test_subjects.loc[test_subjects["model"].isin(MODELS)]
    result = test.merge(train, on=keys, validate="one_to_one")


    for key in ("MAE", "RMSE", "phys_MAE", "phys_RMSE"):
        result[f"{key}_gap"] = result[key] - result[f"train_{key}"]


    return result




def average_gaps(gaps):
    keys = ["dataset", "model", "Fold", "subject"]
    columns = [
        "MAE_gap", "RMSE_gap", "phys_MAE_gap", "phys_RMSE_gap"
    ]


    return gaps.groupby(keys, as_index=False)[columns].mean()

def selection_frequency(selected):
    df = selected.loc[selected["seed"].eq(2026)].copy()
    params = df["params"].map(json.loads)


    df["schedule"] = params.map(lambda p: p["schedule"])
    df["center"] = params.map(lambda p: p["center"])


    keys = ["dataset", "model", "grid_index", "schedule", "center"]


    result = df.groupby(keys, as_index=False).agg(
        n_selected=("Fold", "size"),
        mean_refit_epochs=("refit_epochs", "mean"),
        mean_optimizer_steps=("optimizer_steps", "mean")
    )


    totals = result.groupby(["dataset", "model"])["n_selected"]
    result["fraction"] = result["n_selected"] / totals.transform("sum")


    return result

def save_figure(fig, out, name):
    fig.tight_layout()


    for ext in ("png", "pdf"):
        fig.savefig(
            out / f"{name}.{ext}",
            dpi=300, bbox_inches="tight"
        )


    plt.close(fig)




def configure_plots():
    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42
    })




def ordered_models(df, models=ALL_MODELS):
    return df.set_index("model").loc[list(models)]

def plot_performance(macro, out):
    for dataset, g in macro.groupby("dataset"):
        g = ordered_models(g)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        x = np.arange(len(g))


        for ax, metric in zip(axes, ("MAE", "RMSE")):
            mean = g[f"{metric}_mean"].to_numpy(float)
            sd = g[f"{metric}_std"].to_numpy(float)


            bars = ax.bar(x, mean, yerr=sd, capsize=3)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
            ax.set_xticks(x, [LABELS[m] for m in g.index],
                          rotation=20, ha="right")
            ax.set_ylabel(f"{metric} (pp)")
            ax.set_ylim(0, max(0.1, (mean + sd).max() * 1.25))
            ax.grid(axis="y", alpha=0.2)


        fig.suptitle(f"{dataset.upper()}: Seed-averaged performance")
        save_figure(fig, out, f"{dataset}_performance")

def plot_paired_gains(intervals, out):
    baselines = ALL_MODELS[1:]


    for dataset, g in intervals.groupby("dataset"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))


        for ax, metric in zip(axes, ("MAE", "RMSE")):
            h = g.loc[g["metric"].eq(metric)]
            h = h.set_index("baseline").loc[list(baselines)]


            y = np.arange(len(h))
            mean = h["mean_gain"].to_numpy(float)
            lo = h["ci_lower"].to_numpy(float)
            hi = h["ci_upper"].to_numpy(float)


            ax.hlines(y, lo, hi, linewidth=2)
            ax.scatter(mean, y, zorder=3)
            ax.axvline(0, linestyle="--", color="black")
            ax.set_yticks(y, [LABELS[m] for m in h.index])
            ax.invert_yaxis()

            ax.set_xlabel(f"{metric} reduction (pp)")
            ax.set_title(f"Full vs. controls: {metric}")
            ax.grid(axis="x", alpha=0.2)


        fig.suptitle(f"{dataset.upper()}: Paired 95% bootstrap CIs")
        save_figure(fig, out, f"{dataset}_paired_gains")

def plot_subjects(subjects, out):
    for dataset, g in subjects.groupby("dataset"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))


        for ax, metric in zip(axes, ("MAE", "RMSE")):
            for model in ALL_MODELS:
                h = g.loc[g["model"].eq(model)].sort_values("subject")


                ax.plot(
                    h["subject"].astype(str), h[metric],
                    marker="o", label=LABELS[model]
                )


            ax.set_xlabel("Subject ID")
            ax.set_ylabel(f"{metric} (pp)")
            ax.tick_params(axis="x", rotation=45)
            ax.grid(alpha=0.2)


        axes[0].legend(frameon=False, fontsize=9)
        fig.suptitle(f"{dataset.upper()}: Person-level performance")
        save_figure(fig, out, f"{dataset}_subject_metrics")

def plot_components(macro, out):
    for dataset, g in macro.groupby("dataset"):
        g = ordered_models(g, MODELS)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        x = np.arange(len(g))


        for ax, metric in zip(axes, ("MAE", "RMSE")):
            for offset, prefix, label in (
                (-0.18, "phys_", "Physical"),
                (0.18, "", "Final")
            ):
                key = f"{prefix}{metric}"
                ax.bar(
                    x + offset, g[f"{key}_mean"], width=0.36,
                    yerr=g[f"{key}_std"], capsize=3, label=label
                )


            ax.set_xticks(x, [LABELS[m] for m in g.index])
            ax.set_ylabel(f"{metric} (pp)")
            ax.grid(axis="y", alpha=0.2)

        axes[0].legend(frameon=False)
        fig.suptitle(f"{dataset.upper()}: Physical vs. final predictions")
        save_figure(fig, out, f"{dataset}_physical_final")




def plot_component_gains(intervals, out):
    for dataset, g in intervals.groupby("dataset"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))


        for ax, metric in zip(axes, ("MAE", "RMSE")):
            h = g.loc[g["metric"].eq(metric)]
            h = ordered_models(h, MODELS)
            y = np.arange(len(h))


            ax.hlines(y, h["ci_lower"], h["ci_upper"], linewidth=2)
            ax.scatter(h["mean_gain"], y, zorder=3)
            ax.axvline(0, color="black", linestyle="--")
            ax.set_yticks(y, [LABELS[m] for m in h.index])
            ax.invert_yaxis()

            ax.set_xlabel(f"Physical-to-final {metric} gain (pp)")
            ax.grid(axis="x", alpha=0.2)


        fig.suptitle(f"{dataset.upper()}: Residual contribution")
        save_figure(fig, out, f"{dataset}_component_gains")

def plot_component_magnitudes(macro, out):
    for dataset, g in macro.groupby("dataset"):
        g = ordered_models(g, MODELS)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))


        specs = (
            ("delta_abs_mean", "Mean absolute delta (pp)"),
            ("delta_RMS", "Delta RMS (pp)"),
            ("r_corr_mean", "Mean corrected R")
        )


        for ax, (key, label) in zip(axes, specs):
            ax.bar(
                np.arange(len(g)), g[f"{key}_mean"],
                yerr=g[f"{key}_std"], capsize=3
            )
            ax.set_xticks(np.arange(len(g)),
                          [LABELS[m] for m in g.index])
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=0.2)

        fig.suptitle(f"{dataset.upper()}: Model components")
        save_figure(fig, out, f"{dataset}_component_magnitudes")

def plot_seed_sensitivity(macro, out):
    for dataset, g in macro.groupby("dataset"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))


        for ax, metric in zip(axes, ("MAE", "RMSE")):
            for model in MODELS:
                h = g.loc[g["model"].eq(model)].sort_values("seed")


                ax.plot(
                    h["seed"].astype(str), h[f"{metric}_mean"],
                    marker="o", label=LABELS[model]
                )


            ax.set_xlabel("Random seed")
            ax.set_ylabel(f"Macro {metric} (pp)")
            ax.grid(alpha=0.2)


        axes[0].legend(frameon=False)
        fig.suptitle(f"{dataset.upper()}: Seed sensitivity")
        save_figure(fig, out, f"{dataset}_seed_sensitivity")

def plot_selection_frequency(selection, out):
    for dataset, g in selection.groupby("dataset"):
        table = g.pivot(
            index="model", columns="grid_index", values="fraction"
        ).reindex(index=MODELS, columns=range(4)).fillna(0)


        fig, ax = plt.subplots(figsize=(8, 4.5))
        bottom = np.zeros(len(table))


        labels = (
            "Joint, center=0", "Joint, center=1",
            "Alternating, center=0", "Alternating, center=1"
        )


        for index, label in enumerate(labels):
            values = table[index].to_numpy(float)
            ax.bar(np.arange(len(table)), values,
                   bottom=bottom, label=label)
            bottom += values


        ax.set_xticks(np.arange(len(table)), [LABELS[m] for m in MODELS])

        ax.set_ylabel("Selection fraction")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, bbox_to_anchor=(1.02, 1))
        ax.set_title(f"{dataset.upper()}: Nested selection frequency")


        save_figure(fig, out, f"{dataset}_selection_frequency")

def validate_inputs(tables, settings):
    validate_runs(settings)
    validate_fixed_selection(tables["selected_params"])


    splits = canonical_splits(tables["fold_assignments"])
    validate_split_integrity(splits)


    for name, role in (
        ("predictions", "outer_test"),
        ("train_predictions", "outer_train")
    ):
        validate_prediction_rows(tables[name], splits, role)
        validate_matched_predictions(tables[name])


    return splits




def build_reports(tables, settings):
    splits = validate_inputs(tables, settings)
    train = tables["train_predictions"]
    test = tables["predictions"]


    constants = build_constants(train, test)

    predictions = pd.concat([test, constants], ignore_index=True)


    subjects = subject_metrics(predictions)
    validate_subject_coverage(subjects, settings)


    averaged = average_seeds(subjects)


    macro_seed = macro_metrics(subjects, include_seed=True)
    macro_avg = macro_metrics(averaged)


    gains_seed = build_paired_gains(subjects, include_seed=True)
    gains_avg = build_paired_gains(averaged)


    intervals_seed = summarize_gains(gains_seed, include_seed=True)
    intervals_avg = summarize_gains(gains_avg)


    train_subjects = subject_metrics(train)
    gaps = build_train_test_gaps(train_subjects, subjects)


    components = component_table(averaged)
    comp_intervals = component_intervals(averaged)
    selection = selection_frequency(tables["selected_params"])

    return {
        "predictions": predictions,
        "constant_predictions": constants,
        "canonical_fold_assignments": splits,
        "subject_metrics": subjects,
        "macro_metrics": macro_seed,
        "seed_averaged_subject_metrics": averaged,
        "seed_averaged_macro_metrics": macro_avg,
        "paired_subject_gains": gains_seed,
        "paired_bootstrap_intervals": intervals_seed,
        "averaged_paired_subject_gains": gains_avg,
        "averaged_paired_bootstrap_intervals": intervals_avg,
        "train_subject_metrics": train_subjects,
        "train_test_gaps": gaps,
        "seed_averaged_train_test_gaps": average_gaps(gaps),
        "component_subject_metrics": components,
        "component_paired_intervals": comp_intervals,
        "selection_frequency": selection,
        "selected_params": tables["selected_params"]
    }

def save_tables(reports, out):
    for name, df in reports.items():
        df.to_csv(out / f"{name}.csv", index=False)




def make_plots(reports, out):
    configure_plots()


    macro = reports["seed_averaged_macro_metrics"]
    subjects = reports["seed_averaged_subject_metrics"]
    intervals = reports["averaged_paired_bootstrap_intervals"]


    plot_performance(macro, out)
    plot_paired_gains(intervals, out)
    plot_subjects(subjects, out)
    plot_components(macro, out)
    plot_component_magnitudes(macro, out)
    plot_component_gains(reports["component_paired_intervals"], out)
    plot_seed_sensitivity(reports["macro_metrics"], out)
    plot_selection_frequency(reports["selection_frequency"], out)

def save_settings(args, settings):
    config = {
        "root": str(args.root.resolve()),
        "datasets": sorted(settings["dataset"].unique().tolist()),
        "seeds": list(SEEDS),
        "models": list(ALL_MODELS),
        "n_bootstrap": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "confidence_level": 0.95,
        "bootstrap_unit": "person",
        "bootstrap_method": "paired_percentile",
        "seed_aggregation": "mean_metrics_within_person",
        "macro_aggregation": "equal_person_weight",
        "gain_definition": "baseline_error_minus_candidate_error",
        "constant_controls": "outer_training_row_mean_and_median",
        "prediction_bounds": "saved_native_predictions_no_reclipping",
        "refit_performed": False,
        "source_runs": settings["source_run"].tolist()
    }

    (args.out / "report_settings.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )




def print_summary(reports):
    macro = reports["seed_averaged_macro_metrics"]


    columns = [
        "dataset", "model", "n_subjects",
        "MAE_mean", "MAE_std", "RMSE_mean", "RMSE_std"
    ]


    print("\nSeed-averaged macro metrics:")
    print(macro[columns].to_string(index=False))


    paired = reports["averaged_paired_bootstrap_intervals"]


    columns = [
        "dataset", "baseline", "metric",
        "mean_gain", "ci_lower", "ci_upper", "n_subjects"
    ]

    print("\nPaired person-bootstrap comparisons:")
    print(paired[columns].to_string(index=False))




def main():
    args = parse_args()


    tables, settings = load_runs(args.root)
    reports = build_reports(tables, settings)


    args.out.mkdir(parents=True, exist_ok=False)


    save_tables(reports, args.out)
    save_settings(args, settings)
    make_plots(reports, args.out)


    print_summary(reports)
    print(f"\nProcessed runs: {len(settings)}")
    print(f"Saved to: {args.out.resolve()}")




if __name__ == "__main__":
    main()

# Primary aggregation:
#   1. Calculate MAE/RMSE independently for each person and seed.
#   2. Average the three seed-specific metrics within each person.
#   3. Average across people with equal weights.
#
# Paired comparisons:
#   gain = control_error - full_error
#   Positive gain favors the full model.
#
# Component comparisons:
#   gain = physical_error - final_error
#   Positive gain indicates lower error after residual correction.
#
# Bootstrap:
#   10,000 paired person-level resamples.
#   95% percentile confidence intervals.
#   Seeds and individual PPG segments are not bootstrap units.
#
# Performance plot error bars:
#   Between-person standard deviations, not confidence intervals.

# Integration notes and limitations:
# - Uses branch_run.py and branch_refit.py CSV schemas.
# - No model loading, inference, training or retuning.
# - CF and WF are analyzed independently.
# - Requires complete three-mode, three-seed results per dataset.
# - Constant controls use row-weighted training mean/median.
# - Constants are not additionally clipped to model bounds.
# - Saved predictions retain native trainer bounds.
# - Selection frequency counts seed 2026 only.
# - Component statistics are descriptive, not causal evidence.
# - Bootstrap intervals are not adjusted for multiple comparisons.
# - Small subject cohorts can produce unstable bootstrap intervals.
# - Split and prediction consistency are checked across runs.
# - Original NPZ contents are not independently revalidated.
# - Code has not been execution-tested.
