# force_report.py
import argparse
import json
from pathlib import Path


import matplotlib
matplotlib.use("Agg")


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


import branch_report as br
from force_data import assert_float32_identity
from branch_losses import fit_force_bins, apply_force_bins


SEEDS = (2026, 2027, 2028)
METRICS = ("MAE", "RMSE", "bias")

MODELS = (
    "branch_full", "force_mlp", "branch_force_only",
    "branch_no_force", "constant_mean", "constant_median"
)


LABELS = {
    "branch_full": "Full",
    "force_mlp": "ForceMLP",
    "branch_force_only": "Original force-only",
    "branch_no_force": "No force",
    "constant_mean": "Mean constant",
    "constant_median": "Median constant"
}


COMPARISONS = (
    ("force_mlp", "branch_full"),
    ("branch_force_only", "force_mlp"),
    ("branch_no_force", "force_mlp"),
    ("constant_mean", "force_mlp"),
    ("constant_median", "force_mlp")
)

def parse_args():
    p = argparse.ArgumentParser()


    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--reference-root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)


    return p.parse_args()

def discover_runs(root, models):
    runs = {}


    for path in sorted(root.rglob("settings.json")):
        s = json.loads(path.read_text(encoding="utf-8"))


        if s.get("ablation", False):
            continue


        model = s.get("model", f"branch_{s.get('mode')}")


        if model not in models:
            continue


        key = (s["dataset"], model, int(s["seed"]))


        if key in runs:
            raise ValueError(f"Duplicate run: {key}")


        runs[key] = (path.parent, s)


    return runs

def discover_all(args):
    force = discover_runs(args.root, ("force_mlp",))
    reference = discover_runs(args.reference_root, MODELS[:1] + MODELS[2:4])


    if not force or not reference:
        raise ValueError("Missing ForceMLP or reference runs.")


    runs = {**force, **reference}
    datasets = {key[0] for key in force}


    expected = {
        (dataset, model, seed)
        for dataset in datasets
        for model in MODELS[:4]
        for seed in SEEDS
    }


    if set(runs) != expected:
        raise ValueError("Incomplete or unexpected dataset/model/seed coverage.")


    return runs

def read_run(key, folder, settings):
    dataset, model, seed = key


    tables = {
        name: pd.read_csv(folder / f"{name}.csv")
        for name in (
            "predictions", "train_predictions",
            "fold_assignments", "selected_params"
        )
    }


    for name, df in tables.items():
        if df.empty:
            raise ValueError(f"Empty table: {folder}/{name}")


        for col, value in (
            ("dataset", dataset), ("model", model), ("seed", seed)
        ):
            if col not in df or not df[col].eq(value).all():
                raise ValueError(f"Metadata mismatch: {name}/{col}")


    return tables

ROW_KEYS = ["Fold", "subject", "row_id"]
SPLIT_KEYS = ["Fold", "inner_fold", "role", "subject", "row_id"]




def canonical(df, keys):
    if df[keys].isna().any().any():
        raise ValueError("Missing row identity.")


    if df.duplicated(keys).any():
        raise ValueError("Duplicate row identity.")


    for key in set(keys) - {"role"}:
        x = df[key].to_numpy(float)


        if not np.isfinite(x).all() or not np.equal(x, np.floor(x)).all():
            raise ValueError(f"Invalid integer identity: {key}")


    return df.sort_values(keys).reset_index(drop=True)

def validate_matched(a, b):
    a = canonical(a, ROW_KEYS)
    b = canonical(b, ROW_KEYS)


    pd.testing.assert_frame_equal(
        a[ROW_KEYS], b[ROW_KEYS], check_dtype=False
    )


    for key in ("y", "force"):
        assert_float32_identity(a[key], b[key], key)


    if "R" in a and "R" in b:
        assert_float32_identity(a["R"], b["R"], "R")




def validate_prediction_values(df):
    for key in ("y", "force", "y_hat"):
        if not np.isfinite(df[key].to_numpy(float)).all():
            raise ValueError(f"Nonfinite prediction column: {key}")

def validate_partition(a, b, universe):
    if a.empty or b.empty:
        raise ValueError("Empty split.")


    if set(a["subject"]) & set(b["subject"]):
        raise ValueError("Subject leakage.")


    if set(a["row_id"]) & set(b["row_id"]):
        raise ValueError("Row leakage.")


    actual = pd.concat([a, b])[["row_id", "subject"]]
    expected = universe[["row_id", "subject"]]


    pd.testing.assert_frame_equal(
        canonical(actual, ["row_id"]),
        canonical(expected, ["row_id"]),
        check_dtype=False
    )

def validate_splits(splits):
    splits = canonical(splits, SPLIT_KEYS)


    if splits.duplicated(["Fold", "inner_fold", "row_id"]).any():
        raise ValueError("Overlapping split assignments.")


    outer = splits.loc[splits["inner_fold"].eq(0)]
    universe = outer[["row_id", "subject"]].drop_duplicates()


    if universe["row_id"].duplicated().any():
        raise ValueError("Changed row-to-subject mapping.")


    held_subjects, held_rows = [], []


    for fold, g in splits.groupby("Fold"):
        tr = g.loc[g["role"].eq("outer_train")]
        te = g.loc[g["role"].eq("outer_test")]


        validate_partition(tr, te, universe)


        if te["subject"].nunique() != 1:
            raise ValueError("Expected one held-out subject.")

        held_subjects.append(te["subject"].iloc[0])
        held_rows.extend(te["row_id"])


        inner = g.loc[g["inner_fold"].gt(0)]


        if sorted(inner["inner_fold"].unique()) != [1, 2, 3]:
            raise ValueError("Incomplete inner folds.")


        validation = []


        for _, h in inner.groupby("inner_fold"):
            a = h.loc[h["role"].eq("inner_train")]
            b = h.loc[h["role"].eq("inner_val")]


            validate_partition(a, b, tr)
            validation.extend(b["row_id"])


        np.testing.assert_array_equal(
            np.sort(validation), np.sort(tr["row_id"])
        )

    np.testing.assert_array_equal(
        np.sort(held_subjects), np.sort(universe["subject"].unique())
    )


    np.testing.assert_array_equal(
        np.sort(held_rows), np.sort(universe["row_id"])
    )


    valid = (
        splits["inner_fold"].eq(0)
        & splits["role"].isin(["outer_train", "outer_test"])
    ) | (
        splits["inner_fold"].isin([1, 2, 3])
        & splits["role"].isin(["inner_train", "inner_val"])
    )


    if not valid.all():
        raise ValueError("Invalid split roles.")

def validate_coverage(pred, splits, role):
    expected = splits.loc[
        splits["inner_fold"].eq(0) & splits["role"].eq(role)
    ]


    a = canonical(pred, ROW_KEYS)
    b = canonical(expected, ROW_KEYS)


    pd.testing.assert_frame_equal(
        a[ROW_KEYS], b[ROW_KEYS], check_dtype=False
    )


    validate_prediction_values(pred)


    if role == "outer_test" and pred["row_id"].duplicated().any():
        raise ValueError("Repeated held-out rows.")

def load_runs(runs):
    references = {}
    output = {}
    provenance = []


    for key, (folder, settings) in sorted(runs.items()):
        dataset, model, seed = key
        tables = read_run(key, folder, settings)


        splits = canonical(
            tables["fold_assignments"], SPLIT_KEYS
        )[SPLIT_KEYS]


        test = tables["predictions"]
        train = tables["train_predictions"]


        validate_coverage(test, splits, "outer_test")
        validate_coverage(train, splits, "outer_train")


        if dataset not in references:
            validate_splits(splits)
            references[dataset] = (test, train, splits, settings)

        rt, rr, rs, config = references[dataset]


        if settings["npz_sha256"] != config["npz_sha256"]:
            raise ValueError(f"Dataset hash mismatch: {folder}")


        validate_matched(rt, test)
        validate_matched(rr, train)


        pd.testing.assert_frame_equal(rs, splits, check_dtype=False)


        for name, df in tables.items():
            output.setdefault(name, []).append(df)


        provenance.append({
            "dataset": dataset,
            "model": model,
            "seed": seed,
            "source_run": str(folder.resolve()),
            "npz_sha256": settings["npz_sha256"],
            "trainer_sha256": settings.get("trainer_sha256")
        })

    result = {
        name: pd.concat(parts, ignore_index=True)
        for name, parts in output.items()
    }


    result["run_provenance"] = pd.DataFrame(provenance)


    for dataset, g in result["run_provenance"].groupby("dataset"):
        reference = g.loc[g["model"].ne("force_mlp")]


        if reference["trainer_sha256"].isna().any():
            raise ValueError("Missing reference trainer hash.")


        if reference["trainer_sha256"].nunique() != 1:
            raise ValueError(f"Reference trainer mismatch: {dataset}")


    return result

def validate_selections(selected):
    keys = ["dataset", "model", "Fold"]


    for identity, g in selected.groupby(keys):
        if sorted(g["seed"].tolist()) != list(SEEDS):
            raise ValueError(f"Incomplete selected seeds: {identity}")


        for key in ("grid_index", "refit_epochs", "optimizer_steps"):
            if g[key].nunique() != 1:
                raise ValueError(f"Changed {key}: {identity}")


        params = [json.loads(v) for v in g["params"]]


        if any(p != params[0] for p in params):
            raise ValueError(f"Changed parameters: {identity}")


        if not g["epochs_run"].eq(g["refit_epochs"]).all():
            raise ValueError("Unexpected fixed-refit epoch count.")

def build_constants(train, test):
    train = train.loc[train["model"].eq("branch_full")]
    test = test.loc[test["model"].eq("branch_full")]


    keys = ["dataset", "seed", "Fold"]
    groups = train.groupby(keys)


    train_parts, test_parts = [], []


    for identity, g in test.groupby(keys):
        h = groups.get_group(identity)


        if set(g["subject"]) & set(h["subject"]):
            raise ValueError("Constant baseline subject leakage.")


        constants = {
            "constant_mean": float(h["y"].mean()),
            "constant_median": float(h["y"].median())
        }


        for model, value in constants.items():

            for source, parts in ((h, train_parts), (g, test_parts)):
                frame = source.copy()
                frame["model"] = model
                frame["mode"] = model
                frame["family"] = "constant"
                frame["y_hat"] = value
                frame["error"] = value - frame["y"]
                frame["constant_value"] = value


                parts.append(frame)


    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True)
    )

def error_metrics(y, pred):
    e = np.asarray(pred, dtype=float) - np.asarray(y, dtype=float)


    if not len(e) or not np.isfinite(e).all():
        raise ValueError("Invalid prediction errors.")


    return {
        "MAE": float(np.abs(e).mean()),
        "RMSE": float(np.sqrt(np.square(e).mean())),
        "bias": float(e.mean())
    }




def person_metrics(pred):
    keys = ["dataset", "model", "seed", "Fold", "subject"]
    rows = []


    for identity, g in pred.groupby(keys):
        rows.append({
            **dict(zip(keys, identity)),
            "n_samples": len(g),

            **error_metrics(g["y"], g["y_hat"])
        })


    return pd.DataFrame(rows)

def average_seeds(df, keys, metrics, fixed=()):
    rows = []


    for identity, g in df.groupby(keys):
        if sorted(g["seed"].tolist()) != list(SEEDS):
            raise ValueError(f"Incomplete seed coverage: {identity}")


        row = {**dict(zip(keys, identity)), "n_seeds": len(g)}


        for key in fixed:
            if g[key].nunique(dropna=False) != 1:
                raise ValueError(f"Changed {key}: {identity}")


            row[key] = g[key].iloc[0]


        for metric in metrics:
            row[metric] = float(g[metric].mean())
            row[f"{metric}_seed_SD"] = float(g[metric].std(ddof=1))


        rows.append(row)


    return pd.DataFrame(rows)

PERSON_KEYS = ["dataset", "model", "Fold", "subject"]




def macro_metrics(persons, metrics=METRICS, include_seed=False):
    keys = ["dataset", "model"] + (["seed"] if include_seed else [])
    rows = []


    for identity, g in persons.groupby(keys):
        if g["subject"].duplicated().any():
            raise ValueError("Duplicate macro subject.")


        row = {
            **dict(zip(keys, identity)),
            "n_subjects": len(g)
        }


        for metric in metrics:
            row[f"{metric}_mean"] = float(g[metric].mean())
            row[f"{metric}_SD"] = float(g[metric].std(ddof=1))


        rows.append(row)


    return pd.DataFrame(rows)

def paired_gains(persons, metrics=("MAE", "RMSE")):
    rows = []


    for dataset, g in persons.groupby("dataset"):
        for baseline, candidate in COMPARISONS:
            a = g.loc[g["model"].eq(baseline)]
            b = g.loc[g["model"].eq(candidate)]


            a = a.set_index(["Fold", "subject"]).sort_index()
            b = b.set_index(["Fold", "subject"]).sort_index()


            pd.testing.assert_index_equal(a.index, b.index)


            if not len(a) or not a.index.is_unique:
                raise ValueError("Invalid paired person coverage.")


            if "n_samples" in a:
                np.testing.assert_array_equal(a["n_samples"], b["n_samples"])


            for metric in metrics:
                for idx in a.index:

                    x, z = float(a.loc[idx, metric]), float(b.loc[idx, metric])


                    rows.append({
                        "dataset": dataset,
                        "baseline": baseline,
                        "candidate": candidate,
                        "metric": metric,
                        "Fold": idx[0],
                        "subject": idx[1],
                        "baseline_value": x,
                        "candidate_value": z,
                        "gain": x - z
                    })


    return pd.DataFrame(rows)

def paired_intervals(gains):
    keys = ["dataset", "baseline", "candidate", "metric"]
    rows = []


    for identity, g in gains.groupby(keys):
        g = g.sort_values(["Fold", "subject"])


        if g["subject"].duplicated().any():
            raise ValueError("Repeated bootstrap person.")


        rows.append({
            **dict(zip(keys, identity)),
            "baseline_mean": float(g["baseline_value"].mean()),
            "candidate_mean": float(g["candidate_value"].mean()),
            **br.paired_bootstrap(g["gain"].to_numpy(float))
        })


    return pd.DataFrame(rows)

GAP_METRICS = ("MAE_gap", "RMSE_gap")




def build_gaps(train_persons, test_persons):
    keys = ["dataset", "model", "seed", "Fold"]


    train = (
        train_persons.groupby(keys)[["MAE", "RMSE"]]
        .mean().add_prefix("train_").reset_index()
    )


    result = test_persons.merge(
        train, on=keys, how="left", validate="one_to_one"
    )


    for metric in ("MAE", "RMSE"):
        result[f"{metric}_gap"] = (
            result[metric] - result[f"train_{metric}"]
        )


    if not np.isfinite(result[list(GAP_METRICS)]).all().all():
        raise ValueError("Invalid generalization gaps.")

    return result




def average_gaps(gaps):
    metrics = (
        "MAE", "RMSE", "train_MAE", "train_RMSE",
        "MAE_gap", "RMSE_gap"
    )


    return average_seeds(
        gaps, PERSON_KEYS, metrics, fixed=("n_samples",)
    )

def build_bins(train):
    reference = train.loc[
        train["model"].eq("branch_full") & train["seed"].eq(2026)
    ]


    definitions, rows = {}, []


    for (dataset, fold), g in reference.groupby(["dataset", "Fold"]):
        F = torch.as_tensor(
            g["force"].to_numpy(), dtype=torch.float32
        ).reshape(-1, 1)


        bins = fit_force_bins(F, dataset)
        definitions[(dataset, fold)] = bins


        serialized = {
            k: v.tolist() if torch.is_tensor(v) else v
            for k, v in bins.items()
        }

        rows.append({
            "dataset": dataset,
            "Fold": fold,
            "n_train": len(g),
            "force_bins": json.dumps(serialized, sort_keys=True)
        })


    return definitions, pd.DataFrame(rows)

def assign_bins(test, definitions):
    parts = []


    for identity, g in test.groupby(["dataset", "Fold"]):
        h = g.copy()


        F = torch.as_tensor(
            h["force"].to_numpy(), dtype=torch.float32
        ).reshape(-1, 1)


        h["force_bin"] = apply_force_bins(
            F, definitions[identity]
        ).cpu().numpy().reshape(-1)


        parts.append(h)


    result = pd.concat(parts, ignore_index=True)


    if len(result) != len(test):
        raise RuntimeError("Force-bin coverage changed.")


    return result

DRIFT_METRICS = (
    "mean_bin_abs_bias", "max_bin_abs_bias",
    "bias_range", "worst_bin_MAE", "worst_bin_RMSE"
)




def force_bin_metrics(samples):
    keys = ["dataset", "model", "seed", "Fold", "subject", "force_bin"]
    rows = []


    for identity, g in samples.groupby(keys):
        rows.append({
            **dict(zip(keys, identity)),
            "n_samples": len(g),
            "force_mean": float(g["force"].mean()),
            **error_metrics(g["y"], g["y_hat"])
        })


    result = pd.DataFrame(rows)


    if result["n_samples"].sum() != len(samples):
        raise ValueError("Incomplete force-bin coverage.")

    return result




def person_drift(bins):
    keys = ["dataset", "model", "seed", "Fold", "subject"]
    rows = []


    for identity, g in bins.groupby(keys):
        bias = g["bias"].to_numpy(float)


        rows.append({
            **dict(zip(keys, identity)),
            "n_samples": int(g["n_samples"].sum()),
            "n_force_bins": len(g),
            "n_singleton_bins": int(g["n_samples"].eq(1).sum()),
            "drift_identifiable": len(g) >= 2,
            "mean_bin_abs_bias": float(np.abs(bias).mean()),
            "max_bin_abs_bias": float(np.abs(bias).max()),
            "bias_range": float(np.ptp(bias)),
            "worst_bin_MAE": float(g["MAE"].max()),
            "worst_bin_RMSE": float(g["RMSE"].max())

        })


    return pd.DataFrame(rows)

def build_drift_reports(train, test):
    definitions, settings = build_bins(train)
    samples = assign_bins(test, definitions)


    bins = force_bin_metrics(samples)
    drift = person_drift(bins)


    averaged = average_seeds(
        drift, PERSON_KEYS, DRIFT_METRICS,
        fixed=("n_samples", "n_force_bins",
               "n_singleton_bins", "drift_identifiable")
    )


    averaged_bins = average_seeds(
        bins, PERSON_KEYS + ["force_bin"], METRICS,
        fixed=("n_samples", "force_mean")
    )


    gains = paired_gains(averaged, DRIFT_METRICS)


    return {

        "fold_force_bins": settings,
        "force_bin_samples": samples,
        "force_bin_metrics": bins,
        "subject_force_drift": drift,
        "seed_averaged_force_bin_metrics": averaged_bins,
        "seed_averaged_subject_force_drift": averaged,
        "macro_force_drift": macro_metrics(averaged, DRIFT_METRICS),
        "paired_drift_gains": gains,
        "paired_drift_intervals": paired_intervals(gains)
    }

def save_plot(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)




def model_ticks(ax):
    ax.set_xticks(
        np.arange(len(MODELS)),
        [LABELS[m] for m in MODELS],
        rotation=20, ha="right"
    )




def plot_macro(table, metrics, out, name):
    for dataset, g in table.groupby("dataset"):
        g = g.set_index("model").loc[list(MODELS)]


        fig, axes = plt.subplots(
            1, len(metrics), figsize=(5 * len(metrics), 5),
            squeeze=False
        )

        for ax, metric in zip(axes.flat, metrics):
            ax.bar(
                np.arange(len(MODELS)),
                g[f"{metric}_mean"],
                yerr=g[f"{metric}_SD"].fillna(0),
                capsize=3
            )


            model_ticks(ax)
            ax.set_ylabel(f"{metric.replace('_', ' ')} (pp)")
            ax.grid(axis="y", alpha=0.2)


            if metric.endswith("_gap"):
                ax.axhline(0, color="black", linestyle="--")


        fig.suptitle(f"{dataset.upper()}: {name.replace('_', ' ')}")
        save_plot(fig, out, f"{dataset}_{name}")

def plot_intervals(intervals, metrics, out, name):
    for dataset, g in intervals.groupby("dataset"):
        fig, axes = plt.subplots(
            1, len(metrics), figsize=(7 * len(metrics), 5),
            squeeze=False
        )


        for ax, metric in zip(axes.flat, metrics):
            h = g.loc[g["metric"].eq(metric)]
            h = h.set_index(["baseline", "candidate"])
            h = h.loc[list(COMPARISONS)]


            y = np.arange(len(h))


            ax.hlines(y, h["ci_lower"], h["ci_upper"])
            ax.scatter(h["mean_gain"], y, zorder=3)
            ax.axvline(0, color="black", linestyle="--")


            labels = [
                f"{LABELS[b]} vs {LABELS[a]}" for a, b in COMPARISONS

            ]


            ax.set_yticks(y, labels)
            ax.invert_yaxis()
            ax.set_xlabel(f"{metric.replace('_', ' ')} reduction (pp)")
            ax.grid(axis="x", alpha=0.2)


        fig.suptitle(f"{dataset.upper()}: Paired person-bootstrap 95% CIs")
        save_plot(fig, out, f"{dataset}_{name}")

def plot_subjects(persons, out):
    for dataset, g in persons.groupby("dataset"):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))


        for ax, metric in zip(axes, ("MAE", "RMSE")):
            for model in MODELS:
                h = g.loc[g["model"].eq(model)].sort_values("subject")


                ax.plot(
                    h["subject"].astype(str), h[metric],
                    marker="o", markersize=3, label=LABELS[model]
                )


            ax.set_xlabel("Subject")
            ax.set_ylabel(f"{metric} (pp)")
            ax.tick_params(axis="x", rotation=45)
            ax.grid(alpha=0.2)


        axes[0].legend(frameon=False, fontsize=8)
        save_plot(fig, out, f"{dataset}_subject_performance")

def force_profiles(bins):
    keys = ["dataset", "model", "force_bin"]


    return bins.groupby(keys, as_index=False).agg(
        bias_mean=("bias", "mean"),
        bias_SD=("bias", "std"),
        MAE_mean=("MAE", "mean"),
        MAE_SD=("MAE", "std"),
        n_subjects=("subject", "nunique"),
        n_samples=("n_samples", "sum")
    )




def plot_force_profiles(profiles, out):
    for dataset, g in profiles.groupby("dataset"):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))


        for ax, metric in zip(axes, ("bias", "MAE")):
            for model in MODELS:
                h = g.loc[g["model"].eq(model)].sort_values("force_bin")

                x = h["force_bin"].to_numpy(float)
                x = x * 0.2 if dataset == "cf" else x + 1


                ax.errorbar(
                    x, h[f"{metric}_mean"],
                    yerr=h[f"{metric}_SD"].fillna(0),
                    marker="o", capsize=2, label=LABELS[model]
                )


            ax.set_xlabel(
                "Nominal force (N)" if dataset == "cf"
                else "Training-relative force bin"
            )


            ax.set_ylabel(f"{metric} (pp)")
            ax.grid(alpha=0.2)


        axes[0].axhline(0, color="black", linestyle="--")
        axes[0].legend(frameon=False, fontsize=8)


        save_plot(fig, out, f"{dataset}_force_profiles")

def build_reports(tables):
    train = tables["train_predictions"]
    test = tables["predictions"]


    constant_train, constant_test = build_constants(train, test)


    train = pd.concat([train, constant_train], ignore_index=True)
    test = pd.concat([test, constant_test], ignore_index=True)


    persons = person_metrics(test)
    train_persons = person_metrics(train)


    averaged = average_seeds(
        persons, PERSON_KEYS, METRICS, fixed=("n_samples",)
    )


    gains = paired_gains(averaged)
    gaps = build_gaps(train_persons, persons)
    averaged_gaps = average_gaps(gaps)
    gap_gains = paired_gains(averaged_gaps, GAP_METRICS)


    reports = {

        "predictions": test,
        "train_predictions": train,
        "subject_metrics": persons,
        "train_subject_metrics": train_persons,
        "macro_metrics": macro_metrics(persons, include_seed=True),
        "seed_averaged_subject_metrics": averaged,
        "seed_averaged_macro_metrics": macro_metrics(averaged),
        "paired_subject_gains": gains,
        "paired_intervals": paired_intervals(gains),
        "train_test_gaps": gaps,
        "seed_averaged_train_test_gaps": averaged_gaps,
        "macro_train_test_gaps": macro_metrics(averaged_gaps, GAP_METRICS),
        "paired_gap_gains": gap_gains,
        "paired_gap_intervals": paired_intervals(gap_gains),
        "selected_params": tables["selected_params"],
        "run_provenance": tables["run_provenance"]
    }


    reports.update(build_drift_reports(train, test))

    reports["macro_force_bin_profiles"] = force_profiles(
        reports["seed_averaged_force_bin_metrics"]
    )


    return reports

def make_plots(reports, out):
    br.configure_plots()


    plot_macro(
        reports["seed_averaged_macro_metrics"],
        ("MAE", "RMSE"), out, "performance"
    )


    plot_intervals(
        reports["paired_intervals"],
        ("MAE", "RMSE"), out, "paired_gains"
    )


    plot_subjects(reports["seed_averaged_subject_metrics"], out)


    plot_macro(
        reports["macro_train_test_gaps"],
        GAP_METRICS, out, "generalization_gaps"
    )


    plot_intervals(
        reports["paired_gap_intervals"],
        GAP_METRICS, out, "paired_gap_gains"

    )


    plot_macro(
        reports["macro_force_drift"],
        ("bias_range", "worst_bin_MAE"),
        out, "force_drift"
    )


    plot_intervals(
        reports["paired_drift_intervals"],
        ("bias_range", "worst_bin_MAE"),
        out, "paired_drift_gains"
    )


    plot_force_profiles(reports["macro_force_bin_profiles"], out)

def save_settings(args):
    settings = {
        "force_root": str(args.root.resolve()),
        "reference_root": str(args.reference_root.resolve()),
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "comparisons": list(COMPARISONS),
        "constant_mean": "outer_training_row_mean",
        "constant_median": "outer_training_row_median",
        "seed_aggregation": "mean_metrics_within_person",
        "macro_aggregation": "equal_person",
        "bootstrap_unit": "paired_person",
        "n_bootstrap": 10000,
        "bootstrap_seed": 2026,
        "confidence_level": 0.95,
        "gain_definition": "baseline_minus_candidate",
        "gap_definition": "test_minus_training_person_macro",
        "cf_bins": "nominal_round_F_over_0.2",
        "wf_bins": "outer_training_force_quantiles"
    }

    settings.update({
        "singleton_bins_retained": True,
        "empty_bins_imputed": False,
        "rows_excluded": 0,
        "force_bins_recomputed_from_training": True,
        "matched_rows_and_splits": True,
        "float_identity": "exact_float32",
        "matched_selected_epochs_required": False,
        "matched_optimizer_steps_required": False,
        "matched_architecture": False,
        "reference_policy": "nested_selected_branch_modes",
        "ensemble_predictions": False,
        "model_retraining": False,
        "test_based_selection": False,
        "multiplicity_adjustment": False,
        "causal_interpretation": False
    })


    (args.out / "report_settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )

def main():
    args = parse_args()
    torch.set_num_threads(1)


    runs = discover_all(args)
    tables = load_runs(runs)


    validate_selections(tables["selected_params"])


    reports = build_reports(tables)


    args.out.mkdir(parents=True, exist_ok=False)


    for name, frame in reports.items():
        frame.to_csv(args.out / f"{name}.csv", index=False)


    save_settings(args)
    make_plots(reports, args.out)


    print("\nSeed-averaged equal-person performance:")
    print(reports["seed_averaged_macro_metrics"].round(4).to_string(index=False))

    print("\nPaired person-bootstrap comparisons:")
    print(reports["paired_intervals"].round(4).to_string(index=False))


    print("\nForce-dependent drift:")
    print(reports["macro_force_drift"].round(4).to_string(index=False))


    print(f"\nVerified trained-model runs: {len(runs)}")
    print("Excluded prediction rows: 0")
    print(f"Saved to: {args.out.resolve()}")




if __name__ == "__main__":
    main()

# Experimental protocol:
# - 4 trained models x 3 seeds = 12 runs per dataset.
# - Two additional training-only constant baselines.
# - Exact matching of train/test rows, labels, force and splits.
# - R identity checked only when both tables contain R.
# - Fixed parameters and epochs verified across seeds.
# - Metrics averaged across seeds within person.
# - Equal-person macro aggregation.
# - Paired person-bootstrap confidence intervals.
# - Positive gains favor the candidate.
# - All occupied force bins and singleton bins retained.
# - No artificial physical/residual metrics for ForceMLP.
# - Eight figures per dataset, each saved as PNG and PDF.

# Assumptions and limitations:
# - "Old force" means branch_force_only from reference-root.
# - Constant baselines use row means/medians, not subject means.
# - Reference runs must contain all three branch modes and seeds.
# - Recorded dataset/trainer hashes are compared across runs;
#   original source files are not independently rehashed here.
# - Bootstrap settings assume the existing branch_report defaults.
# - Force bins are recomputed, not checked against saved bin metadata.
# - Different architectures may have different selected budgets.
# - Smaller generalization gaps alone do not imply better accuracy.
# - A one-bin person has zero observed bias range by definition.
# - WF quantile bins are relative to each outer-training fold.
# - Reduced force drift does not establish causal correction.
# - Code has not been execution-tested.
