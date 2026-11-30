# branch_refit.py
import argparse
import json
from pathlib import Path


import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits


import branch_run as br
from ch5_core import load_trainer
from branch_grid import grid


SOURCE_SEED = 2026
REFIT_SEEDS = (2027, 2028)
MODES = ("full", "no_force", "force_only")

def parse_args():
    p = argparse.ArgumentParser()


    for key in ("source", "npz", "trainer", "out"):
        p.add_argument(f"--{key}", required=True, type=Path)


    p.add_argument("--dataset", required=True, choices=("cf", "wf"))
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--seed", required=True, type=int, choices=REFIT_SEEDS)


    return p.parse_args()




def load_source(args, data):
    settings = json.loads(
        (args.source / "settings.json").read_text(encoding="utf-8")
    )


    expected = {
        "family": "branch",
        "dataset": args.dataset,

        "mode": args.mode,
        "seed": SOURCE_SEED,
        "npz_sha256": br.file_hash(args.npz),
        "trainer_sha256": br.file_hash(args.trainer),
        "n_samples": len(data[0]),
        "n_subjects": len(np.unique(data[3])),
        "subjects": np.unique(data[3]).tolist(),
        "outer_cv": "LeaveOneGroupOut",
        "inner_cv": "GroupKFold(3)",
        "grid": grid(args.dataset)
    }


    for key, value in expected.items():
        if settings[key] != value:
            raise ValueError(f"Source settings mismatch: {key}")


    return settings

def read_source_tables(args):
    names = (
        "selected_params",
        "fold_assignments",
        "predictions",
        "summary_metrics"
    )


    tables = {}


    for name in names:
        df = pd.read_csv(args.source / f"{name}.csv")


        if df.empty:
            raise ValueError(f"Empty source table: {name}")


        for key, value in {
            "seed": SOURCE_SEED, "mode": args.mode,
            "dataset": args.dataset, "model": f"branch_{args.mode}"
        }.items():
            if not df[key].eq(value).all():
                raise ValueError(f"{name}: invalid {key}")

        tables[name] = df


    return tables




def validate_source(tables, data):
    br.validate_predictions(tables["predictions"], data)
    br.validate_assignments(tables["fold_assignments"], data)


    n = len(np.unique(data[3]))
    selected = tables["selected_params"]
    summary = tables["summary_metrics"]


    for df in (selected, summary):
        if len(df) != n or df["Fold"].duplicated().any():
            raise ValueError("Invalid source fold coverage.")


        if set(df["test_subject"]) != set(data[3]):
            raise ValueError("Invalid source subject coverage.")


    if set(selected["Fold"]) != set(summary["Fold"]):
        raise ValueError("Source fold mismatch.")

def recover_positions(rows, lookup):
    ids = rows["row_id"].to_numpy()


    if not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("Empty or duplicate split row IDs.")


    if not np.isin(ids, lookup.index).all():
        raise ValueError("Unknown split row IDs.")


    return lookup.loc[ids].to_numpy(dtype=np.int64)




def recover_split(assignments, entry, data, lookup):
    fold = int(entry["Fold"])
    rows = assignments.loc[assignments["Fold"].eq(fold)]


    tr = recover_positions(
        rows.loc[rows["role"].eq("outer_train")], lookup
    )
    te = recover_positions(
        rows.loc[rows["role"].eq("outer_test")], lookup
    )

    subject = data[3]
    br.validate_split(tr, te, subject)


    held = np.unique(subject[te])


    if len(held) != 1 or held[0] != entry["test_subject"]:
        raise ValueError("Held-out subject mismatch.")


    if len(tr) != entry["n_train"] or len(te) != entry["n_test"]:
        raise ValueError("Source split count mismatch.")


    np.testing.assert_array_equal(
        np.sort(np.r_[tr, te]), np.arange(len(subject))
    )


    return tr, te




def recover_params(entry, dataset):
    p = json.loads(entry["params"])
    index = int(entry["grid_index"])
    candidates = grid(dataset)

    if not 0 <= index < len(candidates):
        raise ValueError("Invalid source grid index.")


    if p != candidates[index]:
        raise ValueError("Source configuration mismatch.")


    epochs = int(entry["refit_epochs"])


    if not p["warm"] < epochs <= p["epochs"]:
        raise ValueError("Invalid source refit epoch count.")


    if epochs != entry["refit_epochs"]:
        raise ValueError("Noninteger source refit epochs.")


    if epochs != br.median_epoch([entry["median_best_epoch"]]):
        raise ValueError("Source median epoch mismatch.")


    return p, epochs

def build_selection(entry, meta, p, epochs):
    keys = (
        "mean_MAE", "mean_RMSE", "score",
        "median_best_epoch", "min_best_epoch",
        "max_best_epoch", "n_inner_folds", "n_inner_subjects"
    )


    return {
        **meta,
        **{key: entry[key] for key in keys},
        "grid_index": int(entry["grid_index"]),
        "params": br.encode_params(p),
        "refit_epochs": epochs,
        "selected": True,
        "source_seed": SOURCE_SEED,
        "source_grid_index": int(entry["grid_index"]),
        "source_refit_epochs": epochs,
        "source_params": entry["params"],
        "retuned": False
    }

def annotate_checkpoint(args, selected, entry):
    path = args.out / selected["model_path"]


    bundle = torch.load(
        path, map_location="cpu", weights_only=True
    )


    bundle.update({
        "source_run": str(args.source.resolve()),
        "source_seed": SOURCE_SEED,
        "source_grid_index": int(entry["grid_index"]),
        "source_refit_epochs": int(entry["refit_epochs"]),
        "source_params": json.loads(entry["params"]),
        "source_model_path": entry["model_path"],
        "retuned": False
    })


    torch.save(bundle, path)

def attach_source_predictions(pred, source, fold):
    old = source.loc[source["Fold"].eq(fold)].copy()


    if old["row_id"].duplicated().any():
        raise ValueError("Duplicate source predictions.")


    if set(old["row_id"]) != set(pred["row_id"]):
        raise ValueError("Source prediction coverage mismatch.")


    old = old.set_index("row_id").loc[pred["row_id"]]


    np.testing.assert_array_equal(old["subject"], pred["subject"])


    for key in ("y", "force", "R"):
        np.testing.assert_allclose(
            old[key], pred[key], atol=1e-6, rtol=0
        )


    pred = pred.copy()
    pred["y_hat_seed2026"] = old["y_hat"].to_numpy()

    pred["spo2_phys_seed2026"] = old["spo2_phys"].to_numpy()
    pred["prediction_difference"] = (
        pred["y_hat"] - pred["y_hat_seed2026"]
    )


    pred["phys_prediction_difference"] = (
        pred["spo2_phys"] - pred["spo2_phys_seed2026"]
    )


    return pred




def attach_source_metrics(summary, source, fold):
    old = source.loc[source["Fold"].eq(fold)]


    if len(old) != 1:
        raise ValueError("Invalid source summary row.")


    summary = summary.copy()


    for key in ("MAE", "RMSE", "phys_MAE", "phys_RMSE"):

        summary[f"source_{key}"] = float(old[key].iloc[0])
        summary[f"{key}_difference"] = (
            summary[key] - summary[f"source_{key}"]
        )


    summary["source_seed"] = SOURCE_SEED
    summary["retuned"] = False


    return summary

def refit_fold(trainer, data, entry, tables, lookup, args):
    fold = int(entry["Fold"])


    tr, te = recover_split(
        tables["fold_assignments"], entry, data, lookup
    )


    p, epochs = recover_params(entry, args.dataset)


    meta = br.metadata(args, fold, entry["test_subject"])
    selected = build_selection(entry, meta, p, epochs)


    result = br.refit_outer(
        trainer, data, meta, tr, te, p, selected, args
    )


    row = result["selected_params"].iloc[0].to_dict()


    annotate_checkpoint(args, row, entry)

    result["predictions"] = attach_source_predictions(
        result["predictions"], tables["predictions"], fold
    )


    result["summary_metrics"] = attach_source_metrics(
        result["summary_metrics"], tables["summary_metrics"], fold
    )


    selected_df = result["selected_params"]


    selected_df["source_run"] = str(args.source.resolve())
    selected_df["source_model_path"] = entry["model_path"]
    selected_df["source_history_path"] = entry["history_path"]
    selected_df["selection_policy"] = "fixed_seed2026_selection"
    selected_df["refit_policy"] = "fixed_seed2026_epochs"
    selected_df["source_inner_MAE"] = entry["mean_MAE"]
    selected_df["source_inner_RMSE"] = entry["mean_RMSE"]
    selected_df["source_inner_score"] = entry["score"]

    print(
        f"Seed {args.seed} | Fold {fold:03d} | "
        f"Subject {meta['test_subject']} | "
        f"Grid {selected['grid_index']} | "
        f"{p['schedule']} | Center={p['center']} | "
        f"Epochs={epochs} | "
        f"MAE={result['summary_metrics']['MAE'].iloc[0]:.4f}",
        flush=True
    )


    return result

def copy_assignments(source, args):
    df = source.copy()


    df["source_seed"] = SOURCE_SEED
    df["seed"] = args.seed


    df["assignment_provenance"] = np.where(
        df["inner_fold"].eq(0),
        "reused_outer_split",
        "source_inner_split_not_refitted"
    )


    return df




def validate_same_assignments(source, refit):
    keys = ["Fold", "inner_fold", "role", "row_id", "subject"]


    a = source[keys].sort_values(keys).reset_index(drop=True)
    b = refit[keys].sort_values(keys).reset_index(drop=True)


    pd.testing.assert_frame_equal(a, b, check_dtype=False)

def validate_fixed_selection(source, refit):
    a = source.set_index("Fold").sort_index()
    b = refit.set_index("Fold").sort_index()


    pd.testing.assert_index_equal(a.index, b.index)


    for key in ("grid_index", "refit_epochs", "test_subject",
                "n_train", "n_test"):
        np.testing.assert_array_equal(a[key], b[key])


    for fold in a.index:
        p = json.loads(a.loc[fold, "params"])
        q = json.loads(b.loc[fold, "params"])


        if p != q:
            raise ValueError(f"Fold {fold}: changed parameters.")


        epochs = int(a.loc[fold, "refit_epochs"])
        expected = min(epochs, p["warm"])
        expected += 2 * max(0, epochs - p["warm"])

        if b.loc[fold, "optimizer_steps"] != expected:
            raise ValueError(f"Fold {fold}: changed step budget.")


        if b.loc[fold, "epochs_run"] != epochs:
            raise ValueError(f"Fold {fold}: changed epoch count.")


        if b.loc[fold, "retuned"]:
            raise ValueError(f"Fold {fold}: unexpected retuning.")


        for key in ("force_bins", "centered_support"):
            old = json.loads(a.loc[fold, key])
            new = json.loads(b.loc[fold, key])


            if old != new:
                raise ValueError(f"Fold {fold}: changed {key}.")

def build_seed_comparison(summary):
    keys = ("MAE", "RMSE", "phys_MAE", "phys_RMSE")
    rows = []


    for key in keys:
        old = summary[f"source_{key}"].to_numpy(float)
        new = summary[key].to_numpy(float)
        difference = new - old


        rows.append({
            "dataset": summary["dataset"].iloc[0],
            "model": summary["model"].iloc[0],
            "mode": summary["mode"].iloc[0],
            "source_seed": SOURCE_SEED,
            "seed": int(summary["seed"].iloc[0]),
            "metric": key,
            "n_subjects": len(summary),
            "source_mean": float(old.mean()),
            "refit_mean": float(new.mean()),
            "mean_difference": float(difference.mean()),

            "SD_difference": float(difference.std(ddof=1)),
            "mean_abs_difference": float(np.abs(difference).mean()),
            "max_abs_difference": float(np.abs(difference).max())
        })


    return pd.DataFrame(rows)




def finalize(results, source, data, args):
    tables = br.combine_results(results)


    assignments = copy_assignments(
        source["fold_assignments"], args
    )


    tables["fold_assignments"] = assignments


    br.validate_predictions(tables["predictions"], data)
    br.validate_assignments(assignments, data)


    validate_same_assignments(source["fold_assignments"], assignments)

    validate_fixed_selection(
        source["selected_params"], tables["selected_params"]
    )


    subjects = tables["subject_metrics"]
    n_subjects = len(np.unique(data[3]))


    if len(subjects) != n_subjects or subjects["subject"].duplicated().any():
        raise ValueError("Incomplete refit subject coverage.")


    tables["macro_metrics"] = br.macro_metrics(subjects)
    tables["selection_frequency"] = br.selection_frequency(
        tables["selected_params"]
    )


    tables["seed_comparison"] = build_seed_comparison(
        tables["summary_metrics"]
    )


    tables["source_selected_params"] = source["selected_params"].copy()


    return tables

def save_settings(args, data, source_settings):
    br.save_settings(args, data)


    path = args.out / "settings.json"
    settings = json.loads(path.read_text(encoding="utf-8"))


    settings.update({
        "run_type": "fixed_seed_refit",
        "source_run": str(args.source.resolve()),
        "source_seed": SOURCE_SEED,
        "source_settings_sha256": br.file_hash(
            args.source / "settings.json"
        ),
        "source_selected_params_sha256": br.file_hash(
            args.source / "selected_params.csv"
        ),
        "source_assignments_sha256": br.file_hash(
            args.source / "fold_assignments.csv"
        ),
        "source_inner_cv": source_settings["inner_cv"],
        "inner_cv": None,

        "selection_metric": None,
        "early_stopping_metric": None,
        "selection_policy": "reuse_seed2026_selected_params",
        "refit_policy": "reuse_seed2026_refit_epochs",
        "retuned": False,
        "inner_fits_performed": 0,
        "outer_splits": "exact_saved_source_assignments"
    })


    path.write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )




def main():
    args = parse_args()


    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


    trainer = load_trainer(args.trainer)
    data = br.load_data(args.npz)

    settings = load_source(args, data)
    source = read_source_tables(args)


    validate_source(source, data)


    lookup = pd.Series(
        np.arange(len(data[4])), index=data[4]
    )


    entries = source["selected_params"].sort_values("Fold")


    args.out.mkdir(parents=True, exist_ok=False)
    save_settings(args, data, settings)


    results = []


    with threadpool_limits(limits=1):
        for entry in entries.to_dict("records"):
            result = refit_fold(
                trainer, data, entry, source, lookup, args
            )
            results.append(result)

            br.save_tables(br.combine_results(results), args.out)


    tables = finalize(results, source, data, args)
    br.save_tables(tables, args.out)


    print("\nMacro metrics:")
    print(tables["macro_metrics"].to_string(index=False))


    print("\nSeed comparison:")
    print(tables["seed_comparison"].to_string(index=False))


    print(f"\nCompleted outer refits: {len(results)}")
    print("Inner fits performed: 0")
    print(f"Saved to: {args.out.resolve()}")




def attach_source_predictions(pred, source, fold):
    old = source.loc[source["Fold"].eq(fold)].copy()


    if old["row_id"].duplicated().any():
        raise ValueError("Duplicate source predictions.")


    if set(old["row_id"]) != set(pred["row_id"]):
        raise ValueError("Source prediction coverage mismatch.")


    old = old.set_index("row_id").loc[pred["row_id"]]


    np.testing.assert_array_equal(old["subject"], pred["subject"])


    for key in ("y", "force", "R"):
        br.assert_float32_identity(
            old[key], pred[key], f"Fold {fold}: {key}"
        )


    pred = pred.copy()
    pred["y_hat_seed2026"] = old["y_hat"].to_numpy()

    pred["spo2_phys_seed2026"] = old["spo2_phys"].to_numpy()


    pred["prediction_difference"] = (
        pred["y_hat"] - pred["y_hat_seed2026"]
    )


    pred["phys_prediction_difference"] = (
        pred["spo2_phys"] - pred["spo2_phys_seed2026"]
    )


    return pred

if __name__ == "__main__":
    main()

# Integration notes:
# - Requires the latest branch_run.py with standalone file_hash().
# - Reuses branch_run.refit_outer() and its fixed-epoch fit logic.
# - Each invocation runs exactly one dataset/mode/seed combination.
# - No tuning, inner validation or source weight initialization.
# - Source inner metrics are retained as provenance only.
# - No new tuning.csv or tuning_inner_folds.csv is generated.
# - Native prediction bounds and parameter shapes are unchanged.
# - Dataset and trainer hashes must match the source experiment.
# - Saved force bins, support, epochs and step budgets must match.
# - Positive metric difference means the new seed performs worse.
# - Completed-fold CSVs are saved incrementally.
# - Resume is not implemented.
# - Code has not been execution-tested.
