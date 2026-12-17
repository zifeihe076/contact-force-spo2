# force_run.py
import argparse
import json
from pathlib import Path


import numpy as np
import pandas as pd
import torch


from force_data import load, file_hash
from force_fit import grid, fit, evaluate
from force_common import snapshot


SEEDS = (2026, 2027, 2028)
TUNE_SEED = 2026
MODEL = "force_mlp"
MODE = "force_only"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True, type=Path)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--dataset", required=True, choices=["cf", "wf"])
    p.add_argument("--out", required=True, type=Path)
    return p.parse_args()




def metadata(args, fold, held, seed):
    return {
        "family": "force_mlp",
        "dataset": args.dataset,
        "model": MODEL,
        "mode": MODE,
        "seed": int(seed),
        "Fold": int(fold),
        "test_subject": int(held)
    }

def encode_params(p):
    return json.dumps(p, sort_keys=True)




def median_epoch(values):
    values = np.asarray(values, dtype=float)


    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid inner epoch counts.")


    return int(np.floor(np.median(values) + 0.5))




def relative_path(path, out):
    return str(path.relative_to(out))

@torch.no_grad()
def predict(model, F):
    model.eval()
    F = torch.as_tensor(F, dtype=torch.float32).reshape(-1, 1)
    pred = model(F).cpu().numpy().reshape(-1)


    if len(pred) != len(F) or not np.isfinite(pred).all():
        raise FloatingPointError("Invalid ForceMLP predictions.")


    if (pred < model.spo2_min).any():
        raise ValueError("Prediction below native bound.")


    if (pred > model.spo2_max).any():
        raise ValueError("Prediction above native bound.")


    return pred

def metrics(y, pred):
    error = (
        np.asarray(pred, dtype=np.float64).reshape(-1)
        - np.asarray(y, dtype=np.float64).reshape(-1)
    )


    if not len(error) or not np.isfinite(error).all():
        raise ValueError("Invalid prediction errors.")


    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.square(error).mean())),
        "bias": float(error.mean())
    }




def person_metrics(y, pred, subject):
    y = np.asarray(y).reshape(-1)
    pred = np.asarray(pred).reshape(-1)
    rows = []

    for s in np.unique(subject):
        mask = subject == s


        rows.append({
            "subject": int(s),
            "n_samples": int(mask.sum()),
            **metrics(y[mask], pred[mask])
        })


    return pd.DataFrame(rows)




def macro_metrics(persons):
    if persons["subject"].duplicated().any():
        raise ValueError("Duplicate person in macro aggregation.")


    return {
        key: float(persons[key].mean())
        for key in ("MAE", "RMSE", "bias")
    }

def save_history(args, info, meta, index, inner_fold=0):
    folder = (
        args.out / f"seed_{meta['seed']}" / "histories"
        / f"fold_{meta['Fold']:03d}"
    )
    folder.mkdir(parents=True, exist_ok=True)


    stage = "inner" if inner_fold else "outer"
    path = folder / f"{stage}_grid_{index:02d}_inner_{inner_fold:02d}.csv"


    h = pd.DataFrame(info["history"])


    for key, value in meta.items():
        h[key] = value


    h["grid_index"] = index
    h["inner_fold"] = inner_fold
    h["params"] = encode_params(info["params"])
    h.to_csv(path, index=False)


    return relative_path(path, args.out)

def evaluate_inner(args, data, split, meta, index, inner_fold, p):
    _, F, y, subject, _ = data
    tr, va = split


    model, info = fit(
        F, y, subject, tr, va, p, TUNE_SEED
    )


    pred = predict(model, F[va])
    persons = person_metrics(y[va], pred, subject[va])
    scores = macro_metrics(persons)


    np.testing.assert_allclose(
        scores["RMSE"], info["val_RMSE"], atol=1e-6, rtol=1e-6
    )


    path = save_history(args, info, meta, index, inner_fold)


    row = {
        **meta,
        "grid_index": index,

        "inner_fold": inner_fold,
        "params": encode_params(p),
        "n_train": len(tr),
        "n_val": len(va),
        "n_val_subjects": len(persons),
        "val_MAE": scores["MAE"],
        "val_RMSE": scores["RMSE"],
        "score": scores["MAE"] + scores["RMSE"],
        "best_epoch": info["best_epoch"],
        "epochs_run": info["epochs_run"],
        "optimizer_steps": info["optimizer_steps"],
        "early_stopped": info["early_stopped"],
        "history_path": path
    }


    for key, value in meta.items():
        persons[key] = value


    persons["grid_index"] = index
    persons["inner_fold"] = inner_fold


    return row, persons

def evaluate_candidate(args, data, inner, meta, index, p):
    rows, frames = [], []


    for inner_fold, split in sorted(inner.items()):
        row, persons = evaluate_inner(
            args, data, split, meta, index, inner_fold, p
        )


        rows.append(row)
        frames.append(persons)


    persons = pd.concat(frames, ignore_index=True)
    scores = macro_metrics(persons)


    expected = np.unique(np.concatenate([
        data[3][va] for _, va in inner.values()
    ]))


    np.testing.assert_array_equal(
        np.sort(persons["subject"]), expected
    )

    epochs = [r["best_epoch"] for r in rows]


    candidate = {
        **meta,
        "grid_index": index,
        "params": encode_params(p),
        "mean_MAE": scores["MAE"],
        "mean_RMSE": scores["RMSE"],
        "score": scores["MAE"] + scores["RMSE"],
        "median_best_epoch": float(np.median(epochs)),
        "refit_epochs": median_epoch(epochs),
        "min_best_epoch": min(epochs),
        "max_best_epoch": max(epochs),
        "n_inner_folds": len(rows),
        "n_inner_subjects": len(persons),
        "selected": False
    }


    return candidate, rows, persons

def tune_outer(args, data, inner, fold, held):
    meta = metadata(args, fold, held, TUNE_SEED)
    candidates, inner_rows, inner_persons = [], [], []


    if sorted(inner) != [1, 2, 3]:
        raise ValueError("Expected three saved inner folds.")


    for index, p in enumerate(grid(args.dataset)):
        candidate, rows, persons = evaluate_candidate(
            args, data, inner, meta, index, p
        )


        candidates.append(candidate)
        inner_rows.extend(rows)
        inner_persons.append(persons)


    winner = min(
        candidates, key=lambda r: (r["score"], r["grid_index"])
    )
    winner["selected"] = True

    print(
        f"Fold {fold:03d}: selected grid={winner['grid_index']}, "
        f"epochs={winner['refit_epochs']}, "
        f"inner score={winner['score']:.4f}",
        flush=True
    )


    return {
        "selection": winner.copy(),
        "tuning": pd.DataFrame(candidates),
        "inner_metrics": pd.DataFrame(inner_rows),
        "inner_subject_metrics": pd.concat(
            inner_persons, ignore_index=True
        )
    }

def build_predictions(data, indices, pred, meta, split):
    _, F, y, subject, row_id = data


    target = y[indices].reshape(-1)


    frame = pd.DataFrame({
        "row_id": row_id[indices],
        "subject": subject[indices],
        "force": F[indices].reshape(-1),
        "y": target,
        "y_hat": pred,
        "error": pred.astype(float) - target.astype(float),
        "split": split
    })


    for key, value in meta.items():
        frame[key] = value


    return frame

def save_checkpoint(args, model, info, data, tr, te, meta, selection):
    folder = args.out / f"seed_{meta['seed']}" / "models" / MODEL
    folder.mkdir(parents=True, exist_ok=True)


    path = folder / f"fold_{meta['Fold']:03d}.pt"
    subject, row_id = data[3], data[4]


    checkpoint = {
        "state_dict": snapshot(model),
        "metadata": dict(meta),
        "params": dict(info["params"]),
        "grid_index": int(selection["grid_index"]),
        "refit_epochs": int(selection["refit_epochs"]),
        "epochs_run": int(info["epochs_run"]),
        "optimizer_steps": int(info["optimizer_steps"]),
        "train_row_ids": torch.as_tensor(row_id[tr]).long(),
        "test_row_ids": torch.as_tensor(row_id[te]).long(),
        "train_subjects": sorted(map(int, np.unique(subject[tr]))),
        "test_subject": int(meta["test_subject"]),

        "force_mean": float(model.force_mean.item()),
        "force_std": float(model.force_std.item()),
        "prediction_clip": [model.spo2_min, model.spo2_max],
        "npz_sha256": file_hash(args.npz),
        "source_run": str(args.source.resolve()),
        "source_seed": TUNE_SEED,
        "selection_seed": TUNE_SEED,
        "training_method": "force_mlp",
        "n_parameters": info["n_parameters"]
    }


    torch.save(checkpoint, path)


    return relative_path(path, args.out)

def validate_refit(info, p, epochs):
    expected = min(epochs, p["warm"])
    expected += 2 * max(0, epochs - p["warm"])


    if info["epochs_run"] != epochs or info["best_epoch"] != epochs:
        raise RuntimeError("Fixed refit epoch mismatch.")


    if info["optimizer_steps"] != expected:
        raise RuntimeError("Fixed refit optimizer-step mismatch.")


    if info["supervised_optimizer_steps"] != expected:
        raise RuntimeError("Expected exclusively supervised updates.")


    if info["n_val"] != 0 or info["early_stopped"]:
        raise RuntimeError("Unexpected validation during refit.")


    if info["params"] != p:
        raise RuntimeError("Refit configuration changed.")

def refit_outer(args, data, split, fold, selection, seed):
    _, F, y, subject, _ = data
    tr, te, held = split


    meta = metadata(args, fold, held, seed)
    p = json.loads(selection["params"])
    epochs = int(selection["refit_epochs"])
    index = int(selection["grid_index"])


    if p != grid(args.dataset)[index]:
        raise ValueError("Selected configuration mismatch.")


    model, info = fit(
        F, y, subject, tr, None, p, seed, epochs=epochs
    )


    validate_refit(info, p, epochs)


    train_pred = predict(model, F[tr])
    test_pred = predict(model, F[te])

    train_persons = person_metrics(y[tr], train_pred, subject[tr])
    test_persons = person_metrics(y[te], test_pred, subject[te])


    train_scores = macro_metrics(train_persons)
    test_scores = macro_metrics(test_persons)


    history_path = save_history(args, info, meta, index)


    model_path = save_checkpoint(
        args, model, info, data, tr, te, meta, selection
    )


    selected = {
        **selection,
        **meta,
        "selection_seed": TUNE_SEED,
        "retuned": False,
        "n_train": len(tr),
        "n_test": len(te),
        "epochs_run": info["epochs_run"],
        "optimizer_steps": info["optimizer_steps"],

        "n_parameters": info["n_parameters"],
        "force_mean": info["force_mean"],
        "force_std": info["force_std"],
        "history_path": history_path,
        "model_path": model_path,
        "epoch_policy": "seed2026_inner_median"
    }


    summary = {
        **meta,
        **test_scores,
        "NTrain": len(tr),
        "NTest": len(te),
        "grid_index": index,
        "refit_epochs": epochs,
        "optimizer_steps": info["optimizer_steps"],
        "inner_MAE": selection["mean_MAE"],
        "inner_RMSE": selection["mean_RMSE"],
        **{f"train_{k}": v for k, v in train_scores.items()}
    }

    for key in ("MAE", "RMSE"):
        summary[f"{key}_gap"] = test_scores[key] - train_scores[key]


    for frame in (train_persons, test_persons):
        for key, value in meta.items():
            frame[key] = value


        frame["grid_index"] = index


    return {
        "predictions": build_predictions(
            data, te, test_pred, meta, "test"
        ),
        "train_predictions": build_predictions(
            data, tr, train_pred, meta, "train"
        ),
        "subject_metrics": test_persons,
        "train_subject_metrics": train_persons,
        "selected_params": pd.DataFrame([selected]),
        "summary_metrics": pd.DataFrame([summary])
    }

def assignment_frame(data, indices, meta, role, inner_fold):
    subject, row_id = data[3], data[4]


    frame = pd.DataFrame({
        "row_id": row_id[indices],
        "subject": subject[indices],
        "role": role,
        "inner_fold": inner_fold
    })


    for key, value in meta.items():
        frame[key] = value


    frame["source_seed"] = TUNE_SEED
    frame["assignment_provenance"] = (
        "reused_outer_split" if inner_fold == 0
        else "reused_inner_split"
    )


    return frame

def build_assignments(args, data, outer, inner, seed):
    frames = []


    for fold, (tr, te, held) in sorted(outer.items()):
        meta = metadata(args, fold, held, seed)


        frames.extend([
            assignment_frame(data, tr, meta, "outer_train", 0),
            assignment_frame(data, te, meta, "outer_test", 0)
        ])


        for index, (a, b) in sorted(inner[fold].items()):
            frames.extend([
                assignment_frame(data, a, meta, "inner_train", index),
                assignment_frame(data, b, meta, "inner_val", index)
            ])


    return pd.concat(frames, ignore_index=True)

def combine_results(results):
    return {
        key: pd.concat(
            [result[key] for result in results], ignore_index=True
        )
        for key in results[0]
    }




def validate_predictions(tables, data, outer):
    _, F, y, subject, row_id = data
    lookup = pd.Index(row_id)


    for name, split_index in (
        ("predictions", 1), ("train_predictions", 0)
    ):
        df = tables[name]


        if df.duplicated(["Fold", "row_id"]).any():
            raise ValueError(f"Duplicate prediction rows: {name}")


        if set(df["Fold"]) != set(outer):
            raise ValueError(f"Incomplete prediction folds: {name}")

        for fold, g in df.groupby("Fold"):
            pos = lookup.get_indexer(g["row_id"])


            if (pos < 0).any():
                raise ValueError("Unknown prediction row ID.")


            np.testing.assert_array_equal(
                np.sort(pos), np.sort(outer[fold][split_index])
            )
            np.testing.assert_array_equal(g["subject"], subject[pos])
            np.testing.assert_array_equal(
                g["y"].to_numpy(np.float32), y[pos].reshape(-1)
            )
            np.testing.assert_array_equal(
                g["force"].to_numpy(np.float32), F[pos].reshape(-1)
            )


            if not np.isfinite(g["y_hat"]).all():
                raise ValueError("Nonfinite prediction values.")

    np.testing.assert_array_equal(
        np.sort(tables["predictions"]["row_id"]),
        np.sort(row_id)
    )

def validate_selections(selected, reference):
    if selected["Fold"].duplicated().any():
        raise ValueError("Duplicate selected folds.")


    if set(selected["Fold"]) != set(reference):
        raise ValueError("Incomplete selected folds.")


    for _, row in selected.iterrows():
        source = reference[int(row["Fold"])]


        for key in ("grid_index", "refit_epochs", "params"):
            if row[key] != source[key]:
                raise ValueError(f"Changed fixed selection: {key}")


        if int(row["selection_seed"]) != TUNE_SEED:
            raise ValueError("Unexpected selection seed.")

def build_macro(persons):
    keys = ["dataset", "model", "mode", "seed"]
    rows = []


    for identity, g in persons.groupby(keys):
        row = {
            **dict(zip(keys, identity)),
            "n_subjects": len(g),
            "n_samples": int(g["n_samples"].sum()),
            **macro_metrics(g)
        }


        for metric in ("MAE", "RMSE", "bias"):
            row[f"{metric}_SD"] = float(g[metric].std(ddof=1))


        rows.append(row)


    return pd.DataFrame(rows)

def selection_frequency(selected):
    result = (
        selected.groupby(["grid_index", "params"])
        .size().rename("n_folds").reset_index()
    )


    result["fraction"] = result["n_folds"] / len(selected)


    return result




def save_tables(folder, tables):
    folder.mkdir(parents=True, exist_ok=True)


    for name, frame in tables.items():
        frame.to_csv(folder / f"{name}.csv", index=False)

def save_settings(args, seed, data, outer, selected):
    folder = args.out / f"seed_{seed}"


    settings = {
        "family": "force_mlp",
        "dataset": args.dataset,
        "model": MODEL,
        "mode": MODE,
        "seed": seed,
        "npz_path": str(args.npz.resolve()),
        "npz_sha256": file_hash(args.npz),
        "source_run": str(args.source.resolve()),
        "source_seed": TUNE_SEED,
        "selection_seed": TUNE_SEED,
        "n_samples": len(data[3]),
        "n_subjects": len(np.unique(data[3])),
        "n_outer_fits": len(outer),
        "n_inner_fits": 12 * len(outer) if seed == TUNE_SEED else 0,
        "grid": grid(args.dataset),
        "retuned": False,

        "tuning_performed": seed == TUNE_SEED,
        "selection_policy": "inner_macro_MAE_plus_RMSE",
        "epoch_policy": "median_inner_best_epoch_half_up",
        "split_policy": "exact_source_assignments",
        "fixed_outer_refit": True,
        "test_selection": False,
        "supervision": "subject_balanced_huber",
        "inputs": ["force"],
        "ppg_inputs": False,
        "warmup_steps_per_epoch": 1,
        "post_warmup_steps_per_epoch": 2,
        "all_updates_supervised": True,
        "source_hashes": {
            name: file_hash(args.source / name)
            for name in (
                "settings.json", "fold_assignments.csv",
                "selected_params.csv", "predictions.csv",
                "train_predictions.csv"
            )
        }
    }

    settings["refit_epochs_by_fold"] = {
        str(fold): int(row["refit_epochs"])
        for fold, row in selected.items()
    }


    (folder / "settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )

def tune_all(args, data, outer, inner):
    selections = {}
    results = []


    for fold, (_, _, held) in sorted(outer.items()):
        result = tune_outer(
            args, data, inner[fold], fold, held
        )


        selections[fold] = result["selection"]
        results.append(result)


    tables = {
        key: pd.concat(
            [r[key] for r in results], ignore_index=True
        )
        for key in ("tuning", "inner_metrics", "inner_subject_metrics")
    }


    if len(tables["tuning"]) != 4 * len(outer):
        raise RuntimeError("Incomplete tuning coverage.")

    if len(tables["inner_metrics"]) != 12 * len(outer):
        raise RuntimeError("Incorrect inner fit count.")


    save_tables(args.out / f"seed_{TUNE_SEED}", tables)


    return selections

def run_seed(args, data, outer, inner, selections, seed):
    results = []


    for fold, split in sorted(outer.items()):
        result = refit_outer(
            args, data, split, fold, selections[fold], seed
        )
        results.append(result)


        print(
            f"Seed={seed} | Fold={fold:03d} | "
            f"Grid={selections[fold]['grid_index']} | "
            f"Epochs={selections[fold]['refit_epochs']}",
            flush=True
        )


    tables = combine_results(results)


    validate_predictions(tables, data, outer)
    validate_selections(tables["selected_params"], selections)

    tables["fold_assignments"] = build_assignments(
        args, data, outer, inner, seed
    )


    tables["macro_metrics"] = build_macro(tables["subject_metrics"])
    tables["selection_frequency"] = selection_frequency(
        tables["selected_params"]
    )


    save_tables(args.out / f"seed_{seed}", tables)
    save_settings(args, seed, data, outer, selections)


    return tables

def average_seeds(persons):
    keys = ["dataset", "model", "mode", "Fold", "subject"]
    rows = []


    for identity, g in persons.groupby(keys):
        if sorted(g["seed"].tolist()) != list(SEEDS):
            raise ValueError(f"Incomplete seed coverage: {identity}")


        if g["n_samples"].nunique() != 1:
            raise ValueError("Changed person sample count.")


        row = {
            **dict(zip(keys, identity)),
            "n_samples": int(g["n_samples"].iloc[0]),
            "n_seeds": len(g)
        }


        for metric in ("MAE", "RMSE", "bias"):
            row[metric] = float(g[metric].mean())
            row[f"{metric}_seed_SD"] = float(g[metric].std(ddof=1))

        rows.append(row)


    return pd.DataFrame(rows)




def averaged_macro(persons):
    scores = macro_metrics(persons)


    return pd.DataFrame([{
        "dataset": persons["dataset"].iloc[0],
        "model": MODEL,
        "mode": MODE,
        "n_subjects": len(persons),
        "n_samples": int(persons["n_samples"].sum()),
        "n_seeds": len(SEEDS),
        **scores,
        **{
            f"{k}_SD": float(persons[k].std(ddof=1))
            for k in ("MAE", "RMSE", "bias")
        }
    }])

def finalize(args, results):
    persons = pd.concat(
        [r["subject_metrics"] for r in results], ignore_index=True
    )


    averaged = average_seeds(persons)
    macro = averaged_macro(averaged)


    tables = {
        "subject_metrics": persons,
        "seed_averaged_subject_metrics": averaged,
        "seed_averaged_macro_metrics": macro
    }


    for key in (
        "predictions", "train_predictions", "selected_params",
        "summary_metrics", "macro_metrics", "fold_assignments"
    ):
        tables[key] = pd.concat(
            [r[key] for r in results], ignore_index=True
        )

    save_tables(args.out, tables)


    print("\nPer-seed macro metrics:")
    print(tables["macro_metrics"].round(4).to_string(index=False))


    print("\nSeed-averaged equal-person metrics:")
    print(macro.round(4).to_string(index=False))

def main():
    args = parse_args()


    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


    data, outer, inner = load(
        args.npz, args.source, args.dataset
    )


    args.out.mkdir(parents=True, exist_ok=False)


    selections = tune_all(args, data, outer, inner)
    results = []


    for seed in SEEDS:
        results.append(run_seed(
            args, data, outer, inner, selections, seed
        ))


    finalize(args, results)

    print(f"\nInner fits: {12 * len(outer)}")
    print(f"Outer fits: {len(SEEDS) * len(outer)}")
    print("Additional tuning for seeds 2027/2028: 0")
    print(f"Saved to: {args.out.resolve()}")




if __name__ == "__main__":
    main()

# Implementation notes:
# - All three seeds execute through one CLI invocation.
# - Only seed 2026 performs hyperparameter tuning.
# - Four candidates x three saved inner folds per outer fold.
# - Selection uses equal-person inner MAE + RMSE.
# - Ties favor the smaller grid index.
# - Refit epochs use the candidate's median inner best epoch.
# - Seeds 2027/2028 reuse parameters, epochs and splits unchanged.
# - Every outer refit starts from fresh weights.
# - No validation inputs during outer refits.
# - No test-based hyperparameter or epoch selection.
# - All optimizer updates are supervised.
# - Seed aggregation averages metrics, not predictions.
# - Checkpoints include training-only normalization buffers.
# - No PPG, R, physical predictions or residual predictions are used.

# Limitations:
# - Uses force_data.load() for source hash and leakage verification.
# - Assumes the previously defined force_fit API and metadata.
# - Uses a distinct force_mlp model identity.
# - Reports requiring physical components need a separate loader.
# - Inner tuning results are saved only under seed_2026.
# - All seeds run sequentially on one CPU thread.
# - Existing output directories are rejected to prevent overwriting.
# - Automatic resume after interrupted execution is not implemented.
# - Matching update schedules does not guarantee identical selected
#   epoch counts or computational costs across model architectures.
# - Code has not been execution-tested.
