# branch_run.py
import argparse
import json
from pathlib import Path


import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from threadpoolctl import threadpool_limits


from cf_data import load_cf
from ch5_core import load_trainer
import hashlib
from pathlib import Path




def file_hash(path):
    digest = hashlib.sha256()


    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)


    return digest.hexdigest()
from branch_fit import fit_once, evaluate
from branch_grid import grid


MODES = ("full", "no_force", "force_only")
N_INNER = 3

def parse_args():
    p = argparse.ArgumentParser()


    for key in ("npz", "trainer", "out"):
        p.add_argument(f"--{key}", required=True, type=Path)


    p.add_argument("--dataset", required=True, choices=("cf", "wf"))
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--seed", type=int, default=2026)


    return p.parse_args()




def load_data(path):
    raw, F, y, subject, row_id = load_cf(path)


    raw = raw.astype(np.float32)
    F = F.astype(np.float32).reshape(-1, 1)
    y = y.astype(np.float32).reshape(-1, 1)

    if len(np.unique(subject)) < N_INNER + 1:
        raise ValueError("Insufficient subjects for nested CV.")


    if len(np.unique(row_id)) != len(raw):
        raise ValueError("Invalid row IDs.")


    return raw, F, y, subject, row_id




def validate_split(tr, te, subject):
    if not len(tr) or not len(te):
        raise ValueError("Empty split.")


    if np.intersect1d(tr, te).size:
        raise ValueError("Row leakage.")


    if np.intersect1d(subject[tr], subject[te]).size:
        raise ValueError("Subject leakage.")

def outer_splits(data):
    raw, _, _, subject, _ = data


    for fold, (tr, te) in enumerate(
        LeaveOneGroupOut().split(raw, groups=subject), start=1
    ):
        validate_split(tr, te, subject)


        held = np.unique(subject[te])
        if len(held) != 1:
            raise ValueError("Invalid outer LOSO split.")


        yield fold, tr, te




def inner_splits(data, outer_train):
    raw, _, _, subject, _ = data
    splitter = GroupKFold(n_splits=N_INNER)
    splits = []

    for fold, (a, b) in enumerate(splitter.split(
        raw[outer_train], groups=subject[outer_train]
    ), start=1):
        tr, va = outer_train[a], outer_train[b]


        validate_split(tr, va, subject)
        splits.append((fold, tr, va))


    coverage = np.concatenate([va for _, _, va in splits])


    np.testing.assert_array_equal(
        np.sort(coverage), np.sort(outer_train)
    )


    return splits




def metadata(args, fold, held):
    return {
        "family": "branch",
        "dataset": args.dataset,

        "model": f"branch_{args.mode}",
        "mode": args.mode,
        "view": args.mode,
        "seed": args.seed,
        "Fold": fold,
        "test_subject": int(held)
    }




def assignment_rows(data, meta, ids, role, inner_fold=0):
    _, _, _, subject, row_id = data


    return [
        {
            **meta, "inner_fold": inner_fold, "role": role,
            "row_id": int(row_id[i]), "subject": int(subject[i])
        }
        for i in ids
    ]

def build_assignments(data, meta, tr, te, splits):
    rows = assignment_rows(data, meta, tr, "outer_train")
    rows += assignment_rows(data, meta, te, "outer_test")


    for inner_fold, a, b in splits:
        rows += assignment_rows(
            data, meta, a, "inner_train", inner_fold
        )
        rows += assignment_rows(
            data, meta, b, "inner_val", inner_fold
        )


    return rows




def encode_params(p):
    return json.dumps(p, sort_keys=True)




def median_epoch(epochs):
    return int(np.floor(np.median(epochs) + 0.5))

@torch.no_grad()
def predict(model, raw, F):
    model.eval()
    outputs = model(raw, F)


    result = {}


    for key in ("y", "spo2_phys", "delta", "r_corr"):
        x = outputs[key].detach().cpu().numpy().reshape(-1)


        if len(x) != len(raw) or not np.isfinite(x).all():
            raise ValueError(f"Invalid prediction: {key}")


        result[key] = x


    lo = float(model.cfg.spo2_min)
    hi = float(model.cfg.spo2_max)


    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("Invalid native bounds.")

    if np.any(result["y"] < lo - 1e-6):
        raise ValueError("Prediction below native bound.")


    if np.any(result["y"] > hi + 1e-6):
        raise ValueError("Prediction above native bound.")


    return result




def metrics(y, pred):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)


    # Out-of-place subtraction: never modifies either input.
    error = pred - y


    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean())
    }

def subject_scores(y, pred, subject):
    rows = []


    for s in np.unique(subject):
        mask = subject == s


        rows.append({
            "subject": int(s),
            "n_samples": int(mask.sum()),
            **metrics(y[mask], pred["y"][mask]),
            **{
                f"phys_{k}": v for k, v in
                metrics(y[mask], pred["spo2_phys"][mask]).items()
            }
        })


    return pd.DataFrame(rows)




def macro_scores(rows):
    columns = ("MAE", "RMSE", "bias", "phys_MAE", "phys_RMSE")
    return {key: float(rows[key].mean()) for key in columns}

def save_history(out, meta, info, index, inner_fold=0):
    folder = out / "histories" / f"fold_{meta['Fold']:03d}"
    folder.mkdir(parents=True, exist_ok=True)


    stage = "inner" if inner_fold else "outer"
    path = folder / f"{stage}_grid_{index:02d}_inner_{inner_fold:02d}.csv"


    df = pd.DataFrame(info["history"])


    for key, value in meta.items():
        df[key] = value


    df["grid_index"] = index
    df["inner_fold"] = inner_fold
    df["params"] = encode_params(info["params"])
    df["stage"] = stage
    df.to_csv(path, index=False)


    return str(path.relative_to(out))

def evaluate_inner(trainer, data, meta, split, p, index, out):
    raw, F, y, subject, _ = data
    inner_fold, tr, va = split


    model, info = fit_once(
        trainer, raw, F, y, subject, tr, va, p,
        meta["seed"], meta["mode"]
    )


    pred = predict(model, raw[va], F[va])
    scores = subject_scores(y[va], pred, subject[va])
    macro = macro_scores(scores)


    for key in ("MAE", "RMSE"):
        np.testing.assert_allclose(
            macro[key], info[f"val_{key}"], atol=1e-6, rtol=1e-6
        )


    if not p["warm"] < info["best_epoch"] <= p["epochs"]:
        raise ValueError("Invalid selected epoch.")

    history = save_history(out, meta, info, index, inner_fold)


    row = {
        **meta, "grid_index": index, "inner_fold": inner_fold,
        "params": encode_params(p),
        "val_subjects": json.dumps(np.unique(subject[va]).tolist()),
        "n_train": len(tr), "n_val": len(va),
        "n_val_subjects": len(scores),
        **macro, "score": macro["MAE"] + macro["RMSE"],
        "best_epoch": info["best_epoch"],
        "epochs_run": info["epochs_run"],
        "optimizer_steps": info["optimizer_steps"],
        "early_stopped": info["early_stopped"],
        "force_bins": json.dumps(info["force_bins"]),
        "centered_support": json.dumps(info["centered_support"]),
        "history_path": history
    }


    scores = scores.assign(**meta, grid_index=index, inner_fold=inner_fold)
    return row, scores

def evaluate_candidate(trainer, data, meta, splits, p, index, out):
    rows, subjects = [], []


    for split in splits:
        row, scores = evaluate_inner(
            trainer, data, meta, split, p, index, out
        )


        rows.append(row)
        subjects.append(scores)


    subject_df = pd.concat(subjects, ignore_index=True)


    if subject_df["subject"].duplicated().any():
        raise ValueError("Repeated inner validation subject.")


    macro = macro_scores(subject_df)
    epochs = [r["best_epoch"] for r in rows]


    summary = {
        **meta, "grid_index": index, "params": encode_params(p),

        "mean_MAE": macro["MAE"],
        "mean_RMSE": macro["RMSE"],
        "score": macro["MAE"] + macro["RMSE"],
        "median_best_epoch": float(np.median(epochs)),
        "refit_epochs": median_epoch(epochs),
        "min_best_epoch": min(epochs),
        "max_best_epoch": max(epochs),
        "n_inner_folds": len(rows),
        "n_inner_subjects": len(subject_df),
        "selected": False
    }


    return summary, rows, subject_df




def tune_model(trainer, data, meta, splits, out):
    candidates = grid(meta["dataset"])
    summaries, inner_rows, subjects = [], [], []

    for index, p in enumerate(candidates):
        summary, rows, scores = evaluate_candidate(
            trainer, data, meta, splits, p, index, out
        )


        summaries.append(summary)
        inner_rows.extend(rows)
        subjects.append(scores)


    selected = min(
        summaries, key=lambda r: (r["score"], r["grid_index"])
    )


    selected["selected"] = True


    for row in inner_rows:
        row["selected"] = row["grid_index"] == selected["grid_index"]


    subject_df = pd.concat(subjects, ignore_index=True)
    subject_df["selected"] = subject_df["grid_index"].eq(
        selected["grid_index"]
    )

    return (
        selected, candidates[selected["grid_index"]],
        summaries, inner_rows, subject_df
    )

def snapshot(model):
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }




def save_checkpoint(model, data, meta, tr, te, p, selected, info, args):
    _, _, _, subject, row_id = data


    folder = args.out / "models" / meta["model"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"fold_{meta['Fold']:03d}.pt"


    normalization = {
        key: getattr(model, key).detach().cpu().clone()
        for key in ("phys_mean", "phys_std", "force_mean", "force_std")
    }


    state = snapshot(model)

    bundle = {
        "state_dict": state,
        "metadata": meta,
        "params": p,
        "grid_index": selected["grid_index"],
        "refit_epochs": info["best_epoch"],
        "optimizer_steps": info["optimizer_steps"],
        "train_row_ids": torch.as_tensor(row_id[tr]),
        "test_row_ids": torch.as_tensor(row_id[te]),
        "train_subjects": np.unique(subject[tr]).tolist(),
        "test_subject": meta["test_subject"],
        "normalization": normalization,
        "force_bins": info["force_bins"],
        "centered_support": info["centered_support"],
        "prediction_clip": [
            float(model.cfg.spo2_min), float(model.cfg.spo2_max)
        ],
        "trainer_path": str(args.trainer.resolve()),
        "trainer_sha256": file_hash(args.trainer),
        "npz_sha256": file_hash(args.npz),

        "experiment_name": model.cfg.experiment_name,
        "phys_weight_ema": float(p["phys"])
    }


    torch.save(bundle, path)


    return str(path.relative_to(args.out))




def build_predictions(data, meta, ids, pred, role):
    raw, F, y, subject, row_id = data


    return pd.DataFrame({
        **meta,
        "row_id": row_id[ids],
        "subject": subject[ids],
        "force": F[ids].reshape(-1),
        "R": raw[ids, 4],
        "y": y[ids].reshape(-1),
        "y_hat_raw": pred["y"],
        "y_hat": pred["y"],

        "spo2_phys": pred["spo2_phys"],
        "delta": pred["delta"],
        "r_corr": pred["r_corr"],
        "error": pred["y"] - y[ids].reshape(-1),
        "split": role
    })

def refit_outer(trainer, data, meta, tr, te, p, selected, args):
    raw, F, y, subject, _ = data
    epochs = selected["refit_epochs"]


    model, info = fit_once(
        trainer, raw, F, y, subject, tr, None, p,
        meta["seed"], meta["mode"], epochs=epochs
    )


    if info["epochs_run"] != epochs or not info["fixed_epochs"]:
        raise ValueError("Invalid fixed-epoch refit.")


    expected_steps = min(epochs, p["warm"])
    expected_steps += 2 * max(0, epochs - p["warm"])


    if info["optimizer_steps"] != expected_steps:
        raise ValueError("Optimizer-step budget mismatch.")


    train_pred = predict(model, raw[tr], F[tr])
    test_pred = predict(model, raw[te], F[te])

    train_scores = subject_scores(y[tr], train_pred, subject[tr])
    test_scores = subject_scores(y[te], test_pred, subject[te])


    model_path = save_checkpoint(
        model, data, meta, tr, te, p, selected, info, args
    )


    history_path = save_history(
        args.out, meta, info, selected["grid_index"]
    )


    selected_row = {
        **selected, "model_path": model_path,
        "history_path": history_path,
        "n_train": len(tr), "n_test": len(te),
        "epochs_run": info["epochs_run"],
        "optimizer_steps": info["optimizer_steps"],
        "force_bins": json.dumps(info["force_bins"]),
        "centered_support": json.dumps(info["centered_support"]),
        "selection_policy": "inner_subject_macro_MAE_plus_RMSE",
        "refit_policy": "median_inner_best_epoch"
    }

    train_macro = macro_scores(train_scores)
    test_macro = macro_scores(test_scores)


    summary = {
        **meta, **test_macro,
        "NTrain": len(tr), "NTest": len(te),
        "inner_MAE": selected["mean_MAE"],
        "inner_RMSE": selected["mean_RMSE"],
        "grid_index": selected["grid_index"],
        "schedule": p["schedule"],
        "center": p["center"],
        "refit_epochs": epochs,
        "optimizer_steps": info["optimizer_steps"],
        **{f"train_{k}": v for k, v in train_macro.items()},
        "MAE_gap": test_macro["MAE"] - train_macro["MAE"],
        "RMSE_gap": test_macro["RMSE"] - train_macro["RMSE"]
    }


    return {
        "predictions": build_predictions(data, meta, te, test_pred, "test"),
        "train_predictions": build_predictions(

            data, meta, tr, train_pred, "train"
        ),
        "selected_params": pd.DataFrame([selected_row]),
        "summary_metrics": pd.DataFrame([summary]),
        "subject_metrics": test_scores.assign(**meta),
        "train_subject_metrics": train_scores.assign(**meta)
    }




def run_outer(trainer, data, fold, tr, te, args):
    held = np.unique(data[3][te]).item()
    meta = metadata(args, fold, held)
    splits = inner_splits(data, tr)


    selected, p, tuning, inner, inner_subjects = tune_model(
        trainer, data, meta, splits, args.out
    )


    result = refit_outer(
        trainer, data, meta, tr, te, p, selected, args
    )

    result.update({
        "tuning": pd.DataFrame(tuning),
        "tuning_inner_folds": pd.DataFrame(inner),
        "tuning_inner_subjects": inner_subjects,
        "fold_assignments": pd.DataFrame(
            build_assignments(data, meta, tr, te, splits)
        )
    })


    print(
        f"Fold {fold:03d} | Subject {held} | "
        f"Grid {selected['grid_index']} | "
        f"{p['schedule']} | Center={p['center']} | "
        f"Epochs={selected['refit_epochs']} | "
        f"MAE={result['summary_metrics']['MAE'].iloc[0]:.4f}",
        flush=True
    )


    return result

def combine_results(results):
    return {
        key: pd.concat(
            [result[key] for result in results], ignore_index=True
        )
        for key in results[0]
    }




def validate_predictions(df, data):
    raw, F, y, subject, row_id = data


    if df["row_id"].duplicated().any():
        raise ValueError("Repeated outer test prediction.")


    a = df.set_index("row_id").loc[row_id]


    if len(df) != len(raw):
        raise ValueError("Incomplete outer test coverage.")


    np.testing.assert_array_equal(a["subject"], subject)
    np.testing.assert_allclose(a["y"], y.reshape(-1), atol=1e-6)
    np.testing.assert_allclose(a["force"], F.reshape(-1), atol=1e-6)

    if not df.groupby("Fold")["subject"].nunique().eq(1).all():
        raise ValueError("Invalid LOSO prediction grouping.")


    if not np.isfinite(df["y_hat"]).all():
        raise ValueError("Nonfinite predictions.")




def validate_tuning(tables, n_subjects):
    tuning = tables["tuning"]
    inner = tables["tuning_inner_folds"]
    subjects = tables["tuning_inner_subjects"]


    if len(tuning) != n_subjects * 4:
        raise ValueError("Incomplete candidate evaluations.")


    if len(inner) != n_subjects * 4 * N_INNER:
        raise ValueError("Incomplete inner fits.")


    if len(subjects) != n_subjects * 4 * (n_subjects - 1):
        raise ValueError("Incomplete inner subject evaluations.")

    if not tuning.groupby("Fold")["selected"].sum().eq(1).all():
        raise ValueError("Invalid selected candidate count.")


    if inner.duplicated(["Fold", "grid_index", "inner_fold"]).any():
        raise ValueError("Duplicate inner fits.")


    if subjects.duplicated(["Fold", "grid_index", "subject"]).any():
        raise ValueError("Duplicate inner subject scores.")




def validate_assignments(df, data):
    _, _, _, subject, row_id = data
    lookup = pd.Series(subject, index=row_id)


    if df.duplicated(["Fold", "inner_fold", "role", "row_id"]).any():
        raise ValueError("Duplicate split assignments.")


    np.testing.assert_array_equal(
        lookup.loc[df["row_id"]].to_numpy(), df["subject"].to_numpy()
    )

    for fold, g in df.groupby("Fold"):
        tr = g.loc[g["role"].eq("outer_train")]
        te = g.loc[g["role"].eq("outer_test")]


        if np.intersect1d(tr["subject"], te["subject"]).size:
            raise ValueError("Outer subject leakage.")


        np.testing.assert_array_equal(
            np.sort(np.r_[tr["row_id"], te["row_id"]]), np.sort(row_id)
        )


        validation = []


        for _, h in g.loc[g["inner_fold"].gt(0)].groupby("inner_fold"):
            a = h.loc[h["role"].eq("inner_train")]
            b = h.loc[h["role"].eq("inner_val")]


            if np.intersect1d(a["subject"], b["subject"]).size:
                raise ValueError("Inner subject leakage.")


            np.testing.assert_array_equal(

                np.sort(np.r_[a["row_id"], b["row_id"]]),
                np.sort(tr["row_id"])
            )


            validation.extend(b["row_id"].tolist())


        np.testing.assert_array_equal(
            np.sort(validation), np.sort(tr["row_id"])
        )




def macro_metrics(subjects):
    keys = ["family", "dataset", "model", "mode", "seed"]
    columns = ("MAE", "RMSE", "bias", "phys_MAE", "phys_RMSE")


    agg = {"n_subjects": ("subject", "nunique")}


    for key in columns:
        agg[f"{key}_mean"] = (key, "mean")
        agg[f"{key}_std"] = (key, "std")


    return subjects.groupby(keys, as_index=False).agg(**agg)

def selection_frequency(selected):
    df = selected.copy()


    params = df["params"].map(json.loads)
    df["schedule"] = params.map(lambda p: p["schedule"])
    df["center"] = params.map(lambda p: p["center"])


    keys = ["grid_index", "schedule", "center"]


    result = df.groupby(keys, as_index=False).size()
    result = result.rename(columns={"size": "n_selected"})
    result["fraction"] = result["n_selected"] / len(df)


    return result




def save_tables(tables, out):
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)

def save_settings(args, data):
    settings = {
        "family": "branch",
        "dataset": args.dataset,
        "mode": args.mode,
        "seed": args.seed,
        "experiment_name": "pinn_phys_no_wave",
        "npz_path": str(args.npz.resolve()),
        "npz_sha256": file_hash(args.npz),
        "trainer_path": str(args.trainer.resolve()),
        "trainer_sha256": file_hash(args.trainer),
        "n_samples": len(data[0]),
        "n_subjects": len(np.unique(data[3])),
        "subjects": np.unique(data[3]).tolist(),
        "outer_cv": "LeaveOneGroupOut",
        "inner_cv": "GroupKFold(3)",
        "grid": grid(args.dataset),
        "selection_metric": "subject_macro_MAE_plus_RMSE",
        "early_stopping_metric": "subject_macro_RMSE",

        "refit_policy": "median_inner_best_epoch_half_up",
        "force_bins": "CF nominal 0.2N / WF training quintiles",
        "prediction_bounds": "native_trainer",
        "optimizer_budget": "warmup_1_step_postwarmup_2_steps",
        "device": "cpu",
        "threads": 1
    }


    (args.out / "settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )




def finalize(tables, data):
    n_subjects = len(np.unique(data[3]))


    validate_predictions(tables["predictions"], data)
    validate_tuning(tables, n_subjects)
    validate_assignments(tables["fold_assignments"], data)


    subjects = tables["subject_metrics"]

    if len(subjects) != n_subjects or subjects["subject"].duplicated().any():
        raise ValueError("Invalid outer subject metrics.")


    tables["macro_metrics"] = macro_metrics(subjects)
    tables["selection_frequency"] = selection_frequency(
        tables["selected_params"]
    )


    return tables




def main():
    args = parse_args()


    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


    trainer = load_trainer(args.trainer)
    data = load_data(args.npz)


    args.out.mkdir(parents=True, exist_ok=False)
    save_settings(args, data)

    results = []


    with threadpool_limits(limits=1):
        for fold, tr, te in outer_splits(data):
            result = run_outer(trainer, data, fold, tr, te, args)
            results.append(result)


            # Preserve completed folds if a later fit fails.
            save_tables(combine_results(results), args.out)


    tables = finalize(combine_results(results), data)
    save_tables(tables, args.out)


    print(tables["macro_metrics"].to_string(index=False))
    print(f"Completed outer folds: {len(results)}")
    print(f"Saved to: {args.out.resolve()}")




def assert_float32_identity(actual, expected, name=""):
    a = np.asarray(actual, dtype=np.float32).reshape(-1)
    b = np.asarray(expected, dtype=np.float32).reshape(-1)


    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Nonfinite identity values: {name}")


    np.testing.assert_array_equal(
        a, b, err_msg=f"Float32 identity mismatch: {name}"
    )

if __name__ == "__main__":
    main()

# Integration notes and limitations:
# - WF input must first be exported into the CF-compatible NPZ format.
# - Both trainers must expose the four expected output keys.
# - No external CF-specific [90,100] clipping is applied.
# - Inner selection weights subjects equally, not folds equally.
# - Checkpoints retain training-only normalization and force bins.
# - phys_weight_ema is a compatibility field holding fixed p["phys"].
# - Existing ch5_report.py requires adaptation for GroupKFold(3),
#   branch model names and native WF prediction bounds.
# - Completed-fold CSVs are saved incrementally, but resume is not implemented.
# - A failed run may leave partial output tables.
# - No outer-test information is used for tuning or epoch selection.
# - Code has not been execution-tested.
