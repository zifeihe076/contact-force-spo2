# force_replay.py
import argparse
import json
from pathlib import Path


import numpy as np
import pandas as pd
import torch


from force_mlp import ForceMLP, NATIVE_BOUNDS
from force_data import load, file_hash, assert_float32_identity
from force_run import predict, person_metrics, macro_metrics
from force_fit import grid


SEEDS = (2026, 2027, 2028)
ATOL = 1e-6
RTOL = 1e-5

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    return p.parse_args()




def discover_runs(root):
    runs = {}


    for path in sorted(root.rglob("settings.json")):
        settings = json.loads(path.read_text(encoding="utf-8"))


        if settings.get("family") != "force_mlp":
            continue


        key = (settings["dataset"], int(settings["seed"]))


        if key in runs:
            raise ValueError(f"Duplicate ForceMLP run: {key}")


        runs[key] = (path.parent, settings)

    if not runs:
        raise ValueError("No ForceMLP runs found.")


    for dataset in {k[0] for k in runs}:
        actual = {k[1] for k in runs if k[0] == dataset}


        if actual != set(SEEDS):
            raise ValueError(f"Incomplete seed coverage: {dataset}")


    return runs

def load_verified_data(settings):
    npz = Path(settings["npz_path"])
    source = Path(settings["source_run"])


    if file_hash(npz) != settings["npz_sha256"]:
        raise ValueError("NPZ hash mismatch.")


    for name, expected in settings["source_hashes"].items():
        if file_hash(source / name) != expected:
            raise ValueError(f"Source hash mismatch: {name}")


    data, outer, inner = load(
        npz, source, settings["dataset"]
    )


    assert len(data[3]) == settings["n_samples"]
    assert len(np.unique(data[3])) == settings["n_subjects"]
    assert len(outer) == settings["n_outer_fits"]


    return data, outer, inner

def read_tables(folder, settings):
    names = (
        "predictions", "train_predictions",
        "selected_params", "fold_assignments",
        "subject_metrics", "train_subject_metrics",
        "summary_metrics", "macro_metrics"
    )


    tables = {
        name: pd.read_csv(folder / f"{name}.csv")
        for name in names
    }


    for name, df in tables.items():
        assert not df.empty, name
        assert df["dataset"].eq(settings["dataset"]).all()
        assert df["seed"].eq(settings["seed"]).all()
        assert df["model"].eq("force_mlp").all()


    return tables

def resolve_artifact(folder, value):
    path = Path(value)


    if not path.is_absolute():
        dataset_root = folder.parent
        path = dataset_root / path


    if not path.is_file():
        raise FileNotFoundError(path)


    return path.resolve()




def load_checkpoint(folder, row):
    path = resolve_artifact(folder, row["model_path"])


    checkpoint = torch.load(
        path, map_location="cpu", weights_only=True
    )


    return checkpoint, path

def expected_assignments(data, outer, inner):
    subject, row_id = data[3], data[4]
    rows = []


    def append(fold, index, role, positions):
        for pos in positions:
            rows.append({
                "Fold": fold,
                "inner_fold": index,
                "role": role,
                "row_id": row_id[pos],
                "subject": subject[pos]
            })


    for fold, (tr, te, _) in outer.items():
        append(fold, 0, "outer_train", tr)
        append(fold, 0, "outer_test", te)


        for index, (a, b) in inner[fold].items():
            append(fold, index, "inner_train", a)
            append(fold, index, "inner_val", b)

    return pd.DataFrame(rows)




def validate_assignments(saved, data, outer, inner):
    keys = ["Fold", "inner_fold", "role", "row_id", "subject"]


    expected = expected_assignments(data, outer, inner)


    if saved.duplicated(keys).any():
        raise ValueError("Duplicate saved split assignments.")


    a = saved[keys].sort_values(keys).reset_index(drop=True)
    b = expected[keys].sort_values(keys).reset_index(drop=True)


    pd.testing.assert_frame_equal(a, b, check_dtype=False)

def validate_checkpoint(ckpt, row, settings, data, tr, te):
    p = json.loads(row["params"])
    index = int(row["grid_index"])
    epochs = int(row["refit_epochs"])


    assert p == grid(settings["dataset"])[index]
    assert ckpt["params"] == p
    assert ckpt["grid_index"] == index
    assert ckpt["refit_epochs"] == epochs
    assert ckpt["epochs_run"] == epochs
    assert ckpt["npz_sha256"] == settings["npz_sha256"]
    assert ckpt["source_seed"] == 2026
    assert ckpt["selection_seed"] == 2026
    assert ckpt["training_method"] == "force_mlp"


    for key in ("dataset", "seed", "Fold", "test_subject"):
        assert ckpt["metadata"][key] == row[key]


    assert ckpt["metadata"]["model"] == "force_mlp"
    assert ckpt["metadata"]["mode"] == "force_only"

    subject, row_id = data[3], data[4]


    np.testing.assert_array_equal(
        ckpt["train_row_ids"].numpy(), row_id[tr]
    )
    np.testing.assert_array_equal(
        ckpt["test_row_ids"].numpy(), row_id[te]
    )


    assert ckpt["train_subjects"] == sorted(map(int, np.unique(subject[tr])))
    assert ckpt["test_subject"] == int(np.unique(subject[te])[0])
    assert not np.intersect1d(tr, te).size
    assert not np.intersect1d(subject[tr], subject[te]).size


    assert Path(ckpt["source_run"]).resolve() == (
        Path(settings["source_run"]).resolve()
    )


    return p

def reconstruct_model(ckpt, data, tr, p):
    _, F, y, subject, _ = data


    Ft = torch.as_tensor(F[tr], dtype=torch.float32)
    yt = torch.as_tensor(y[tr], dtype=torch.float32)
    st = torch.as_tensor(subject[tr])


    mean_y = torch.stack([
        yt[st == s].mean() for s in torch.unique(st)
    ]).mean()


    model = ForceMLP(
        F_train=Ft,
        mean_y=float(mean_y),
        dataset=p["dataset"],
        width=p["width"]
    ).cpu()


    expected_stats = {
        "force_mean": model.force_mean.clone(),
        "force_std": model.force_std.clone()
    }

    state = ckpt["state_dict"]


    for key, expected in expected_stats.items():
        torch.testing.assert_close(
            state[key], expected, atol=0, rtol=0
        )


    for key, value in state.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint tensor: {key}")


    model.load_state_dict(state, strict=True)
    model.eval()


    return model

def validate_model(model, ckpt, row, p):
    expected_count = {8: 25, 16: 49}[p["width"]]
    actual_count = sum(q.numel() for q in model.parameters())


    assert actual_count == expected_count
    assert ckpt["n_parameters"] == expected_count
    assert row["n_parameters"] == expected_count


    bounds = NATIVE_BOUNDS[p["dataset"]]


    assert (model.spo2_min, model.spo2_max) == bounds
    assert tuple(ckpt["prediction_clip"]) == bounds


    for key in ("force_mean", "force_std"):
        value = float(getattr(model, key).item())


        assert_float32_identity([value], [ckpt[key]], key)
        assert_float32_identity([value], [row[key]], key)


    assert model.force_std.item() >= 1e-8 - 1e-15

    assert set(dict(model.named_parameters())) == {
        "net.0.weight", "net.0.bias",
        "net.3.weight", "net.3.bias"
    }


    assert set(dict(model.named_buffers())) == {
        "force_mean", "force_std"
    }


    return actual_count

def validate_history(folder, row, ckpt, p):
    path = resolve_artifact(folder, row["history_path"])
    h = pd.read_csv(path).sort_values("epoch")


    epochs = int(row["refit_epochs"])
    expected = min(epochs, p["warm"])
    expected += 2 * max(0, epochs - p["warm"])


    assert len(h) == epochs
    assert row["epochs_run"] == epochs
    assert row["optimizer_steps"] == expected
    assert ckpt["optimizer_steps"] == expected


    np.testing.assert_array_equal(
        h["epoch"], np.arange(1, epochs + 1)
    )


    warmup = h["epoch"].le(p["warm"]).to_numpy()
    steps = np.where(warmup, 1, 2)

    np.testing.assert_array_equal(h["warmup"], warmup)
    np.testing.assert_array_equal(h["n_optimizer_steps"], steps)


    np.testing.assert_array_equal(
        h["cumulative_optimizer_steps"], np.cumsum(steps)
    )


    assert int(h["n_optimizer_steps"].sum()) == expected


    for key in ("loss", "step1_loss", "step1_grad_norm"):
        assert np.isfinite(h[key].to_numpy(float)).all()


    for key in ("step2_loss", "step2_grad_norm"):
        assert h.loc[warmup, key].isna().all()
        assert np.isfinite(h.loc[~warmup, key]).all()


    assert not any(key.startswith("val_") for key in h.columns)


    return h, path

def align_saved(saved, data, indices):
    _, F, y, subject, row_id = data


    if saved["row_id"].duplicated().any():
        raise ValueError("Duplicate saved prediction rows.")


    expected_ids = row_id[indices]


    np.testing.assert_array_equal(
        np.sort(saved["row_id"]), np.sort(expected_ids)
    )


    aligned = saved.set_index("row_id").loc[expected_ids]
    aligned = aligned.reset_index()


    np.testing.assert_array_equal(aligned["subject"], subject[indices])
    np.testing.assert_array_equal(aligned["row_id"], expected_ids)


    assert_float32_identity(aligned["y"], y[indices], "y")
    assert_float32_identity(aligned["force"], F[indices], "force")


    return aligned

def replay_predictions(model, saved, data, indices):
    aligned = align_saved(saved, data, indices)
    _, F, y, subject, _ = data


    actual = predict(model, F[indices])
    expected = aligned["y_hat"].to_numpy(float)


    np.testing.assert_allclose(
        actual, expected, atol=ATOL, rtol=RTOL
    )


    error = actual.astype(float) - y[indices].reshape(-1)


    np.testing.assert_allclose(
        error, aligned["error"], atol=ATOL, rtol=RTOL
    )


    persons = person_metrics(y[indices], actual, subject[indices])


    aligned["replayed_y_hat"] = actual
    aligned["replayed_error"] = error

    aligned["prediction_abs_diff"] = np.abs(actual - expected)


    return aligned, persons

def validate_person_metrics(actual, saved):
    columns = ["subject", "n_samples", "MAE", "RMSE", "bias"]


    a = actual[columns].sort_values("subject").reset_index(drop=True)
    b = saved[columns].sort_values("subject").reset_index(drop=True)


    if a["subject"].duplicated().any() or b["subject"].duplicated().any():
        raise ValueError("Duplicate person metrics.")


    pd.testing.assert_frame_equal(
        a[["subject", "n_samples"]],
        b[["subject", "n_samples"]],
        check_dtype=False
    )


    for key in ("MAE", "RMSE", "bias"):
        np.testing.assert_allclose(
            a[key], b[key], atol=ATOL, rtol=RTOL
        )

def validate_summary(saved, train_persons, test_persons, tr, te):
    train = macro_metrics(train_persons)
    test = macro_metrics(test_persons)


    assert int(saved["NTrain"]) == len(tr)
    assert int(saved["NTest"]) == len(te)


    for key in ("MAE", "RMSE", "bias"):
        np.testing.assert_allclose(
            saved[key], test[key], atol=ATOL, rtol=RTOL
        )


        np.testing.assert_allclose(
            saved[f"train_{key}"], train[key], atol=ATOL, rtol=RTOL
        )


    for key in ("MAE", "RMSE"):
        np.testing.assert_allclose(
            saved[f"{key}_gap"], test[key] - train[key],
            atol=ATOL, rtol=RTOL
        )

def validate_final_history(h, train_persons):
    scores = macro_metrics(train_persons)
    final = h.iloc[-1]


    for key in ("MAE", "RMSE", "bias"):
        np.testing.assert_allclose(
            final[f"train_{key}"], scores[key],
            atol=ATOL, rtol=RTOL
        )




def fold_table(tables, name, fold):
    frame = tables[name]
    result = frame.loc[frame["Fold"].eq(fold)].copy()


    if result.empty:
        raise ValueError(f"Missing fold {fold}: {name}")


    return result

def replay_fold(folder, settings, tables, data, split, row):
    fold = int(row["Fold"])
    tr, te, held = split


    assert int(row["test_subject"]) == held
    assert int(row["n_train"]) == len(tr)
    assert int(row["n_test"]) == len(te)


    ckpt, path = load_checkpoint(folder, row)


    p = validate_checkpoint(ckpt, row, settings, data, tr, te)
    model = reconstruct_model(ckpt, data, tr, p)
    count = validate_model(model, ckpt, row, p)


    h, history_path = validate_history(folder, row, ckpt, p)


    train, train_persons = replay_predictions(
        model, fold_table(tables, "train_predictions", fold),
        data, tr
    )

    test, test_persons = replay_predictions(
        model, fold_table(tables, "predictions", fold),
        data, te
    )


    validate_person_metrics(
        train_persons,
        fold_table(tables, "train_subject_metrics", fold)
    )


    validate_person_metrics(
        test_persons,
        fold_table(tables, "subject_metrics", fold)
    )


    summary = fold_table(tables, "summary_metrics", fold)
    assert len(summary) == 1


    validate_summary(
        summary.iloc[0], train_persons, test_persons, tr, te
    )


    validate_final_history(h, train_persons)

    audit = {
        "dataset": settings["dataset"],
        "model": "force_mlp",
        "seed": settings["seed"],
        "Fold": fold,
        "subject": held,
        "grid_index": row["grid_index"],
        "width": p["width"],
        "n_parameters": count,
        "n_train": len(tr),
        "n_test": len(te),
        "refit_epochs": row["refit_epochs"],
        "optimizer_steps": ckpt["optimizer_steps"],
        "force_mean": model.force_mean.item(),
        "force_std": model.force_std.item(),
        "train_max_abs_diff": train["prediction_abs_diff"].max(),
        "test_max_abs_diff": test["prediction_abs_diff"].max(),
        **macro_metrics(test_persons)
    }

    audit.update({
        "model_path": str(path),
        "checkpoint_sha256": file_hash(path),
        "history_path": str(history_path),
        "history_sha256": file_hash(history_path),
        "splits_verified": True,
        "normalization_verified": True,
        "parameters_verified": True,
        "predictions_verified": True,
        "metrics_verified": True,
        "optimizer_steps_verified": True,
        "passed": True
    })


    return audit, train, test

def validate_macro(audits, saved):
    if len(saved) != 1:
        raise ValueError("Expected one macro metric row per seed.")


    row = saved.iloc[0]


    assert not audits["subject"].duplicated().any()
    assert row["n_subjects"] == len(audits)
    assert row["n_samples"] == audits["n_test"].sum()


    for key in ("MAE", "RMSE", "bias"):
        np.testing.assert_allclose(
            row[key], audits[key].mean(),
            atol=ATOL, rtol=RTOL
        )


        np.testing.assert_allclose(
            row[f"{key}_SD"], audits[key].std(ddof=1),
            atol=ATOL, rtol=RTOL
        )

def replay_run(folder, settings):
    data, outer, inner = load_verified_data(settings)
    tables = read_tables(folder, settings)


    validate_assignments(
        tables["fold_assignments"], data, outer, inner
    )


    selected = tables["selected_params"]


    assert not selected["Fold"].duplicated().any()
    assert set(selected["Fold"]) == set(outer)


    for name in (
        "predictions", "train_predictions", "summary_metrics",
        "subject_metrics", "train_subject_metrics"
    ):
        assert set(tables[name]["Fold"]) == set(outer)


    audits, train_parts, test_parts = [], [], []

    for _, row in selected.sort_values("Fold").iterrows():
        fold = int(row["Fold"])


        audit, train, test = replay_fold(
            folder, settings, tables, data, outer[fold], row
        )


        audits.append(audit)
        train_parts.append(train)
        test_parts.append(test)


        print(
            f"PASS {settings['dataset']} seed={settings['seed']} "
            f"fold={fold} params={audit['n_parameters']} "
            f"max_diff={audit['test_max_abs_diff']:.3e}",
            flush=True
        )


    audits = pd.DataFrame(audits)
    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)

    validate_macro(audits, tables["macro_metrics"])


    assert len(train) == len(tables["train_predictions"])
    assert len(test) == len(tables["predictions"])


    np.testing.assert_array_equal(
        np.sort(test["row_id"]), np.sort(data[4])
    )


    expected_paths = set(audits["model_path"])
    actual_paths = {
        str(p.resolve()) for p in (folder / "models").rglob("*.pt")
    }


    if actual_paths != expected_paths:
        raise ValueError("Checkpoint file coverage mismatch.")


    return audits, train, test, selected

def validate_seed_selections(selected):
    keys = ["dataset", "Fold"]


    for identity, g in selected.groupby(keys):
        assert sorted(g["seed"].tolist()) == list(SEEDS)


        for key in (
            "grid_index", "refit_epochs", "optimizer_steps",
            "n_parameters", "n_train", "n_test", "test_subject"
        ):
            if g[key].nunique(dropna=False) != 1:
                raise ValueError(f"Changed {key}: {identity}")


        params = [json.loads(v) for v in g["params"]]


        if any(p != params[0] for p in params):
            raise ValueError(f"Changed parameters: {identity}")


        assert g["selection_seed"].eq(2026).all()

def validate_seed_rows(frame):
    keys = ["Fold", "subject", "row_id"]


    for dataset, g in frame.groupby("dataset"):
        reference = None


        for seed in SEEDS:
            h = g.loc[g["seed"].eq(seed)]
            h = h.sort_values(keys).reset_index(drop=True)


            assert not h.empty
            assert not h.duplicated(keys).any()


            if reference is None:
                reference = h
                continue


            pd.testing.assert_frame_equal(
                reference[keys], h[keys], check_dtype=False
            )


            for key in ("y", "force"):
                assert_float32_identity(reference[key], h[key], key)

def summarize_audits(audits):
    keys = ["dataset", "seed"]


    return audits.groupby(keys, as_index=False).agg(
        n_checkpoints=("Fold", "size"),
        n_subjects=("subject", "nunique"),
        n_train_records=("n_train", "sum"),
        n_test_records=("n_test", "sum"),
        total_optimizer_steps=("optimizer_steps", "sum"),
        min_parameters=("n_parameters", "min"),
        max_parameters=("n_parameters", "max"),
        train_max_abs_diff=("train_max_abs_diff", "max"),
        test_max_abs_diff=("test_max_abs_diff", "max"),
        macro_MAE=("MAE", "mean"),
        macro_RMSE=("RMSE", "mean"),
        macro_bias=("bias", "mean"),
        all_passed=("passed", "all")
    )

def average_person_seeds(audits):
    keys = ["dataset", "Fold", "subject"]
    rows = []


    for identity, g in audits.groupby(keys):
        assert sorted(g["seed"].tolist()) == list(SEEDS)


        row = {
            **dict(zip(keys, identity)),
            "n_seeds": len(g),
            "all_passed": bool(g["passed"].all()),
            "train_max_abs_diff": g["train_max_abs_diff"].max(),
            "test_max_abs_diff": g["test_max_abs_diff"].max()
        }


        for key in ("MAE", "RMSE", "bias"):
            row[key] = float(g[key].mean())
            row[f"{key}_seed_SD"] = float(g[key].std(ddof=1))


        rows.append(row)


    return pd.DataFrame(rows)

def save_settings(args, audits):
    settings = {
        "root": str(args.root.resolve()),
        "seeds": list(SEEDS),
        "model": "force_mlp",
        "device": "cpu",
        "n_checkpoints": len(audits),
        "checkpoint_path_base": "dataset_output_root",
        "history_path_base": "dataset_output_root",
        "checkpoint_loading": "weights_only_strict",
        "prediction_atol": ATOL,
        "prediction_rtol": RTOL,
        "label_force_identity": "exact_float32",
        "normalization_identity": "exact",
        "expected_parameter_counts": {"8": 25, "16": 49},
        "native_bounds": NATIVE_BOUNDS,
        "source_hashes_verified": True,
        "all_checkpoints_passed": bool(audits["passed"].all()),
        "model_retraining": False,
        "test_based_selection": False
    }

    (args.out / "replay_settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )

def main():
    args = parse_args()
    torch.set_num_threads(1)


    runs = discover_runs(args.root)
    audits, train, test, selected = [], [], [], []


    for _, (folder, settings) in sorted(runs.items()):
        a, b, c, d = replay_run(folder, settings)


        audits.append(a)
        train.append(b)
        test.append(c)
        selected.append(d)


    audits = pd.concat(audits, ignore_index=True)
    train = pd.concat(train, ignore_index=True)
    test = pd.concat(test, ignore_index=True)
    selected = pd.concat(selected, ignore_index=True)


    validate_seed_selections(selected)
    validate_seed_rows(train)

    validate_seed_rows(test)


    summary = summarize_audits(audits)
    persons = average_person_seeds(audits)


    tables = {
        "checkpoint_replay": audits,
        "train_prediction_replay": train,
        "test_prediction_replay": test,
        "replay_summary": summary,
        "seed_averaged_person_replay": persons
    }


    args.out.mkdir(parents=True, exist_ok=False)


    for name, frame in tables.items():
        frame.to_csv(args.out / f"{name}.csv", index=False)


    save_settings(args, audits)


    print(summary.to_string(index=False))
    print(f"\nPASS: All {len(audits)} checkpoints verified.")

    print(f"Maximum train difference: {audits['train_max_abs_diff'].max():.3e}")
    print(f"Maximum test difference: {audits['test_max_abs_diff'].max():.3e}")
    print(f"Saved to: {args.out.resolve()}")




if __name__ == "__main__":
    main()

# Verification scope:
# - Dataset-relative checkpoint and history paths.
# - Original NPZ, trainer and recorded source hashes.
# - Exact outer/inner split assignments and subject separation.
# - Exact checkpoint training/test row IDs.
# - Training-only normalization statistics.
# - Native CF [90,100] and WF [85,100] prediction bounds.
# - Strict state_dict loading and finite checkpoint tensors.
# - Width 8: 25 parameters; width 16: 49 parameters.
# - Training and held-out prediction replay.
# - Person metrics, macro metrics and generalization gaps.
# - Final training history metrics.
# - Per-epoch and cumulative optimizer-step counts.
# - Unchanged parameters and budgets across all three seeds.
# - Complete checkpoint coverage.

# Assumptions and limitations:
# - Uses the existing force_run output directory structure.
# - Requires original NPZ, trainer and source files to remain accessible.
# - Prediction replay uses atol=1e-6 and rtol=1e-5.
# - Exact normalization assumes consistent CPU reduction behavior.
# - Step verification checks saved history/checkpoint consistency;
#   it does not independently prove historical optimizer execution.
# - Initial head bias cannot be verified from final weights alone.
# - Checkpoint hashes are recorded, not independently authenticated.
# - Run without Python -O because validation uses assertions.
# - No model retraining or test-based selection.
# - Code has not been execution-tested.
