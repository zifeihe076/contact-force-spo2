# force_data.py
import hashlib
import json
from pathlib import Path


import numpy as np
import pandas as pd


from cf_data import load_cf


SOURCE_SEED = 2026
INNER_FOLDS = (1, 2, 3)

def file_hash(path):
    digest = hashlib.sha256()


    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)


    return digest.hexdigest()




def assert_float32_identity(actual, expected, name):
    a = np.asarray(actual, dtype=np.float32).reshape(-1)
    b = np.asarray(expected, dtype=np.float32).reshape(-1)


    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Nonfinite identity values: {name}")


    np.testing.assert_array_equal(a, b, err_msg=name)

def load_settings(npz, source, dataset):
    settings = json.loads(
        (source / "settings.json").read_text(encoding="utf-8")
    )


    expected = {
        "dataset": dataset,
        "seed": SOURCE_SEED,
        "mode": "full",
        "npz_sha256": file_hash(npz)
    }


    for key, value in expected.items():
        if settings.get(key) != value:
            raise ValueError(f"Source settings mismatch: {key}")


    if settings.get("ablation", False):
        raise ValueError("Expected nested-selected full-model source.")


    return settings

def verify_source_hashes(source, settings):
    for name, expected in settings.get("source_hashes", {}).items():
        root = Path(settings.get("source_run", source))


        if not root.is_absolute():
            root = source / root


        if file_hash(root / name) != expected:
            raise ValueError(f"Source file hash mismatch: {name}")


    trainer = Path(settings["trainer_path"])


    if not trainer.is_absolute() and not trainer.is_file():
        trainer = source / trainer


    if file_hash(trainer) != settings["trainer_sha256"]:
        raise ValueError("Source trainer hash mismatch.")

def load_data(npz):
    raw, F, y, subject, row_id = load_cf(npz)


    raw = np.asarray(raw, dtype=np.float32)
    F = np.asarray(F, dtype=np.float32).reshape(-1, 1)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
    subject = integer_vector(subject, "subject")
    row_id = integer_vector(row_id, "row_id")


    n = len(subject)


    if raw.shape != (n, 5) or len(F) != n or len(y) != n:
        raise ValueError("Invalid data shapes.")


    if len(row_id) != n or len(np.unique(row_id)) != n:
        raise ValueError("Invalid row IDs.")


    if not all(np.isfinite(x).all() for x in (raw, F, y)):
        raise ValueError("Nonfinite dataset values.")

    if len(np.unique(subject)) < 4:
        raise ValueError("LOSO with three inner groups requires >=4 subjects.")


    return raw, F, y, subject, row_id




def integer_vector(values, name):
    x = np.asarray(values).reshape(-1)


    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite integer identities: {name}")


    if not np.equal(x, x.astype(np.int64)).all():
        raise ValueError(f"Noninteger identities: {name}")


    return x.astype(np.int64)

def read_table(source, name, dataset):
    df = pd.read_csv(source / f"{name}.csv")


    if df.empty:
        raise ValueError(f"Empty source table: {name}")


    expected = {
        "dataset": dataset,
        "seed": SOURCE_SEED,
        "mode": "full",
        "model": "branch_full"
    }


    for key, value in expected.items():
        if key not in df or not df[key].eq(value).all():
            raise ValueError(f"Invalid {name} metadata: {key}")


    return df

def recover_positions(frame, data):
    _, _, _, subject, row_id = data


    ids = integer_vector(frame["row_id"], "row_id")
    subjects = integer_vector(frame["subject"], "subject")


    if not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("Empty or duplicate split rows.")


    positions = pd.Index(row_id).get_indexer(ids)


    if (positions < 0).any():
        raise ValueError("Unknown saved row ID.")


    np.testing.assert_array_equal(subject[positions], subjects)


    return positions

def validate_partition(tr, va, universe, subject):
    if not len(tr) or not len(va):
        raise ValueError("Empty training or evaluation split.")


    if np.intersect1d(tr, va).size:
        raise ValueError("Row leakage detected.")


    if np.intersect1d(subject[tr], subject[va]).size:
        raise ValueError("Subject leakage detected.")


    np.testing.assert_array_equal(
        np.sort(np.concatenate([tr, va])),
        np.sort(universe)
    )

def validate_assignment_roles(assignments):
    inner = integer_vector(assignments["inner_fold"], "inner_fold")
    integer_vector(assignments["Fold"], "Fold")


    valid_outer = assignments["role"].isin(["outer_train", "outer_test"])
    valid_inner = assignments["role"].isin(["inner_train", "inner_val"])


    valid = (
        ((inner == 0) & valid_outer.to_numpy())
        | (np.isin(inner, INNER_FOLDS) & valid_inner.to_numpy())
    )


    if not valid.all():
        raise ValueError("Invalid assignment roles or inner folds.")


    keys = ["Fold", "inner_fold", "row_id"]


    if assignments.duplicated(keys).any():
        raise ValueError("Duplicate or overlapping assignment rows.")

def recover_outer(g, data):
    subject = data[3]
    outer = g.loc[g["inner_fold"].eq(0)]


    tr = recover_positions(
        outer.loc[outer["role"].eq("outer_train")], data
    )
    te = recover_positions(
        outer.loc[outer["role"].eq("outer_test")], data
    )


    validate_partition(tr, te, np.arange(len(subject)), subject)


    held = np.unique(subject[te])


    if len(held) != 1:
        raise ValueError("Expected exactly one held-out subject.")


    np.testing.assert_array_equal(
        np.sort(te), np.flatnonzero(subject == held[0])
    )

    np.testing.assert_array_equal(
        np.sort(tr), np.flatnonzero(subject != held[0])
    )


    return tr, te, int(held[0])




def recover_inner(g, data, outer_train):
    subject = data[3]
    inner = g.loc[g["inner_fold"].gt(0)]


    if tuple(sorted(inner["inner_fold"].unique())) != INNER_FOLDS:
        raise ValueError("Incomplete inner group folds.")


    splits = {}
    validation_rows = []


    for index, h in inner.groupby("inner_fold"):
        tr = recover_positions(h.loc[h["role"].eq("inner_train")], data)
        va = recover_positions(h.loc[h["role"].eq("inner_val")], data)


        validate_partition(tr, va, outer_train, subject)

        splits[int(index)] = (tr, va)
        validation_rows.append(va)


    np.testing.assert_array_equal(
        np.sort(np.concatenate(validation_rows)),
        np.sort(outer_train)
    )


    validation_subjects = np.concatenate([
        np.unique(subject[va]) for _, va in splits.values()
    ])


    np.testing.assert_array_equal(
        np.sort(validation_subjects),
        np.unique(subject[outer_train])
    )


    return splits

def recover_splits(assignments, data):
    validate_assignment_roles(assignments)


    subject = data[3]
    outer, inner = {}, {}


    for fold, g in assignments.groupby("Fold"):
        fold = int(fold)
        tr, te, held = recover_outer(g, data)


        outer[fold] = (tr, te, held)
        inner[fold] = recover_inner(g, data, tr)


    np.testing.assert_array_equal(
        np.sort([held for _, _, held in outer.values()]),
        np.unique(subject)
    )


    np.testing.assert_array_equal(
        np.sort(np.concatenate([te for _, te, _ in outer.values()])),
        np.arange(len(subject))
    )

    return outer, inner




def validate_prediction_rows(pred, data, outer, training=False):
    _, F, y, _, _ = data


    if pred.duplicated(["Fold", "row_id"]).any():
        raise ValueError("Duplicate saved prediction rows.")


    if set(pred["Fold"]) != set(outer):
        raise ValueError("Prediction fold coverage mismatch.")


    for fold, g in pred.groupby("Fold"):
        tr, te, held = outer[int(fold)]
        expected = tr if training else te
        pos = recover_positions(g, data)


        np.testing.assert_array_equal(np.sort(pos), np.sort(expected))


        assert_float32_identity(g["y"], y[pos], "y")
        assert_float32_identity(g["force"], F[pos], "force")

        if "test_subject" in g and not g["test_subject"].eq(held).all():
            raise ValueError("Held-out subject metadata mismatch.")


        if not np.isfinite(g["y_hat"].to_numpy(float)).all():
            raise ValueError("Nonfinite saved predictions.")


    if not training and pred["row_id"].duplicated().any():
        raise ValueError("Repeated held-out prediction rows.")




def validate_selected(selected, outer):
    if selected["Fold"].duplicated().any():
        raise ValueError("Duplicate selected parameter rows.")


    if set(selected["Fold"]) != set(outer):
        raise ValueError("Selected parameter fold coverage mismatch.")


    for _, row in selected.iterrows():
        tr, te, held = outer[int(row["Fold"])]

        expected = {
            "test_subject": held,
            "n_train": len(tr),
            "n_test": len(te)
        }


        for key, value in expected.items():
            if row[key] != value:
                raise ValueError(f"Selected parameter mismatch: {key}")

def load(npz, source, dataset):
    npz, source = Path(npz), Path(source)


    if dataset not in ("cf", "wf"):
        raise ValueError(f"Unknown dataset: {dataset}")


    settings = load_settings(npz, source, dataset)
    verify_source_hashes(source, settings)


    data = load_data(npz)


    assignments = read_table(source, "fold_assignments", dataset)
    selected = read_table(source, "selected_params", dataset)
    test = read_table(source, "predictions", dataset)
    train = read_table(source, "train_predictions", dataset)


    outer, inner = recover_splits(assignments, data)


    validate_selected(selected, outer)
    validate_prediction_rows(test, data, outer, training=False)
    validate_prediction_rows(train, data, outer, training=True)

    return data, outer, inner

# Return structure:
# data = (raw, F, y, subject, row_id)
# outer[fold] = (train_positions, test_positions, held_subject)
# inner[fold][inner_fold] = (train_positions, val_positions)
#
# All positions are absolute dataset indices, not row IDs.
# Saved split row ordering is preserved.
# Source must be the seed-2026 nested-selected full-model run.
# Both NPZ and native trainer hashes are verified.
# Trainer file must remain accessible, but is never imported.
# Recorded upstream source hashes are verified when present.
# y/F identities are compared exactly after float32 conversion.
# Both training and held-out prediction coverage are verified.
# Every subject is held out exactly once.
# Every outer-training subject enters inner validation exactly once.
# No split regeneration, sample exclusions or model imports.
# Raw PPG features are retained for data compatibility only.
# Assumes standard branch CSV schemas and settings keys.
# Code has not been execution-tested.
