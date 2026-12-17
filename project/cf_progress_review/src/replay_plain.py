# replay_plain.py
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from repro_common import configure_imports
from plain_model import PlainMLP
from run_plain import load_data, build_splits, predict, assignments

SEEDS = (2026, 2027, 2028)
ATOL = 1e-5
MODEL = "plain_mlp"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def save(path, frame):
    frame.to_csv(path, index=False, float_format="%.17g")


def replay_rows(model, data, idx, saved, meta, role):
    X, y, s, ids = data
    require(not saved.row_id.duplicated().any(), "Duplicate rows")
    np.testing.assert_array_equal(np.sort(saved.row_id), np.sort(ids[idx]))
    saved = saved.set_index("row_id").loc[ids[idx]].reset_index()
    for key, value in meta.items():
        require(saved[key].eq(value).all(), f"Metadata mismatch: {key}")
    np.testing.assert_array_equal(saved.subject, s[idx])
    for key, expected in (("y", y[idx].ravel()), ("force", X[idx, 5]),
                          ("R", X[idx, 4])):
        np.testing.assert_array_equal(saved[key].to_numpy(np.float32), expected)
    pred = predict(model, X[idx])
    np.testing.assert_allclose(pred, saved.y_hat, atol=ATOL, rtol=0)
    target = y[idx].ravel()
    error = pred.astype(float) - target.astype(float)
    np.testing.assert_allclose(error, saved.error, atol=ATOL, rtol=0)
    return pd.DataFrame(dict(**meta, row_id=ids[idx], subject=s[idx],
                             force=X[idx, 5], R=X[idx, 4], y=target,
                             y_hat_raw=pred, y_hat=pred, error=error, split=role))


def replay_seed(args, data, splits, seed, digest):
    X, y, s, ids = data
    src, dst = (root / f"seed_{seed}" for root in (args.source, args.out))
    selected = read(src / "selected_params.csv")
    require(len(selected) == 9 and set(selected.Fold) == set(splits), "Fold coverage")
    saved = {r: read(src / f"{n}.csv") for r, n in
             (("train", "train_predictions"), ("test", "predictions"))}
    keys = ["Fold", "inner_fold", "role", "subject", "row_id"]
    expected = assignments(data, splits, seed)
    canonical = lambda d: d[keys].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(canonical(expected),
                                  canonical(read(src / "fold_assignments.csv")),
                                  check_dtype=False)
    frames, paths = {"train": [], "test": []}, set()
    for _, row in selected.iterrows():
        fold = int(row.Fold)
        tr, te, _ = splits[fold]
        path = (args.source / row.model_path).resolve()
        require(path.is_relative_to(src.resolve()), "Invalid checkpoint path")
        require(path not in paths, "Repeated checkpoint")
        paths.add(path)
        c = torch.load(path, map_location="cpu", weights_only=True)
        meta = dict(dataset="cf", model=MODEL, mode="full", seed=seed,
                    Fold=fold, test_subject=int(s[te][0]))
        require(c["metadata"] == meta, "Checkpoint metadata mismatch")
        require(c["npz_sha256"] == digest, "NPZ hash mismatch")
        require(c["params"] == json.loads(row.params), "Parameters mismatch")
        require(c["grid_index"] == row.grid_index, "Grid mismatch")
        e = int(row.refit_epochs)
        require(31 <= e <= 240 and e == c["refit_epochs"], "Epoch mismatch")
        require(c["optimizer_steps"] == row.optimizer_steps == 30+2*(e-30), "Steps")
        for key, idx in (("train_row_ids", tr), ("test_row_ids", te)):
            np.testing.assert_array_equal(c[key].numpy(), ids[idx])
        model = PlainMLP(X[tr], y[tr]).cpu()
        for key in ("x_mean", "x_std"):
            torch.testing.assert_close(c["state_dict"][key], getattr(model, key),
                                       atol=0, rtol=0)
        require(all(torch.isfinite(v).all() for v in c["state_dict"].values()),
                "Nonfinite checkpoint")
        model.load_state_dict(c["state_dict"], strict=True)
        require(sum(p.numel() for p in model.parameters()) == 13553, "Parameter count")
        model.eval()
        for role, idx in (("train", tr), ("test", te)):
            frames[role].append(replay_rows(model, data, idx,
                                saved[role].loc[saved[role].Fold.eq(fold)], meta, role))
        print(f"PASS seed={seed} fold={fold}", flush=True)
    require(paths == {p.resolve() for p in (src/"models").rglob("*.pt")}, "Coverage")
    dst.mkdir(parents=True, exist_ok=False)
    for role, name in (("train", "train_predictions"), ("test", "predictions")):
        frame = pd.concat(frames[role], ignore_index=True)
        require(len(frame) == len(saved[role]), "Prediction coverage")
        save(dst / f"{name}.csv", frame)
    save(dst / "selected_params.csv", selected)
    save(dst / "fold_assignments.csv", expected)
    return selected


def main():
    p = argparse.ArgumentParser()
    for key in ("npz", "source", "out"):
        p.add_argument(f"--{key}", required=True, type=Path)
    args = p.parse_args()
    configure_imports()
    torch.set_num_threads(1)
    digest = hashlib.sha256(args.npz.read_bytes()).hexdigest()
    data = load_data(args.npz)
    splits = build_splits(data)
    require(len(splits) == 9, "Expected nine LOSO folds")
    args.out.mkdir(parents=True, exist_ok=False)
    selected = pd.concat([replay_seed(args, data, splits, seed, digest)
                          for seed in SEEDS], ignore_index=True)
    require(len(selected) == 27, "Expected 27 checkpoints")
    save(args.out / "selected_params.csv", selected)
    print("PASS: 27/27 PlainMLP checkpoints; no training.")


if __name__ == "__main__":
    main()

# Assumes compact run_plain.py APIs and dataset-relative checkpoint paths.
# Recreates CSVs without copying weights; model_path remains source-relative.
# Prediction tolerance=1e-5 absolute; normalization and identities are exact.
# Not execution-tested.
