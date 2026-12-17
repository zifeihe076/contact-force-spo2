# gate_main.py
import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import audit_mae_routes as ar
import run_force_core as base
import record_runtime
import review_gate

SEEDS = [2026, 2027, 2028]
FOLDS = range(1, 10)
N_PARAMS = 339


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_opener(study, data, splits, cfg, manifest, selected):
    study = Path(study).resolve()
    index = {}

    for row in selected.itertuples(index=False):
        key = (int(row.seed), int(row.Fold))
        require(key not in index, f"Duplicate selection: {key}")
        index[key] = row

    expected = {(seed, fold) for seed in SEEDS for fold in FOLDS}
    require(set(index) == expected, "Incomplete checkpoint coverage")

    def open_fold(npz, pt, seed, fold, sha):
        require(Path(npz).resolve() == Path(cfg["npz"]).resolve(),
                "NPZ path mismatch")

        pt = Path(pt).resolve()
        digest = sha256(pt)
        require(digest == sha, "Checkpoint SHA256 mismatch")

        key = (int(seed), int(fold))
        require(key in index, f"Missing checkpoint selection: {key}")

        row = index[key]
        split = splits[int(fold)]
        held, tr, te, inner = split
        require(not np.intersect1d(tr, te).size,
                "Outer partition leakage")

        saved_path = (study/Path(row.model_path)).resolve()
        require(saved_path == pt, "Selected checkpoint path mismatch")

        model, audit, state = ar.restore(
            study, row, data, split, cfg, manifest)

        n_params = sum(p.numel() for p in model.parameters())
        require(n_params == N_PARAMS,
                f"Expected {N_PARAMS} parameters, got {n_params}")

        require(sha256(pt) == digest,
                "Checkpoint changed during restoration")

        model.cpu().eval()
        return data, model, tr, te

    return open_fold


def load_selected(study):
    path = study/"selected_params.csv"
    d = pd.read_csv(path, float_precision="round_trip")

    cols = ["dataset", "model", "seed", "Fold", "model_path"]
    require(set(cols) <= set(d.columns), "Missing selection columns")

    d = d[d["dataset"].eq("cf") & d["model"].eq("full")].copy()
    d = d[d["seed"].isin(SEEDS)].copy()

    require(d[cols].notna().all().all(), "Missing selection values")
    require(not d.duplicated(["seed", "Fold"]).any(),
            "Duplicate checkpoint selection")

    expected = {(s, f) for s in SEEDS for f in FOLDS}
    observed = set(zip(d["seed"], d["Fold"]))
    require(observed == expected, "Incorrect seed/fold coverage")
    require(len(d) == 27, "Expected 27 selected checkpoints")

    return d.sort_values(["seed", "Fold"]).reset_index(drop=True)


def build_index(study, selected):
    rows = []

    for row in selected.itertuples(index=False):
        pt = (study/Path(row.model_path)).resolve()

        require(pt.is_relative_to(study), "Checkpoint escapes study")
        require(pt.is_file(), f"Missing checkpoint: {pt}")

        digest = sha256(pt)

        if hasattr(row, "sha256") and pd.notna(row.sha256):
            require(row.sha256 == digest, "Recorded SHA256 mismatch")

        rows.append(dict(
            seed=int(row.seed),
            Fold=int(row.Fold),
            model_path=str(pt),
            sha256=digest))

    index = pd.DataFrame(rows)
    require(len(index) == 27, "Incorrect checkpoint index size")
    require(index["model_path"].is_unique, "Repeated checkpoint path")

    return index


@contextmanager
def patch_open_fold(opener):
    original = record_runtime.open_fold

    # Handle review_gate importing open_fold directly.
    direct = getattr(review_gate, "open_fold", None)
    patch_direct = direct is original

    record_runtime.open_fold = opener

    if patch_direct:
        review_gate.open_fold = opener

    try:
        yield
    finally:
        record_runtime.open_fold = original

        if patch_direct:
            review_gate.open_fold = direct


def main():
    parser = argparse.ArgumentParser()

    for name in ("study", "config", "out"):
        parser.add_argument("--"+name, type=Path, required=True)

    args = parser.parse_args()
    study = args.study.resolve()
    out = args.out.resolve()

    require(study.is_dir(), "Missing study directory")
    require(not out.exists() or not any(out.iterdir()),
            "Output must be fresh")

    torch.set_num_threads(1)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    cfg = config["datasets"]["cf"]

    manifest = ar.verify_manifest(study, {})
    data = base.load_data(cfg["npz"])
    splits = base.folds(
        base.load_splits(cfg["splits"], data), data)

    require(set(splits) == set(FOLDS), "Incorrect outer folds")
    selected = load_selected(study)
    index = build_index(study, selected)

    opener = make_opener(
        study, data, splits, cfg, manifest, selected)

    with patch_open_fold(opener):
        review_gate.run_gate(
            cfg["npz"], index, SEEDS, FOLDS, None, out)

    for row in index.itertuples(index=False):
        require(sha256(row.model_path) == row.sha256,
                "Checkpoint changed during gate execution")

    index.to_csv(out/"gate_model_index.csv", index=False)

    print(f"Gate execution completed: {out}")


if __name__ == "__main__":
    main()
