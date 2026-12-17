# Chrome-authored checkpoint replay, with Chrome-authored native API corrections.
import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import pandas as pd
import torch
from r_only import attach_route
SEEDS = (2026, 2027, 2028)
N_FOLDS = 27
ATOL = 1e-5
RTOL = 0.0
DELTA_ATOL = 1e-7
NORM_KEYS = ("phys_mean", "phys_std", "force_mean", "force_std")

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def evidence(path):
    return {"path": str(Path(path).resolve()), "sha256": sha256(path)}

def tensor(x, indices):
    return torch.as_tensor(np.asarray(x)[indices], dtype=torch.float32)

def close(actual, expected, message, atol=ATOL):
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float64),
        np.asarray(expected, dtype=np.float64),
        atol=atol, rtol=RTOL, err_msg=message)

def load_checkpoint(path, seed, fold, inputs):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(model="branch_r_only", force_route="R_only",
                    dataset="wf", mode="full", seed=seed, Fold=fold)
    for key, value in expected.items():
        require(ckpt["metadata"][key] == value, f"Metadata mismatch: {key}")
    for key in ("npz", "trainer"):
        require(ckpt[f"{key}_sha256"] == inputs[key]["sha256"],
                f"{key} hash mismatch")
    return ckpt

def verify_split(ckpt, data, tr, te):
    _, _, _, s, ids = map(np.asarray, data)
    for key, indices in (("train_row_ids", tr), ("test_row_ids", te)):
        np.testing.assert_array_equal(
            np.asarray(ckpt[key]).ravel(), ids[indices].ravel())
    train, test = np.unique(s[tr]), np.unique(s[te])
    require(len(test) == 1 and not np.intersect1d(train, test).size,
            "Invalid LOSO subject partition")
    np.testing.assert_array_equal(
        np.sort(np.asarray(ckpt["train_subjects"]).ravel()), train)
    np.testing.assert_array_equal(
        np.asarray(ckpt["test_subject"]).ravel(), test)

def restore_model(bf, trainer, data, tr, ckpt, seed):
    raw, F, y, _, _ = data
    model = bf.initialize_model(
        trainer, tensor(raw, tr), tensor(F, tr), tensor(y, tr),
        ckpt["params"], seed, "full")
    fresh, saved = model.state_dict(), ckpt["state_dict"]
    for name in NORM_KEYS:
        keys = [k for k in fresh if k == name or k.endswith("." + name)]
        require(len(keys) == 1, f"Missing/ambiguous normalization: {name}")
        k = keys[0]
        require(torch.isfinite(fresh[k]).all(), f"Invalid normalization: {k}")
        torch.testing.assert_close(fresh[k], saved[k], atol=0, rtol=0)
        if name.endswith("_std"):
            require((fresh[k] > 0).all(), f"Nonpositive scale: {k}")
    require(all(torch.isfinite(v).all() for v in saved.values()
                if torch.is_tensor(v)), "Nonfinite checkpoint state")
    model.load_state_dict(saved, strict=True)
    counts = lambda: (sum(p.numel() for p in model.parameters()),
                      sum(p.numel() for p in model.parameters() if p.requires_grad))
    before = counts()
    route = attach_route(model)
    require(counts() == before, "Routing changed parameter counts")
    return model.eval(), route, before

def load_predictions(path, seed, data):
    df = pd.read_csv(path, float_precision="round_trip")
    cols = ["model", "seed", "Fold", "subject", "row_id",
            "split", "y", "y_hat", "force", "R"]
    require(set(cols).issubset(df.columns), f"Missing columns: {path}")
    require(df.split.isin(["train", "test"]).all(), "Invalid split")
    df = df.loc[df.split.eq("test")].copy()
    require(not df.empty and not df[cols].isna().any().any(), "Invalid test rows")
    require(df.seed.eq(seed).all(), "Seed mismatch")
    require(df.model.eq("branch_full").all(), "Unexpected source model")
    require(not df.row_id.duplicated().any(), "Duplicate test row IDs")
    numeric = ["seed", "Fold", "subject", "row_id", "y", "y_hat", "force", "R"]
    require(np.isfinite(df[numeric].to_numpy(float)).all(), "Nonfinite CSV")
    for key in ("row_id", "Fold"):
        require((df[key] == np.floor(df[key])).all(), f"Noninteger {key}")
        df[key] = df[key].astype(np.int64)
    require(df.y_hat.between(85 - ATOL, 100 + ATOL).all(), "Invalid y_hat")
    require(df.subject.nunique() == df.Fold.nunique() == N_FOLDS, "LOSO coverage")
    np.testing.assert_array_equal(np.sort(df.row_id), np.sort(data[4]))
    return df

def verify_rows(saved, data, te, fold):
    raw, F, y, s, ids = map(np.asarray, data)
    g = saved.loc[saved.Fold.eq(fold)].copy()
    expected_ids = ids[te].ravel()
    np.testing.assert_array_equal(np.sort(g.row_id), np.sort(expected_ids))
    g = g.set_index("row_id").loc[expected_ids].reset_index()
    np.testing.assert_array_equal(g.subject, s[te].ravel())
    for key, value in (("y", y[te]), ("force", F[te]), ("R", raw[te, 4])):
        close(g[key], np.asarray(value, dtype=np.float32).ravel(), f"{key} mismatch")
    return g

def verify_delta(model, data, te, seed, fold):
    x, F = tensor(data[0], te), tensor(data[1], te)
    require(len(F) >= 2 and F.max() > F.min(), "Vacuous force shuffle")
    rng = torch.Generator(device="cpu").manual_seed(seed * 100 + fold)
    shuffled = F[torch.randperm(len(F), generator=rng)]
    if torch.equal(F, shuffled):
        shuffled = F.roll(1, dims=0)
    require(not torch.equal(F, shuffled), "Ineffective force shuffle")
    with torch.no_grad():
        a = model(x, F)["delta"].detach().clone()
        b = model(x, shuffled)["delta"].detach().clone()
    require(torch.isfinite(a).all() and torch.isfinite(b).all(), "Nonfinite delta")
    torch.testing.assert_close(a, b, atol=DELTA_ATOL, rtol=0)
    return dict(delta_force_invariance_verified=True,
                delta_shuffle_seed=seed * 100 + fold,
                delta_shuffle_changed_rows=int((F != shuffled).reshape(len(F), -1).any(1).sum()),
                delta_max_absolute_difference=float((a - b).abs().max()))

def replay_fold(br, bf, trainer, data, tr, te, saved, path, seed, fold, inputs):
    ev = evidence(path)
    ckpt = load_checkpoint(path, seed, fold, inputs)
    verify_split(ckpt, data, tr, te)
    g = verify_rows(saved, data, te, fold)
    model, route, counts = restore_model(bf, trainer, data, tr, ckpt, seed)
    calls = []
    def observer(module, args):
        require(torch.count_nonzero(args[0]).item() == 0, "Nonzero force input")
        calls.append(int(args[0].shape[0]))
    hook = model.base.force_mlp.register_forward_pre_hook(observer)
    try:
        with torch.no_grad():
            result = br.predict(model, data[0][te], data[1][te])
        pred = result["y"]
        if torch.is_tensor(pred):
            pred = pred.detach().cpu().numpy()
        pred = np.asarray(pred, dtype=np.float64).ravel()
        require(bool(calls), "Prediction did not exercise force_mlp")
        delta = verify_delta(model, data, te, seed, fold)
    finally:
        hook.remove()
        route.remove()
    require(len(pred) == len(g) and np.isfinite(pred).all(), "Invalid replay")
    require(((pred >= 85) & (pred <= 100)).all(), "Invalid replay bounds")
    close(pred, g.y_hat, f"Prediction mismatch: {seed}/{fold}")
    require(sha256(path) == ev["sha256"], "Checkpoint changed")
    g["source_model"], g["model"] = g.model.copy(), "branch_r_only"
    g["force_route"], g["saved_y_hat"], g["replayed_y_hat"] = "R_only", g.y_hat, pred
    g["replay_difference"] = pred - g.saved_y_hat
    g["replay_match"] = g.replay_difference.abs().le(ATOL)
    audit = dict(seed=seed, Fold=fold, subject=int(g.subject.iloc[0]),
                 n_train_rows=len(tr), n_test_rows=len(te), n_parameters=counts[0],
                 n_trainable_parameters=counts[1], normalization_verified=True,
                 checkpoint_tags_verified=True, split_verified=True,
                 force_mlp_zero_input_verified=True, n_force_mlp_calls=len(calls),
                 all_predictions_match=True, checkpoint_path=ev["path"],
                 checkpoint_sha256=ev["sha256"],
                 max_absolute_difference=float(g.replay_difference.abs().max()), **delta)
    return g, audit

def outer_splits(br, data):
    n, s = len(data[4]), np.asarray(data[3])
    splits = [(int(k), np.asarray(tr), np.asarray(te))
              for k, tr, te in br.outer_splits(data)]
    require(sorted(k for k, _, _ in splits) == list(range(1, 28)), "Fold coverage")
    for _, tr, te in splits:
        require(len(tr) and len(te), "Empty partition")
        np.testing.assert_array_equal(np.sort(np.r_[tr, te]), np.arange(n))
        require(len(np.unique(s[te])) == 1, "Invalid held-out subject")
        require(not np.intersect1d(s[tr], s[te]).size, "Subject leakage")
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _, _, te in splits])), np.arange(n))
    return splits

def main():
    p = argparse.ArgumentParser()
    for key in ("core", "npz", "trainer", "runs", "out"):
        p.add_argument(f"--{key}", required=True, type=Path)
    a = p.parse_args()
    require(not a.out.exists(), "Output directory must be fresh")
    torch.set_num_threads(1)
    require(not torch.cuda.is_initialized(), "CUDA initialized")
    sys.path.insert(0, str(a.core.resolve()))
    br, bf, core = map(importlib.import_module, ("branch_run", "branch_fit", "ch5_core"))
    inputs = {k: evidence(getattr(a, k)) for k in ("npz", "trainer")}
    trainer = core.load_trainer(str(a.trainer.resolve()))
    data = br.load_data(a.npz)
    raw, F, y, s, ids = map(np.asarray, data)
    n = len(ids)
    require(raw.shape == (n, 5) and len(F) == len(y) == len(s) == n, "Data shape")
    require(all(np.isfinite(v).all() for v in (raw, F, y, s, ids)), "Nonfinite data")
    require(len(np.unique(s)) == N_FOLDS, "Expected 27 subjects")
    np.testing.assert_array_equal(ids.ravel(), np.arange(n))
    splits = outer_splits(br, data)
    frames, audits = [], []
    for seed in SEEDS:
        root = a.runs / f"seed_{seed}"
        path = root / "predictions.csv"
        inputs[f"predictions_{seed}"] = evidence(path)
        saved = load_predictions(path, seed, data)
        models = root / "models" / "branch_full"
        expected = {models / f"fold_{k:03d}.pt" for k in range(1, 28)}
        require(set(models.glob("fold_*.pt")) == expected, "Checkpoint coverage")
        for fold, tr, te in splits:
            rows, audit = replay_fold(br, bf, trainer, data, tr, te, saved,
                                      models / f"fold_{fold:03d}.pt", seed, fold, inputs)
            frames.append(rows)
            audits.append(audit)
            print(f"PASS seed={seed} fold={fold}: {audit['max_absolute_difference']:.8g}")
    rows, audit = pd.concat(frames, ignore_index=True), pd.DataFrame(audits)
    require(len(audit) == 81 and len(rows) == 3 * n, "Incomplete replay")
    require(not audit.duplicated(["seed", "Fold"]).any(), "Duplicate checkpoints")
    require(not rows.duplicated(["seed", "row_id"]).any(), "Duplicate predictions")
    require(rows.replay_match.all() and audit.delta_force_invariance_verified.all(), "Replay failed")
    require(audit.delta_shuffle_changed_rows.gt(0).all(), "Vacuous delta check")
    require(audit.n_parameters.nunique() == audit.n_trainable_parameters.nunique() == 1, "Parameter counts")
    for r in audit.itertuples(index=False):
        inputs[f"checkpoint_{r.seed}_{r.Fold}"] = dict(path=r.checkpoint_path, sha256=r.checkpoint_sha256)
    for ev in inputs.values():
        require(sha256(ev["path"]) == ev["sha256"], "Input changed")
    require(not torch.cuda.is_initialized(), "CUDA initialized during replay")
    a.out.mkdir(parents=True)
    rows.to_csv(a.out / "replayed_predictions.csv", index=False, float_format="%.17g")
    audit.to_csv(a.out / "fold_replay_audit.csv", index=False, float_format="%.17g")
    summary = dict(status="pass", seeds=list(SEEDS), n_checkpoints=81, n_subjects=27,
                   n_predictions=len(rows), model="branch_r_only", force_route="R_only",
                   normalization_verified=True, normalization_atol=0, csv_atol=ATOL,
                   prediction_atol=ATOL, prediction_rtol=0, delta_atol=DELTA_ATOL,
                   delta_force_invariance_verified=True, delta_rtol=0,
                   max_prediction_difference=float(audit.max_absolute_difference.max()),
                   max_delta_difference=float(audit.delta_max_absolute_difference.max()),
                   device="cpu", model_retraining=False, screening_applied=False)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    outputs = {f.name: sha256(f) for f in sorted(a.out.iterdir()) if f.is_file()}
    (a.out / "hashes.json").write_text(json.dumps(dict(inputs=inputs, outputs=outputs), indent=2))
    print(f"PASS: 81 checkpoints, {len(rows)} predictions; output={a.out}")

if __name__ == "__main__":
    main()
