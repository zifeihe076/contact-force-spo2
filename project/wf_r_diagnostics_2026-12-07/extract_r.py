# Chrome-authored diagnostics, with Chrome-authored no_force mode correction.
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
import torch.nn.functional as tF
from r_only import attach_route
SEEDS = (2026, 2027, 2028)
MODELS = ("branch_full", "branch_r_only", "branch_no_force")
N_SUBJECTS = 27
ATOL = 1e-5
NORM_KEYS = ("phys_mean", "phys_std", "force_mean", "force_std")
SPLIT_COLS = ["Fold", "test_subject", "inner_fold", "role", "row_id", "subject"]
OUTPUT_KEYS = ("r_corr", "spo2_phys", "delta", "y")
SAVED_KEYS = dict(r_corr="r_corr", spo2_phys="spo2_phys", delta="delta", y="y_hat")
PROBES = ("zero_correction", "train_mean_correction", "force_neutral")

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
    return dict(path=str(Path(path).resolve()), sha256=sha256(path))

def close(a, b, message, atol=ATOL):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    require(a.shape == b.shape, f"Shape mismatch: {message}")
    require(np.isfinite(a).all() and np.isfinite(b).all(), message)
    np.testing.assert_allclose(a, b, atol=atol, rtol=0, err_msg=message)

def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cpu")

def array(x, n):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    x = np.asarray(x, dtype=np.float64).ravel()
    require(len(x) == n and np.isfinite(x).all(), "Invalid output array")
    return x

def native_mode(model):
    return "no_force" if model == "branch_no_force" else "full"

def source_model(model):
    return "branch_no_force" if model == "branch_no_force" else "branch_full"

def run_dir(args, model, seed):
    if model == "branch_r_only":
        return args.r_only / "runs" / f"seed_{seed}"
    folder = "ppg" if model == "branch_no_force" else "full"
    return args.controls / "runs" / "wf" / folder / f"seed_{seed}"

def load_assignments(path):
    df = pd.read_csv(path, float_precision="round_trip")
    require(set(SPLIT_COLS).issubset(df.columns), "Missing split columns")
    df = df[SPLIT_COLS].copy()
    require(not df.empty and not df.isna().any().any(), "Invalid assignments")
    require(df.role.isin(["outer_train", "outer_test", "inner_train", "inner_val"]).all(), "Invalid role")
    for key in ("Fold", "test_subject", "inner_fold", "row_id", "subject"):
        x = df[key].to_numpy(dtype=np.float64)
        require(np.isfinite(x).all() and (x == np.floor(x)).all(), key)
        df[key] = x.astype(np.int64)
    require(not df.duplicated().any(), "Duplicate assignments")
    require(set(df.Fold) == set(range(1, 28)), "Invalid fold coverage")
    require(df.subject.nunique() == N_SUBJECTS, "Invalid subject coverage")
    return df.sort_values(SPLIT_COLS).reset_index(drop=True)

def saved_split(assignments, data, fold, ckpt):
    _, _, _, s, ids = map(np.asarray, data)
    s, ids = s.ravel(), ids.ravel()
    lookup = {int(r): i for i, r in enumerate(ids)}
    g = assignments.loc[assignments.Fold.eq(fold)]
    require(g.test_subject.nunique() == 1, "Ambiguous held-out subject")
    held = int(g.test_subject.iloc[0])
    partitions = []
    for role, key in (("outer_train", "train_row_ids"), ("outer_test", "test_row_ids")):
        part = g.loc[g.role.eq(role)]
        require(not part.empty and part.inner_fold.eq(0).all(), role)
        require(not part.row_id.duplicated().any(), "Duplicate split IDs")
        indices = np.asarray([lookup[int(r)] for r in part.row_id])
        np.testing.assert_array_equal(s[indices], part.subject)
        saved_ids = np.asarray(ckpt[key]).ravel()
        np.testing.assert_array_equal(np.sort(saved_ids), np.sort(part.row_id))
        partitions.append(np.asarray([lookup[int(r)] for r in saved_ids]))
    tr, te = partitions
    np.testing.assert_array_equal(np.sort(np.r_[tr, te]), np.arange(len(ids)))
    require(np.all(s[te] == held) and np.all(s[tr] != held), "LOSO leakage")
    np.testing.assert_array_equal(np.sort(np.asarray(ckpt["train_subjects"]).ravel()), np.unique(s[tr]))
    np.testing.assert_array_equal(np.asarray(ckpt["test_subject"]).ravel(), [held])
    inner = g.loc[g.role.isin(["inner_train", "inner_val"])]
    require(set(inner.inner_fold) == {1, 2, 3}, "Missing inner folds")
    train_ids, validation_ids = set(ids[tr]), []
    for _, h in inner.groupby("inner_fold"):
        a = h.loc[h.role.eq("inner_train")]
        b = h.loc[h.role.eq("inner_val")]
        require(not a.empty and not b.empty, "Empty inner partition")
        require(not a.row_id.duplicated().any(), "Duplicate inner train IDs")
        require(not b.row_id.duplicated().any(), "Duplicate inner val IDs")
        ai, bi = set(a.row_id), set(b.row_id)
        require(not ai & bi and ai | bi == train_ids, "Inner row leakage")
        require(not set(a.subject) & set(b.subject), "Inner subject leakage")
        require(h.subject.ne(held).all(), "Held-out subject in inner split")
        np.testing.assert_array_equal(s[[lookup[int(r)] for r in h.row_id]], h.subject)
        validation_ids.extend(b.row_id.tolist())
    require(len(validation_ids) == len(train_ids) and set(validation_ids) == train_ids, "Inner validation coverage")
    return tr, te, held

def load_checkpoint(path, model, seed, fold, inputs):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    meta = ckpt["metadata"]
    expected = dict(model=model, dataset="wf", mode=native_mode(model), seed=seed, Fold=fold)
    for key, value in expected.items():
        require(meta[key] == value, f"Metadata mismatch: {path}/{key}")
    if model == "branch_r_only":
        require(meta["force_route"] == "R_only", "Incorrect route tag")
    else:
        require(meta.get("force_route") != "R_only", "Unexpected route tag")
    for key in ("npz", "trainer"):
        require(ckpt[f"{key}_sha256"] == inputs[key]["sha256"], f"Checkpoint {key} hash mismatch")
    return ckpt

def restore_model(bf, trainer, data, tr, ckpt, model_id, seed):
    raw, F, y = data[:3]
    model = bf.initialize_model(trainer, tensor(raw[tr]), tensor(F[tr]), tensor(y[tr]), ckpt["params"], seed, native_mode(model_id))
    fresh, saved = model.state_dict(), ckpt["state_dict"]
    for name in NORM_KEYS:
        keys = [k for k in fresh if k == name or k.endswith("." + name)]
        require(len(keys) == 1, f"Missing/ambiguous normalization: {name}")
        k = keys[0]
        require(torch.isfinite(fresh[k]).all(), f"Invalid normalization: {k}")
        torch.testing.assert_close(fresh[k], saved[k], atol=0, rtol=0)
        if name.endswith("_std"):
            require((fresh[k] > 0).all(), f"Nonpositive scale: {k}")
    require(all(torch.isfinite(v).all() for v in saved.values() if torch.is_tensor(v)), "Nonfinite checkpoint state")
    model.load_state_dict(saved, strict=True)
    model.eval()
    counts = parameter_counts(model)
    route = attach_route(model) if model_id == "branch_r_only" else None
    require(parameter_counts(model) == counts, "Routing changed parameters")
    return model, route, counts

def parameter_counts(model):
    return (sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad))

def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}

def verify_state(model, original):
    current = model.state_dict()
    require(set(current) == set(original), "State keys changed")
    for key in original:
        torch.testing.assert_close(current[key], original[key], atol=0, rtol=0)

def load_predictions(path, model, seed, data):
    df = pd.read_csv(path, float_precision="round_trip")
    cols = ["model", "seed", "Fold", "subject", "row_id", "split", "y", "force", "R", *SAVED_KEYS.values()]
    require(set(cols).issubset(df.columns), "Missing prediction columns")
    require(df.split.isin(["train", "test"]).all(), "Invalid split")
    df = df.loc[df.split.eq("test")].copy()
    require(not df.empty and not df[cols].isna().any().any(), "Invalid CSV")
    require(df.model.eq(source_model(model)).all(), "Source model mismatch")
    require(df.seed.eq(seed).all(), "Seed mismatch")
    require(not df.row_id.duplicated().any(), "Duplicate test IDs")
    numeric = [k for k in cols if k not in ("model", "split")]
    require(np.isfinite(df[numeric].to_numpy(float)).all(), "Nonfinite CSV")
    require(df.y_hat.between(85 - ATOL, 100 + ATOL).all(), "Invalid y_hat")
    for key in ("Fold", "row_id", "subject"):
        require(df[key].mod(1).eq(0).all(), f"Noninteger {key}")
        df[key] = df[key].astype(np.int64)
    np.testing.assert_array_equal(np.sort(df.row_id), np.sort(np.asarray(data[4]).ravel()))
    require(df.subject.nunique() == df.Fold.nunique() == N_SUBJECTS, "Incomplete test coverage")
    return df

def verify_rows(saved, data, te, fold):
    raw, F, y, s, ids = map(np.asarray, data)
    expected_ids = ids[te].ravel()
    g = saved.loc[saved.Fold.eq(fold)].copy()
    np.testing.assert_array_equal(np.sort(g.row_id), np.sort(expected_ids))
    g = g.set_index("row_id").loc[expected_ids].reset_index()
    np.testing.assert_array_equal(g.subject, s[te].ravel())
    for key, value in (("y", y[te]), ("force", F[te]), ("R", raw[te, 4])):
        close(g[key], np.asarray(value, dtype=np.float32).ravel(), key)
    return g

def predict_outputs(br, model, raw, F):
    require(not model.training, "Model must be in eval mode")
    with torch.no_grad():
        result = br.predict(model, raw, F)
    outputs = {k: array(result[k], len(raw)) for k in OUTPUT_KEYS}
    require(((outputs["y"] >= 85) & (outputs["y"] <= 100)).all(), "Prediction outside WF bounds")
    return outputs

def physical_parameters(model):
    with torch.no_grad():
        alpha = tF.softplus(model.base.alpha_raw) + 1e-6
        beta = model.base.beta
    require(alpha.numel() == beta.numel() == 1, "Expected scalar alpha/beta")
    require(torch.isfinite(alpha).all() and torch.isfinite(beta).all(), "Nonfinite physical parameters")
    return float(alpha.item()), float(beta.item())

def verify_saved_outputs(natural, saved):
    errors = {}
    for key, csv_key in SAVED_KEYS.items():
        expected = saved[csv_key].to_numpy(dtype=np.float64)
        close(natural[key], expected, f"Saved {csv_key} mismatch")
        errors[f"max_{key}_replay_difference"] = float(np.abs(natural[key] - expected).max())
    return errors

def train_mean_correction(br, model, raw, F):
    captured = []
    def capture(module, inputs, output):
        require(torch.is_tensor(output), "Expected tensor correction")
        require(torch.isfinite(output).all(), "Nonfinite correction")
        captured.append(output.detach().cpu().clone())
    hook = model.base.r_correction_mlp.register_forward_hook(capture)
    try:
        predict_outputs(br, model, raw, F)
    finally:
        hook.remove()
    require(bool(captured), "Correction MLP not exercised")
    values = torch.cat(captured, dim=0)
    require(values.shape[0] == len(raw), "Training correction coverage")
    mean = values.double().mean(dim=0, keepdim=True)
    require(mean.numel() == 1, "Expected scalar correction")
    return mean

def correction_probe(br, model, raw, F, correction=None):
    calls = []
    def replace(module, inputs, output):
        require(torch.is_tensor(output), "Expected tensor correction")
        calls.append(output.shape[0])
        if correction is None:
            return torch.zeros_like(output)
        value = correction.to(device=output.device, dtype=output.dtype)
        require(value.shape[1:] == output.shape[1:], "Correction shape")
        return value.expand_as(output).clone()
    hook = model.base.r_correction_mlp.register_forward_hook(replace)
    try:
        result = predict_outputs(br, model, raw, F)
    finally:
        hook.remove()
    require(sum(calls) == len(raw), "Incomplete correction probe")
    return result

def force_neutral_probe(br, model, raw, F, natural):
    calls = []
    def neutralize(module, inputs):
        require(len(inputs) == 1 and torch.is_tensor(inputs[0]), "Unexpected R-MLP input signature")
        x = inputs[0]
        require(x.ndim == 2 and x.shape[1] == 2, "Expected normalized [R,F]")
        modified = x.clone()
        modified[:, 1] = 0
        torch.testing.assert_close(modified[:, 0], x[:, 0], atol=0, rtol=0)
        calls.append(len(x))
        return (modified,)
    hook = model.base.r_correction_mlp.register_forward_pre_hook(neutralize, prepend=False)
    try:
        result = predict_outputs(br, model, raw, F)
    finally:
        hook.remove()
    require(sum(calls) == len(raw), "Incomplete force-neutral probe")
    close(result["delta"], natural["delta"], "Force-neutral delta changed")
    return result

def r_derivatives(model, raw, F, natural, batch_size=256):
    require(not model.training, "Autograd requires eval-mode model")
    dr, df, replayed_rc = [], [], []
    for start in range(0, len(raw), batch_size):
        stop = min(start + batch_size, len(raw))
        with torch.enable_grad():
            x = tensor(raw[start:stop]).detach().clone().requires_grad_(True)
            f = tensor(F[start:stop]).detach().clone().requires_grad_(True)
            result = model(x, f)
            rc = result["r_corr"]
            require(rc.numel() == len(x), "Expected scalar Rc per row")
            require(torch.isfinite(rc).all(), "Nonfinite corrected R")
            require(rc.requires_grad, "Corrected R detached from autograd")
            gx, gf = torch.autograd.grad(outputs=rc.sum(), inputs=(x, f), create_graph=False, retain_graph=False, allow_unused=True)
            if gx is None:
                gx = torch.zeros_like(x)
            if gf is None:
                gf = torch.zeros_like(f)
            require(gx.shape == x.shape and gf.shape == f.shape, "Gradient shape mismatch")
            require(torch.isfinite(gx).all() and torch.isfinite(gf).all(), "Nonfinite derivatives")
            require(gf.numel() == len(x), "Expected scalar force per row")
            dr.append(array(gx[:, 4], len(x)))
            df.append(array(gf, len(x)))
            replayed_rc.append(array(rc, len(x)))
    dr, df = np.concatenate(dr), np.concatenate(df)
    close(np.concatenate(replayed_rc), natural["r_corr"], "Autograd forward differs from native prediction")
    require(len(dr) == len(df) == len(raw), "Derivative coverage mismatch")
    return dr, df

def extract_outputs(br, model, data, tr, te, model_id):
    raw, F = data[:2]
    original = snapshot(model)
    counts = parameter_counts(model)
    parameter_ids = [id(p) for p in model.parameters()]
    calls = []
    gradients = [None if p.grad is None else p.grad.detach().clone() for p in model.parameters()]
    def observer(module, inputs):
        x = inputs[0]
        require(torch.is_tensor(x), "Invalid force MLP input")
        if model_id == "branch_r_only":
            require(torch.count_nonzero(x).item() == 0, "R-only force MLP received nonzero input")
        calls.append(len(x))
    hook = model.base.force_mlp.register_forward_pre_hook(observer)
    try:
        natural = predict_outputs(br, model, raw[te], F[te])
        require(bool(calls), "Force MLP not exercised")
        mean = train_mean_correction(br, model, raw[tr], F[tr])
        zero = correction_probe(br, model, raw[te], F[te])
        constant = correction_probe(br, model, raw[te], F[te], mean)
        neutral = force_neutral_probe(br, model, raw[te], F[te], natural)
        dr, df = r_derivatives(model, raw[te], F[te], natural)
        restored = predict_outputs(br, model, raw[te], F[te])
    finally:
        hook.remove()
    for key in OUTPUT_KEYS:
        close(restored[key], natural[key], f"Probe changed natural {key}")
    verify_state(model, original)
    require(parameter_counts(model) == counts, "Parameter counts changed")
    require([id(p) for p in model.parameters()] == parameter_ids, "Parameter identities changed")
    for p, previous in zip(model.parameters(), gradients):
        if previous is None:
            require(p.grad is None, "Unexpected accumulated gradient")
        else:
            require(p.grad is not None, "Existing gradient removed")
            torch.testing.assert_close(p.grad, previous, atol=0, rtol=0)
    alpha, beta = physical_parameters(model)
    probes = dict(zero_correction=zero, train_mean_correction=constant, force_neutral=neutral)
    return natural, probes, float(mean.item()), alpha, beta, dr, df

def replay_fold(br, bf, trainer, data, assignments, saved, path, model_id, seed, fold, inputs):
    ev = evidence(path)
    ckpt = load_checkpoint(path, model_id, seed, fold, inputs)
    tr, te, held = saved_split(assignments, data, fold, ckpt)
    g = verify_rows(saved, data, te, fold)
    model, route, counts = restore_model(bf, trainer, data, tr, ckpt, model_id, seed)
    try:
        natural, probes, mean, alpha, beta, dr, df = extract_outputs(br, model, data, tr, te, model_id)
    finally:
        if route is not None:
            route.remove()
    replay_errors = verify_saved_outputs(natural, g)
    verify_state(model, ckpt["state_dict"])
    rows = g[["seed", "Fold", "subject", "row_id", "split", "force"]].copy()
    rows["source_model"] = source_model(model_id)
    rows["model"] = model_id
    rows["y_true"] = g.y.to_numpy(dtype=np.float64)
    rows["r_raw"] = np.asarray(data[0])[te, 4]
    rows["alpha"], rows["beta"] = alpha, beta
    rows["train_mean_correction"] = mean
    rows["dRc_dR"], rows["dRc_dF"] = dr, df
    for key in OUTPUT_KEYS:
        rows[key] = natural[key]
        rows[f"saved_{key}"] = g[SAVED_KEYS[key]].to_numpy()
    rows["r_change"] = rows.r_corr - rows.r_raw
    rows["absolute_r_change"] = rows.r_change.abs()
    rows["error"] = rows.y - rows.y_true
    rows["replay_difference"] = rows.y - rows.saved_y
    for prefix, result in probes.items():
        for key in OUTPUT_KEYS:
            rows[f"{prefix}_{key}"] = result[key]
        rows[f"{prefix}_error"] = rows[f"{prefix}_y"] - rows.y_true
        rows[f"{prefix}_prediction_change"] = rows[f"{prefix}_y"] - rows.y
        rows[f"{prefix}_r_change"] = rows[f"{prefix}_r_corr"] - rows.r_corr
    rows["force_neutral_delta_difference"] = rows.force_neutral_delta - rows.delta
    require(rows.force_neutral_delta_difference.abs().le(ATOL).all(), "Force-neutral residual changed")
    require(np.isfinite(rows.select_dtypes(include=[np.number])).all().all(), "Nonfinite extracted rows")
    require(sha256(path) == ev["sha256"], "Checkpoint file changed")
    audit = dict(model=model_id, seed=seed, Fold=fold, subject=held,
        n_train_rows=len(tr), n_test_rows=len(te), n_parameters=counts[0], n_trainable_parameters=counts[1],
        checkpoint_tags_verified=True, normalization_verified=True, saved_split_verified=True,
        all_saved_outputs_verified=True, route_reattached=model_id == "branch_r_only",
        force_mlp_zero_input_verified=model_id == "branch_r_only", alpha=alpha, beta=beta,
        train_mean_correction=mean, zero_correction_probe_verified=True,
        train_mean_correction_probe_verified=True, force_neutral_probe_verified=True,
        force_neutral_delta_unchanged=True,
        force_neutral_delta_max_difference=float(rows.force_neutral_delta_difference.abs().max()),
        derivatives_verified=True, n_derivative_rows=len(dr), dRc_dR_mean=float(dr.mean()),
        dRc_dF_mean=float(df.mean()), dRc_dR_max_abs=float(np.abs(dr).max()),
        dRc_dF_max_abs=float(np.abs(df).max()), natural_outputs_restored=True, state_unchanged=True,
        parameter_gradients_unchanged=True, checkpoint_path=ev["path"], checkpoint_sha256=ev["sha256"], **replay_errors)
    return rows, audit

def subject_summary(rows):
    results = []
    for (model, seed, fold, subject), g in rows.groupby(["model", "seed", "Fold", "subject"], sort=True):
        row = dict(model=model, seed=int(seed), Fold=int(fold), subject=int(subject), n_rows=len(g))
        for key in ("r_raw", "r_corr", "r_change", "absolute_r_change", "spo2_phys", "delta", "y",
                    "dRc_dR", "dRc_dF", "alpha", "beta", "train_mean_correction"):
            row[f"{key}_mean"] = float(g[key].mean())
        for key in ("dRc_dR", "dRc_dF"):
            row[f"{key}_mean_abs"] = float(g[key].abs().mean())
            row[f"{key}_SD"] = float(g[key].std(ddof=0))
        e = g.error.to_numpy(dtype=np.float64)
        row.update(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt(np.mean(e ** 2))))
        for prefix in PROBES:
            e = g[f"{prefix}_error"].to_numpy(dtype=np.float64)
            row[f"{prefix}_MAE"] = float(np.abs(e).mean())
            row[f"{prefix}_RMSE"] = float(np.sqrt(np.mean(e ** 2)))
            for key in OUTPUT_KEYS:
                row[f"{prefix}_{key}_mean"] = float(g[f"{prefix}_{key}"].mean())
        results.append(row)
    return pd.DataFrame(results)

def verify_coverage(rows, audit, data):
    ids = np.asarray(data[4]).ravel()
    n = len(ids)
    require(len(audit) == 243 and len(rows) == 9 * n, "Incomplete replay")
    require(not audit.duplicated(["model", "seed", "Fold"]).any(), "Duplicate checkpoints")
    require(not rows.duplicated(["model", "seed", "row_id"]).any(), "Duplicate extracted rows")
    require(rows.split.eq("test").all(), "Unexpected split")
    require(rows.groupby(["model", "seed"]).ngroups == 9, "Missing runs")
    canonical = None
    for _, g in rows.groupby(["model", "seed"]):
        require(len(g) == n and g.subject.nunique() == N_SUBJECTS, "Incomplete run coverage")
        np.testing.assert_array_equal(np.sort(g.row_id), np.sort(ids))
        identity = g[["Fold", "subject", "row_id", "split"]]
        identity = identity.sort_values("row_id").reset_index(drop=True)
        if canonical is None:
            canonical = identity
        else:
            pd.testing.assert_frame_equal(identity, canonical)
    checks = ("checkpoint_tags_verified", "normalization_verified", "saved_split_verified",
        "all_saved_outputs_verified", "zero_correction_probe_verified", "train_mean_correction_probe_verified",
        "force_neutral_probe_verified", "force_neutral_delta_unchanged", "derivatives_verified",
        "natural_outputs_restored", "state_unchanged", "parameter_gradients_unchanged")
    for key in checks:
        require(audit[key].all(), f"Verification failed: {key}")
    for key in OUTPUT_KEYS:
        require(audit[f"max_{key}_replay_difference"].le(ATOL).all(), f"Replay tolerance exceeded: {key}")
    require(audit.force_neutral_delta_max_difference.le(ATOL).all(), "Delta tolerance exceeded")
    require(audit.n_derivative_rows.eq(audit.n_test_rows).all(), "Incomplete derivative coverage")
    routed = audit.loc[audit.model.eq("branch_r_only")]
    require(len(routed) == 81 and routed.force_mlp_zero_input_verified.all(), "R-only route verification failed")

def verify_hashes(inputs):
    for ev in inputs.values():
        require(sha256(ev["path"]) == ev["sha256"], f"Input changed: {ev['path']}")

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser()
    for key in ("core", "npz", "trainer", "r-only", "controls", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    require(not args.out.exists(), "Output directory must be fresh")
    torch.set_num_threads(1)
    require(not torch.cuda.is_initialized(), "CUDA initialized")
    sys.path.insert(0, str(args.core.resolve()))
    br, bf, core = map(importlib.import_module, ("branch_run", "branch_fit", "ch5_core"))
    for module in (br, bf, core):
        require(Path(module.__file__).resolve().is_relative_to(args.core.resolve()), f"Unexpected core module: {module.__name__}")
    inputs = {"npz": evidence(args.npz), "trainer": evidence(args.trainer)}
    trainer = core.load_trainer(str(args.trainer.resolve()))
    data = br.load_data(args.npz)
    raw, F, y, s, ids = map(np.asarray, data)
    n = len(ids)
    require(raw.shape == (n, 5) and len(F) == len(y) == len(s) == n, "Invalid reference shape")
    require(F.size == y.size == n, "Expected scalar force and label")
    require(len(np.unique(s)) == N_SUBJECTS, "Expected 27 subjects")
    require(all(np.isfinite(v).all() for v in (raw, F, y, s, ids)), "Nonfinite reference")
    np.testing.assert_array_equal(ids.ravel(), np.arange(n))
    frames, audits, canonical = [], [], None
    for seed in SEEDS:
        for model_id in MODELS:
            root = run_dir(args, model_id, seed)
            prefix = f"{model_id}/seed_{seed}"
            split_path, pred_path = root / "fold_assignments.csv", root / "predictions.csv"
            inputs[f"{prefix}/splits"] = evidence(split_path)
            inputs[f"{prefix}/predictions"] = evidence(pred_path)
            assignments = load_assignments(split_path)
            saved = load_predictions(pred_path, model_id, seed, data)
            if canonical is None:
                canonical = assignments.copy()
            else:
                pd.testing.assert_frame_equal(assignments, canonical)
            models_dir = root / "models" / source_model(model_id)
            expected = {models_dir / f"fold_{k:03d}.pt" for k in range(1, 28)}
            require(set(models_dir.glob("fold_*.pt")) == expected, f"Checkpoint coverage mismatch: {prefix}")
            for fold in range(1, 28):
                path = models_dir / f"fold_{fold:03d}.pt"
                rows, audit = replay_fold(br, bf, trainer, data, assignments, saved, path, model_id, seed, fold, inputs)
                frames.append(rows)
                audits.append(audit)
                inputs[f"{prefix}/fold_{fold:03d}"] = dict(path=audit["checkpoint_path"], sha256=audit["checkpoint_sha256"])
                print(f"PASS {prefix}, fold={fold:02d}", flush=True)
    rows = pd.concat(frames, ignore_index=True)
    audit = pd.DataFrame(audits)
    verify_coverage(rows, audit, data)
    persons = subject_summary(rows)
    require(len(persons) == 243, "Incomplete subject summaries")
    metrics = [k for k in persons.columns if k not in ("model", "seed", "Fold", "subject", "n_rows")]
    groups = persons.groupby(["model", "subject"])
    for _, g in groups:
        require(tuple(sorted(g.seed)) == SEEDS, "Incomplete seed coverage")
        require(g.n_rows.nunique() == g.Fold.nunique() == 1, "Subject coverage changed across seeds")
    averaged = groups[metrics].mean().reset_index()
    require(len(averaged) == 81, "Incomplete seed-averaged summaries")
    require(averaged.groupby("model").subject.nunique().eq(27).all(), "Incomplete macro subject coverage")
    macro = averaged.groupby("model")[metrics].mean().reset_index()
    verify_hashes(inputs)
    require(not torch.cuda.is_initialized(), "CUDA initialized during replay")
    args.out.mkdir(parents=True, exist_ok=False)
    tables = dict(extracted_r=rows, fold_replay_audit=audit, subject_r_metrics=persons,
                  seed_averaged_subject_r_metrics=averaged, macro_r_metrics=macro)
    for name, frame in tables.items():
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.17g")
    summary = dict(status="pass", dataset="wf", models=list(MODELS), seeds=list(SEEDS),
        n_subjects=N_SUBJECTS, n_checkpoints=len(audit), n_reference_rows=n, n_extracted_rows=len(rows),
        n_r_only_checkpoints=81, saved_splits_reused=True, checkpoint_row_order_preserved=True,
        normalization_verified=True, normalization_atol=0, checkpoint_tags_verified=True,
        saved_outputs_verified=list(SAVED_KEYS.values()), replay_atol=ATOL, replay_rtol=0,
        max_replay_differences={key: float(audit[f"max_{key}_replay_difference"].max()) for key in OUTPUT_KEYS},
        extracted_outputs=["r_raw", "r_corr", "spo2_phys", "delta", "y", "alpha", "beta", "dRc_dR", "dRc_dF"],
        y_definition="final_model_prediction", y_true_definition="reference_SpO2_mean",
        alpha_definition="softplus(alpha_raw)+1e-6", r_change_definition="r_corr_minus_r_raw",
        derivative_method="torch.autograd.grad", derivative_target="natural_r_corr",
        derivative_inputs=["raw_R_column_4", "raw_contact_force"], derivative_other_ppg_features_fixed=True,
        derivative_force_units="per_input_force_unit", derivative_row_independence_assumed=True,
        derivative_batch_size=256, n_derivative_rows=len(rows), probes=list(PROBES),
        correction_probe_target="model.base.r_correction_mlp", correction_probe_type="forward_output_hook",
        train_mean_source="outer_training_rows_only", train_mean_weighting="equal_training_row",
        force_neutral_hook_type="forward_pre_hook_after_normalization", force_neutral_normalized_F=0.0,
        force_neutral_residual_inputs_modified=False, force_neutral_delta_verified=True,
        force_neutral_delta_max_difference=float(audit.force_neutral_delta_max_difference.max()),
        r_only_route_reattached=True, natural_outputs_restored=True, all_parameters_and_buffers_preserved=True,
        parameter_gradients_preserved=True, checkpoint_files_preserved=True,
        aggregation="per_person_per_seed_then_seed_mean_then_person_mean", split="test", model_eval_mode=True,
        device="cpu", cuda_initialized=False, model_retraining=False, screening_applied=False, n_test_rows_dropped=0)
    write_json(args.out / "summary.json", summary)
    verify_hashes(inputs)
    outputs = {p.name: sha256(p) for p in sorted(args.out.iterdir()) if p.is_file()}
    write_json(args.out / "hashes.json", dict(inputs=inputs, outputs=outputs))
    print(f"\nPASS: {len(audit)} checkpoints, {len(rows):,} extracted rows")
    print(macro[["model", "MAE", "RMSE", "dRc_dR_mean", "dRc_dF_mean", "zero_correction_MAE",
                 "train_mean_correction_MAE", "force_neutral_MAE"]].round(6).to_string(index=False))
    print(f"Saved: {args.out.resolve()}")

if __name__ == "__main__":
    main()
