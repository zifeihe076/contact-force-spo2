# Chrome-authored evaluation with Chrome-authored prediction/manifest patches.
import argparse
import importlib
import json
import os
import sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from physics_only import convert
from extract_r import (require, evidence, sha256, close, tensor, array, load_assignments,
    saved_split, verify_rows, physical_parameters, verify_state, write_json)
SEEDS = (2026, 2027, 2028)
MODES = {"full": "branch_full", "no_force": "branch_no_force"}
FOLDERS = {"full": "full", "no_force": "ppg"}
PRIOR = ("branch_full", "branch_r_only", "branch_no_force")
N, PARAMS, ATOL = 27, 339, 1e-5
METRICS = ["MAE", "RMSE", "bias"]
OUTPUTS = dict(r_raw="R", r_corr="r_corr", spo2_phys="spo2_phys", delta="delta", y="y_hat")
LABELS = {"physics_full": "Physics Full", "physics_no_force": "Physics No-force",
          "branch_full": "Full", "branch_r_only": "R-only", "branch_no_force": "No-force"}
ORDER = list(LABELS)
COLORS = {"MAE": "#1f77b4", "RMSE": "#ff7f0e"}
PAIRS = [("physics_no_force", "physics_full"), ("physics_full", "branch_full"),
         ("physics_no_force", "branch_full"), ("physics_full", "branch_r_only"),
         ("physics_no_force", "branch_r_only")]

def record(path, inputs, key):
    inputs[key] = evidence(path)
    return path

def canonical_grid(grid):
    require(isinstance(grid, list) and len(grid) > 0, "Invalid grid")
    return json.dumps(grid, sort_keys=True, separators=(",", ":"), allow_nan=False)

def audit_settings(root, inputs, prefix, grid=None):
    path = record(root / "settings.json", inputs, f"{prefix}/settings")
    d = json.loads(path.read_text(encoding="utf-8"))
    require(d["npz_sha256"] == inputs["npz"]["sha256"], f"NPZ mismatch: {prefix}")
    current = canonical_grid(d["grid"])
    if grid is not None:
        require(current == grid, f"Grid mismatch: {prefix}")
    return current

def audit_prior(args, inputs):
    root = args.r_only / "comparison"
    path = record(root / "hashes.json", inputs, "prior_manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    require({"reference_npz", "predictions", "outputs"} <= set(manifest), "Invalid prior manifest")
    require("subject_metrics.csv" in manifest["outputs"], "Missing prior metrics hash")
    for name, digest in manifest["outputs"].items():
        path = (root / name).resolve()
        require(path.is_relative_to(root.resolve()), "Escaping prior output path")
        require(sha256(path) == digest, f"Prior output hash mismatch: {name}")
        record(path, inputs, f"prior_output/{name}")
    def visit(obj, key):
        if isinstance(obj, dict) and {"path", "sha256"} <= set(obj):
            path = Path(obj["path"]).resolve()
            require(sha256(path) == obj["sha256"], f"Prior input hash mismatch: {key}")
            record(path, inputs, f"prior_input/{key}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                visit(v, f"{key}/{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                visit(v, f"{key}/{i}")
        else:
            raise ValueError(f"Unsupported prior evidence entry: {key}")
    visit(manifest["reference_npz"], "reference_npz")
    visit(manifest["predictions"], "predictions")
    references = [v for k, v in inputs.items() if k.startswith("prior_input/reference_npz")]
    require(len(references) == 1, "Expected one prior reference NPZ")
    require(references[0]["sha256"] == inputs["npz"]["sha256"], "Prior reference NPZ differs from current NPZ")
    paths = {Path(v["path"]).resolve() for k, v in inputs.items()
             if k.startswith("prior_input/predictions/") or k == "prior_input/predictions"}
    require(len(paths) == 9, "Expected nine prior prediction files")
    require(all(p.name == "predictions.csv" for p in paths), "Unexpected prior prediction filename")
    canonical, grid = None, None
    visited = set()
    for seed in SEEDS:
        for model in PRIOR:
            if model == "branch_r_only":
                run = args.r_only / "runs" / f"seed_{seed}"
            else:
                folder = "full" if model == "branch_full" else "ppg"
                matches = [p.parent for p in paths if p.parent.name == f"seed_{seed}" and p.parent.parent.name == folder]
                require(len(matches) == 1, f"Ambiguous prior run: {model}/{seed}")
                run = matches[0]
            prediction_path = (run / "predictions.csv").resolve()
            require(prediction_path in paths, "Unverified prior predictions")
            require(prediction_path not in visited, "Duplicate prior run")
            visited.add(prediction_path)
            prefix = f"prior/{model}/{seed}"
            grid = audit_settings(run, inputs, prefix, grid)
            splits = load_assignments(record(run / "fold_assignments.csv", inputs, prefix + "/splits"))
            if canonical is None:
                canonical = splits.copy()
            else:
                pd.testing.assert_frame_equal(splits, canonical, check_exact=True)
    require(visited == paths, "Incomplete prior prediction coverage")
    require(canonical is not None and grid is not None, "Missing prior evidence")
    for key, ev in inputs.items():
        require(sha256(ev["path"]) == ev["sha256"], f"Input changed during prior audit: {key}")
    return canonical, grid

def restore(bf, trainer, data, tr, ckpt, mode, seed):
    raw, F, y = data[:3]
    model = bf.initialize_model(trainer, tensor(raw[tr]), tensor(F[tr]), tensor(y[tr]), ckpt["params"], seed, mode)
    model = convert(model)
    require(sum(p.numel() for p in model.parameters()) == PARAMS, "Parameter count")
    require(isinstance(model.base.force_mlp, torch.nn.Identity), "Force MLP not Identity")
    require(not any(hasattr(model.base, k) for k in ("phys_mlp", "residual_fusion", "delta_head")), "Residual remains")
    fresh, saved = model.state_dict(), ckpt["state_dict"]
    for name in ("phys_mean", "phys_std", "force_mean", "force_std"):
        keys = [k for k in fresh if k.rsplit(".", 1)[-1] == name]
        require(len(keys) == 1, f"Missing/ambiguous normalization: {name}")
        k = keys[0]
        torch.testing.assert_close(fresh[k], saved[k], atol=0, rtol=0)
        require(torch.isfinite(fresh[k]).all(), f"Nonfinite {k}")
        if name.endswith("_std"):
            require((fresh[k] > 0).all(), f"Invalid {k}")
    require(all(torch.isfinite(v).all() for v in saved.values()), "Nonfinite state")
    model.load_state_dict(saved, strict=True)
    return model.eval()

def predict(br, model, raw, F):
    require(not model.training, "Expected eval mode")
    with torch.no_grad():
        result = model(tensor(raw), tensor(F))
    out = {k: array(result[k], len(raw)) for k in OUTPUTS}
    require(np.count_nonzero(out["delta"]) == 0, "Nonzero delta")
    close(out["y"], out["spo2_phys"], "Physics/final mismatch", atol=0)
    close(out["r_raw"], np.asarray(raw[:, 4], dtype=np.float32), "Raw R mismatch")
    require(((out["y"] >= 85) & (out["y"] <= 100)).all(), "Invalid bounds")
    return out

def replay(br, bf, trainer, data, splits, saved, path, mode, seed, fold, inputs):
    ev = evidence(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(architecture="physics_only", model=MODES[mode], dataset="wf", mode=mode, seed=seed, Fold=fold)
    require(all(ckpt["metadata"][k] == v for k, v in expected.items()), "Checkpoint tags")
    require(ckpt["metadata"].get("force_route") != "R_only", "Unexpected route")
    for k in ("npz", "trainer"):
        require(ckpt[f"{k}_sha256"] == inputs[k]["sha256"], f"{k} mismatch")
    tr, te, held = saved_split(splits, data, fold, ckpt)
    g = verify_rows(saved, data, te, fold)
    model = restore(bf, trainer, data, tr, ckpt, mode, seed)
    raw, F = data[0][te], data[1][te]
    out = predict(br, model, raw, F)
    errors = {}
    for k, col in OUTPUTS.items():
        close(out[k], g[col], f"Saved {col} mismatch")
        errors[f"max_{k}_difference"] = float(np.max(np.abs(out[k] - g[col])))
    x = raw.copy()
    x[:, :4] *= np.asarray([1.7, .8, 2.1, 1.3], dtype=x.dtype)
    require(not np.array_equal(x, raw), "Vacuous AC/DC probe")
    altered = predict(br, model, x, F)
    for k in OUTPUTS:
        close(altered[k], out[k], f"AC/DC invariance: {k}")
    if mode == "no_force":
        shuffled = np.roll(F, 1, axis=0)
        require(not np.array_equal(shuffled, F), "Vacuous force probe")
        neutral = predict(br, model, raw, shuffled)
        for k in OUTPUTS:
            close(neutral[k], out[k], f"No-force invariance: {k}")
    alpha, beta = physical_parameters(model)
    verify_state(model, ckpt["state_dict"])
    require(sha256(path) == ev["sha256"], "Checkpoint changed")
    rows = g[["seed", "Fold", "subject", "row_id", "split", "force"]].copy()
    rows["model"] = f"physics_{mode}"
    rows["y_true"], rows["saved_y_hat"] = g.y, g.y_hat
    rows["alpha"], rows["beta"] = alpha, beta
    for k, v in out.items():
        rows[k] = v
    rows["error"] = rows.y - rows.y_true
    audit = dict(model=f"physics_{mode}", seed=seed, Fold=fold, subject=held,
        n_parameters=PARAMS, n_train_rows=len(tr), n_test_rows=len(te), normalization_verified=True,
        saved_outputs_verified=True, ac_dc_invariance_verified=True, no_force_invariance_verified=mode == "no_force",
        state_unchanged=True, checkpoint_path=ev["path"], checkpoint_sha256=ev["sha256"], **errors)
    return rows, audit

def subject_metrics(rows):
    records = []
    keys = ["model", "seed", "Fold", "subject"]
    for identity, g in rows.groupby(keys):
        e = g.error.to_numpy(float)
        records.append(dict(zip(keys, identity), n_rows=len(g), MAE=np.abs(e).mean(), RMSE=np.sqrt(np.mean(e ** 2)), bias=e.mean()))
    return pd.DataFrame(records)

def aggregate(persons):
    require(len(persons) == 405 and set(persons.model) == set(ORDER), "Metric coverage")
    require(not persons.duplicated(["model", "seed", "subject"]).any(), "Duplicate metrics")
    require(np.isfinite(persons[METRICS].to_numpy()).all(), "Nonfinite metrics")
    require(persons[["MAE", "RMSE"]].ge(0).all().all(), "Negative errors")
    require((persons.RMSE + 1e-12 >= persons.MAE).all(), "Invalid RMSE")
    keys = ["seed", "Fold", "subject", "n_rows"]
    reference = persons.loc[persons.model.eq("physics_full"), keys].sort_values(keys).reset_index(drop=True)
    for _, g in persons.groupby("model"):
        pd.testing.assert_frame_equal(g[keys].sort_values(keys).reset_index(drop=True), reference, check_dtype=False, check_exact=True)
    for _, g in persons.groupby(["model", "subject"]):
        require(tuple(sorted(g.seed)) == SEEDS and g.n_rows.nunique() == g.Fold.nunique() == 1, "Seed mismatch")
    a = persons.groupby(["model", "subject"], as_index=False).agg(Fold=("Fold", "first"), n_rows=("n_rows", "first"), **{k: (k, "mean") for k in METRICS})
    m = a.groupby("model")[METRICS].agg(["mean", "std", "median"])
    m.columns = [k if stat == "mean" else f"{k}_{stat}" for k, stat in m.columns]
    require(len(a) == 135 and len(m) == 5, "Aggregate coverage")
    return a, m.reset_index()

def bootstrap(a):
    draws = np.random.default_rng(2026).integers(0, N, size=(10000, N))
    ci, gains = [], []
    for baseline, candidate in PAIRS:
        x, y = [a.loc[a.model.eq(k)].sort_values("subject") for k in (baseline, candidate)]
        require(len(x) == len(y) == N, "Incomplete pair")
        np.testing.assert_array_equal(x[["subject", "Fold", "n_rows"]], y[["subject", "Fold", "n_rows"]])
        for metric in ("MAE", "RMSE"):
            v, w = x[metric].to_numpy(float), y[metric].to_numpy(float)
            g = v - w
            lo, hi = np.quantile(g[draws].mean(axis=1), [.025, .975])
            base = dict(baseline=baseline, candidate=candidate, metric=metric)
            ci.append(dict(base, baseline_mean=v.mean(), candidate_mean=w.mean(), mean_gain=g.mean(),
                ci_low=lo, ci_high=hi, n_subjects=N, n_bootstrap=10000, bootstrap_seed=2026,
                n_improved=int((g > 0).sum()), n_unchanged=int((g == 0).sum()), n_worsened=int((g < 0).sum())))
            gains.extend(dict(base, subject=int(s), baseline_value=b, candidate_value=c, gain=z) for s, b, c, z in zip(x.subject, v, w, g))
    return pd.DataFrame(ci), pd.DataFrame(gains)

def plots(macro, ci, out):
    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
    for metric, color in COLORS.items():
        fig, ax = plt.subplots(figsize=(9, 5))
        g = macro.set_index("model").loc[ORDER]
        bars = ax.bar([LABELS[k] for k in ORDER], g[metric], color=color)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set(ylabel=f"Macro {metric} (percentage points)", title=f"Model comparison: {metric}")
        ax.margins(y=.15)
        save(fig, f"macro_{metric}")
        fig, ax = plt.subplots(figsize=(10, 5))
        g = ci.loc[ci.metric.eq(metric)].reset_index(drop=True)
        for i, r in g.iterrows():
            ax.hlines(i, r.ci_low, r.ci_high, color=color, linewidth=2)
            ax.plot(r.mean_gain, i, "o", color=color)
        ax.axvline(0, color="gray", linestyle="--")
        ax.set_yticks(range(len(g)), [f"{LABELS[b]} vs {LABELS[c]}" for b, c in zip(g.baseline, g.candidate)])
        ax.invert_yaxis()
        ax.set(xlabel=f"{metric} gain (percentage points; positive favors second model)", title="Paired-person bootstrap: 95% confidence intervals")
        save(fig, f"paired_CI_{metric}")

def main():
    p = argparse.ArgumentParser()
    for k in ("study", "r-only", "core", "npz", "trainer", "out"):
        p.add_argument(f"--{k}", required=True, type=Path)
    a = p.parse_args()
    require(not a.out.exists(), "Output directory must be fresh")
    torch.set_num_threads(1)
    sys.path.insert(0, str(a.core.resolve()))
    br, bf, core = map(importlib.import_module, ("branch_run", "branch_fit", "ch5_core"))
    inputs = {k: evidence(getattr(a, k)) for k in ("npz", "trainer")}
    canonical, grid = audit_prior(a, inputs)
    trainer = core.load_trainer(str(a.trainer.resolve()))
    data = br.load_data(a.npz)
    n = len(data[4])
    require(data[0].shape == (n, 5) and len(np.unique(data[3])) == N, "Reference shape")
    require(all(np.isfinite(v).all() for v in data), "Nonfinite reference")
    np.testing.assert_array_equal(np.asarray(data[4]).ravel(), np.arange(n))
    frames, audits = [], []
    for mode, model in MODES.items():
        for seed in SEEDS:
            root = a.study / "runs" / FOLDERS[mode] / f"seed_{seed}"
            prefix = f"physics/{mode}/{seed}"
            audit_settings(root, inputs, prefix, grid)
            splits = load_assignments(record(root / "fold_assignments.csv", inputs, prefix + "/splits"))
            pd.testing.assert_frame_equal(splits, canonical, check_exact=True)
            saved = pd.read_csv(record(root / "predictions.csv", inputs, prefix + "/predictions"), float_precision="round_trip")
            require(saved.split.isin(["train", "test"]).all(), "Invalid split")
            saved = saved.loc[saved.split.eq("test")].copy()
            require(saved.model.eq(model).all() and saved.seed.eq(seed).all(), "Prediction tags")
            np.testing.assert_array_equal(np.sort(saved.row_id), np.arange(n))
            paths = [root / "models" / model / f"fold_{k:03d}.pt" for k in range(1, 28)]
            require(set(paths[0].parent.glob("fold_*.pt")) == set(paths), "Checkpoint coverage")
            for fold, path in enumerate(paths, 1):
                rows, audit = replay(br, bf, trainer, data, splits, saved, path, mode, seed, fold, inputs)
                frames.append(rows)
                audits.append(audit)
                inputs[f"{prefix}/{fold}"] = dict(path=audit["checkpoint_path"], sha256=audit["checkpoint_sha256"])
                print(f"PASS {prefix}/{fold}", flush=True)
    rows, audit = pd.concat(frames, ignore_index=True), pd.DataFrame(audits)
    require(len(audit) == 162 and len(rows) == 6 * n, "Replay coverage")
    require(not rows.duplicated(["model", "seed", "row_id"]).any(), "Duplicate replay")
    prior = pd.read_csv(a.r_only / "comparison" / "subject_metrics.csv", float_precision="round_trip")
    prior = prior[["model", "seed", "Fold", "subject", "n_rows", *METRICS]]
    require(len(prior) == 243 and set(prior.model) == set(PRIOR), "Prior coverage")
    persons = pd.concat([subject_metrics(rows), prior], ignore_index=True)
    averaged, macro = aggregate(persons)
    ci, gains = bootstrap(averaged)
    require(len(ci) == 10 and len(gains) == 270, "Bootstrap coverage")
    require(not torch.cuda.is_initialized(), "CUDA initialized")
    for ev in inputs.values():
        require(sha256(ev["path"]) == ev["sha256"], "Input changed")
    a.out.mkdir(parents=True)
    tables = dict(physics_predictions=rows, fold_replay_audit=audit, prior_control_subject_metrics=prior,
        subject_metrics=persons, seed_averaged_subject_metrics=averaged, macro_metrics=macro, paired_bootstrap=ci, paired_subject_gains=gains)
    for name, d in tables.items():
        d.to_csv(a.out / f"{name}.csv", index=False, float_format="%.17g")
    plots(macro, ci, a.out)
    write_json(a.out / "summary.json", dict(status="pass", n_checkpoints=162, n_parameters=339,
        n_subjects=N, seeds=list(SEEDS), models=ORDER, prior_hashes_verified=True, grids_verified=15,
        splits_verified=15, npz_hash_verified=True, replay_atol=ATOL,
        aggregation="person_seed_metrics_then_seed_mean_then_person_mean", bootstrap_draws=10000,
        bootstrap_seed=2026, confidence_level=.95, gain="baseline_minus_candidate",
        conditional_on_three_seeds=True, multiplicity_adjustment=False, prior_replayed=False))
    for ev in inputs.values():
        require(sha256(ev["path"]) == ev["sha256"], "Input changed")
    write_json(a.out / "hashes.json", dict(inputs=inputs, outputs={f.name: sha256(f) for f in sorted(a.out.iterdir()) if f.is_file()}))
    print(macro.round(6).to_string(index=False))

if __name__ == "__main__":
    main()
