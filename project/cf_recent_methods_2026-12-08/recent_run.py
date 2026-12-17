# recent_run.py
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import recent_data as rd
import recent_fit as rf
import train_cf as tc

SEEDS = (2026, 2027, 2028)
GRID = [(lr, wd) for lr in (.001, .003) for wd in (.001, .01)]
torch.set_num_threads(1)
ATOL = 1e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_folds(path, ids, s, y):
    # Adapter: assumes load_splits(path, data) validates frozen splits.
    data = dict(ids=ids, subject=s, y=y,
                common=np.ones(len(ids), dtype=bool))
    tc.load_splits(path, data)

    d = pd.read_csv(path, float_precision="round_trip")
    lookup = dict(zip(ids, np.arange(len(ids))))

    def indices(g, role):
        return g.loc[g["role"].eq(role), "row_id"].map(
            lookup).to_numpy(dtype=np.int64)

    folds = {}
    for fold, g in d.groupby("Fold"):
        tr, te = indices(g, "outer_train"), indices(g, "outer_test")
        inner = g[g["role"].isin(["inner_train", "inner_val"])]
        pairs = [(indices(h, "inner_train"), indices(h, "inner_val"))
                 for _, h in inner.groupby("inner_fold")]
        folds[int(fold)] = (tr, te, pairs)

    return folds

def verify_folds(folds, s):
    require(len(folds) == 9, "Expected nine LOSO folds")
    tests = []

    for tr, te, pairs in folds.values():
        np.testing.assert_array_equal(
            np.sort(np.r_[tr, te]), np.arange(len(s)))
        require(len(np.unique(s[te])) == 1, "Not LOSO")
        require(not np.intersect1d(s[tr], s[te]).size, "Outer leakage")
        require(len(pairs) == 3, "Expected three inner folds")

        for a, b in pairs:
            np.testing.assert_array_equal(np.sort(np.r_[a, b]), np.sort(tr))
            require(not np.intersect1d(s[a], s[b]).size, "Inner leakage")

        np.testing.assert_array_equal(
            np.sort(np.concatenate([b for a, b in pairs])), np.sort(tr))
        tests.extend(te)

    np.testing.assert_array_equal(np.sort(tests), np.arange(len(s)))

def person_scores(y, pred, s):
    pred = np.clip(pred, 90., 100.)
    mae, rmse = [], []

    for subject in np.unique(s):
        e = pred[s == subject]-y[s == subject]
        mae.append(np.mean(np.abs(e)))
        rmse.append(np.sqrt(np.mean(e**2)))

    return float(np.mean(mae)), float(np.mean(rmse))

def tune(X, y, s, pairs, model_name, fold):
    candidates, diagnostics = [], []

    for cid, (lr, wd) in enumerate(GRID):
        p = dict(model=model_name, lr=lr, weight_decay=wd, batch_size=128)
        maes, rmses, weights, epochs = [], [], [], []

        for inner, (tr, va) in enumerate(pairs):
            model, epoch = rf.fit(X, y, s, tr, va, p, seed=2026)
            pred = rf.predict(model, X, va)
            mae, rmse = person_scores(y[va], pred, s[va])
            weight = len(np.unique(s[va]))

            maes.append(mae)
            rmses.append(rmse)
            weights.append(weight)
            epochs.append(epoch)

            diagnostics.append(dict(
                Fold=fold, candidate_id=cid, inner_fold=inner,
                **p, epoch=epoch, MAE=mae, RMSE=rmse,
                score=mae+rmse, n_subjects=weight))

            print(
                f"{model_name} | Fold {fold} | Candidate {cid+1}/4 | "
                f"Inner {inner+1}/3 | lr={lr:g} | wd={wd:g} | "
                f"epoch={epoch} | MAE={mae:.4f} | RMSE={rmse:.4f} | "
                f"score={mae+rmse:.4f}", flush=True)

        mae = float(np.average(maes, weights=weights))
        rmse = float(np.average(rmses, weights=weights))

        candidates.append(dict(
            Fold=fold, candidate_id=cid, **p,
            MAE=mae, RMSE=rmse, score=mae+rmse,
            epoch=int(np.median(epochs))))

    best = min(candidates, key=lambda r: (r["score"], r["candidate_id"]))
    return best, candidates, diagnostics


def restore(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = rf.ScaledModel(
        rf.MODELS[ckpt["params"]["model"]](),
        ckpt["y_mean"], ckpt["y_std"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, ckpt

def save_model(model, p, epoch, seed, fold, tr, te, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(dict(
        params=p, epoch=int(epoch), seed=int(seed), Fold=int(fold),
        y_mean=float(model.y_mean.item()),
        y_std=float(model.y_std.item()),
        train_indices=torch.as_tensor(tr, dtype=torch.long),
        test_indices=torch.as_tensor(te, dtype=torch.long),
        state_dict=model.state_dict()), path)

    restored, ckpt = restore(path)
    np.testing.assert_array_equal(ckpt["train_indices"].numpy(), tr)
    np.testing.assert_array_equal(ckpt["test_indices"].numpy(), te)
    require(ckpt["seed"] == seed and ckpt["Fold"] == fold,
            "Checkpoint identity mismatch")
    require(ckpt["params"] == p and ckpt["epoch"] == epoch,
            "Checkpoint configuration mismatch")

    return restored

def replay_partition(model, restored, X, idx):
    raw = rf.predict(model, X, idx, raw=True)
    pred = rf.predict(model, X, idx)
    raw_replay = rf.predict(restored, X, idx, raw=True)
    pred_replay = rf.predict(restored, X, idx)

    np.testing.assert_allclose(raw, raw_replay, atol=ATOL, rtol=0.)
    np.testing.assert_allclose(pred, pred_replay, atol=ATOL, rtol=0.)
    np.testing.assert_array_equal(pred, np.clip(raw, 90., 100.))

    return raw, pred, dict(
        max_raw_error=float(np.max(np.abs(raw-raw_replay))),
        max_clipped_error=float(np.max(np.abs(pred-pred_replay))),
        replay_verified=True)


def prediction_rows(ids, y, s, idx, raw, pred, name, fold, seed, split):
    return pd.DataFrame(dict(
        model=name, Fold=fold, seed=seed, split=split,
        row_id=ids[idx], subject=s[idx], y=y[idx],
        y_hat_raw=raw, y_hat=pred))

def refit(X, y, s, ids, tr, te, best, seed, out):
    fold, epoch = best["Fold"], best["epoch"]
    p = {k: best[k] for k in ("model", "lr", "weight_decay", "batch_size")}
    model, actual = rf.fit(X, y, s, tr, None, p, seed, epochs=epoch)
    require(actual == epoch, "Fixed epoch mismatch")

    path = out/"models"/f"seed_{seed}"/f"fold_{fold}.pt"
    restored = save_model(model, p, epoch, seed, fold, tr, te, path)
    predictions, audits = [], []

    for split, idx in (("train", tr), ("test", te)):
        raw, pred, audit = replay_partition(model, restored, X, idx)
        predictions.append(prediction_rows(
            ids, y, s, idx, raw, pred, p["model"], fold, seed, split))
        audits.append(dict(Fold=fold, seed=seed, split=split,
                           n_rows=len(idx), **audit))

    index = dict(Fold=fold, seed=seed, epoch=epoch, **p,
                 model_path=str(path.relative_to(out)), sha256=sha256(path),
                 n_parameters=sum(p.numel() for p in model.parameters()))
    return predictions, audits, index

def verify_predictions(d, folds, ids, y, s):
    for seed in SEEDS:
        for fold, (tr, te, _) in folds.items():
            for split, idx in (("train", tr), ("test", te)):
                g = d[(d["seed"] == seed) & (d["Fold"] == fold) &
                      (d["split"] == split)]
                np.testing.assert_array_equal(g["row_id"], ids[idx])
                np.testing.assert_array_equal(g["subject"], s[idx])
                np.testing.assert_array_equal(
                    g["y"].to_numpy(np.float32), y[idx].astype(np.float32))

    require(not d.duplicated(["seed", "Fold", "split", "row_id"]).any(),
            "Duplicate prediction keys")
    require(np.isfinite(d[["y_hat", "y_hat_raw"]]).all().all(),
            "Nonfinite predictions")
    np.testing.assert_array_equal(
        d["y_hat"].to_numpy(), np.clip(d["y_hat_raw"], 90., 100.))

def person_metrics(d):
    rows = []
    keys = ["model", "seed", "Fold", "split", "subject"]

    for key, g in d.groupby(keys):
        e = g["y_hat"].to_numpy()-g["y"].to_numpy()
        rows.append(dict(
            **dict(zip(keys, key)), n_rows=len(g),
            MAE=float(np.mean(np.abs(e))),
            RMSE=float(np.sqrt(np.mean(e**2))),
            bias=float(np.mean(e)),
            centered_RMSE=float(np.std(e))))

    return pd.DataFrame(rows)


def summarize(person):
    metrics = ["MAE", "RMSE", "bias", "centered_RMSE"]
    test = person[person["split"].eq("test")]
    averaged = test.groupby(["model", "subject"], as_index=False)[metrics].mean()
    macro = averaged.groupby("model", as_index=False)[metrics].mean()
    return averaged, macro

def run(X, y, s, ids, folds, name, out):
    predictions, audits, index = [], [], []
    selected, candidates, diagnostics = [], [], []

    for fold, (tr, te, pairs) in folds.items():
        best, grid, inner = tune(X, y, s, pairs, name, fold)
        selected.append(best)
        candidates.extend(grid)
        diagnostics.extend(inner)

        for seed in SEEDS:
            p, a, i = refit(X, y, s, ids, tr, te, best, seed, out)
            predictions.extend(p)
            audits.extend(a)
            index.append(i)
            print(f"{name} | Fold {fold} | seed {seed}: pass", flush=True)

    d = pd.concat(predictions, ignore_index=True)
    verify_predictions(d, folds, ids, y, s)
    person = person_metrics(d)
    averaged, macro = summarize(person)

    return dict(
        predictions=d[d["split"].eq("test")],
        train_predictions=d[d["split"].eq("train")],
        selected_params=pd.DataFrame(selected),
        candidate_scores=pd.DataFrame(candidates),
        inner_diagnostics=pd.DataFrame(diagnostics),
        model_index=pd.DataFrame(index),
        replay_audit=pd.DataFrame(audits),
        person_seed_metrics=person,
        seed_averaged_subject_metrics=averaged,
        macro_metrics=macro)

def main():
    parser = argparse.ArgumentParser()
    for name in ("npz", "splits", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--model", choices=("FCN", "DCT"), required=True)
    args = parser.parse_args()

    out = args.out.resolve()
    require(not out.exists() or not any(out.iterdir()), "Output must be fresh")
    out.mkdir(parents=True, exist_ok=True)

    inputs = dict(npz=args.npz.resolve(), splits=args.splits.resolve(),
                  runner=Path(__file__).resolve(),
                  data=Path(rd.__file__).resolve(),
                  fit=Path(rf.__file__).resolve(),
                  split_loader=Path(tc.__file__).resolve(),
                  models=Path(rf.__file__).resolve().with_name("recent_models.py"))
    hashes = {k: sha256(p) for k, p in inputs.items()}

    X, y, s, ids = rd.load(args.npz)
    folds = load_folds(args.splits, ids, s, y)
    verify_folds(folds, s)

    tables = run(X, y, s, ids, folds, args.model, out)

    require(len(tables["model_index"]) == 27, "Incomplete refits")
    require(len(tables["inner_diagnostics"]) == 108, "Incomplete tuning")
    require(len(tables["replay_audit"]) == 54, "Incomplete replay")

    for name, table in tables.items():
        table.to_csv(out/f"{name}.csv", index=False)

    d = pd.concat([
        pd.read_csv(out/f"{name}.csv", float_precision="round_trip")
        for name in ("predictions", "train_predictions")])
    verify_predictions(d, folds, ids, y, s)

    require(hashes == {k: sha256(p) for k, p in inputs.items()},
            "Inputs changed during run")

    summary = dict(
        status="pass", dataset="cf", model=args.model,
        n_rows=len(ids), n_subjects=len(np.unique(s)),
        n_folds=len(folds), tuning_seed=2026, refit_seeds=list(SEEDS),
        n_candidates=4, n_inner_fits=108, n_refits=27,
        selection_metric="equal_person_clipped_MAE_plus_RMSE",
        early_stopping_metric="equal_person_clipped_RMSE",
        learning_rates=[.001, .003],
        weight_decays=[.001, .01],
        batch_size=128,
        torch_num_threads=torch.get_num_threads(),
        epoch_selection="median_inner_best_epoch",
        target_scaling="training_only",
        clipping_bounds=[90., 100.],
        fixed_refit_validation=False,
        split_parity_verified=True,
        checkpoint_replay_verified=True, replay_atol=ATOL,
        inputs={k: dict(path=str(p), sha256=hashes[k])
                for k, p in inputs.items()},
        outputs={str(p.relative_to(out)): sha256(p)
                 for p in sorted(out.rglob("*")) if p.is_file()})

    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    print(tables["macro_metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
