# run_plain.py
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from repro_common import configure_imports
from plain_fit import fit

SEEDS = (2026, 2027, 2028)
GRID = [
    dict(lr=.003, wd=wd, beta=1., warm=30, patience=25, epochs=240)
    for wd in (.0001, .001, .01, .1)
]
MODEL = "plain_mlp"


def load_data(path):
    from cf_data import load_cf
    raw, F, y, s, ids = load_cf(path)
    X = np.column_stack([raw, F]).astype(np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
    s, ids = np.asarray(s).reshape(-1), np.asarray(ids).reshape(-1)
    assert X.shape == (len(y), 6)
    assert len(X) == len(s) == len(ids) == len(np.unique(ids))
    assert all(np.isfinite(a).all() for a in (X, y, s, ids))
    return X, y, s, ids


def validate_partition(tr, te, universe, s):
    for a in (tr, te):
        assert len(a) and len(np.unique(a)) == len(a)
        assert np.issubdtype(a.dtype, np.integer)
        assert ((a >= 0) & (a < len(s))).all()
    assert not np.intersect1d(tr, te).size
    assert not np.intersect1d(s[tr], s[te]).size
    np.testing.assert_array_equal(np.sort(np.r_[tr, te]), np.sort(universe))


def build_splits(data):
    from branch_run import outer_splits, inner_splits
    X, y, s, ids = data
    native = (X[:, :5], X[:, 5:6], y, s, ids)
    universe, result, held = np.arange(len(s)), {}, []
    for fold, tr, te in outer_splits(native):
        tr, te = np.asarray(tr), np.asarray(te)
        validate_partition(tr, te, universe, s)
        assert len(np.unique(s[te])) == 1 and fold not in result
        held.append(int(s[te][0]))
        inner = []
        for k, a, b in inner_splits(native, tr):
            a, b = np.asarray(a), np.asarray(b)
            validate_partition(a, b, tr, s)
            inner.append((int(k), a, b))
        assert [k for k, _, _ in inner] == [1, 2, 3]
        np.testing.assert_array_equal(
            np.sort(np.concatenate([b for _, _, b in inner])), np.sort(tr))
        result[int(fold)] = (tr, te, inner)
    np.testing.assert_array_equal(np.sort(held), np.unique(s))
    return result


@torch.inference_mode()
def predict(model, X):
    model.eval()
    pred = model(torch.as_tensor(X, dtype=torch.float32)).cpu().numpy().ravel()
    assert len(pred) == len(X) and np.isfinite(pred).all()
    assert ((pred >= 90.) & (pred <= 100.)).all()
    return pred


def person_metrics(y, pred, s):
    e = pred.astype(np.float64).ravel() - y.astype(np.float64).ravel()
    rows = []
    for person in np.unique(s):
        a = e[s == person]
        rows.append(dict(subject=int(person), n_samples=len(a),
                         MAE=np.abs(a).mean(), RMSE=np.sqrt((a*a).mean()),
                         bias=a.mean()))
    return pd.DataFrame(rows)


def tune(data, inner, fold):
    X, y, s, _ = data
    candidates, details = [], []
    for index, p in enumerate(GRID):
        persons, epochs = [], []
        for k, tr, va in inner:
            model, epoch = fit(X, y, s, tr, va, p, 2026)
            assert 31 <= epoch <= 240
            scores = person_metrics(y[va], predict(model, X[va]), s[va])
            persons.append(scores)
            epochs.append(epoch)
            details.append(dict(Fold=fold, inner_fold=k, grid_index=index,
                                seed=2026, best_epoch=epoch, wd=p["wd"],
                                val_MAE=scores.MAE.mean(),
                                val_RMSE=scores.RMSE.mean()))
        scores = pd.concat(persons, ignore_index=True)
        assert not scores.subject.duplicated().any()
        mae, rmse = float(scores.MAE.mean()), float(scores.RMSE.mean())
        candidates.append(dict(Fold=fold, grid_index=index, seed=2026,
                               params=json.dumps(p, sort_keys=True), wd=p["wd"],
                               mean_MAE=mae, mean_RMSE=rmse, score=mae+rmse,
                               refit_epochs=int(np.floor(np.median(epochs)+.5)),
                               selected=False))
    winner = min(candidates, key=lambda r: (r["score"], r["grid_index"]))
    winner["selected"] = True
    return winner.copy(), candidates, details


def save_csv(path, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(path, index=False, float_format="%.17g")


def assignments(data, splits, seed):
    _, _, s, ids = data
    frames = []
    for fold, (tr, te, inner) in splits.items():
        parts = [(0, "outer_train", tr), (0, "outer_test", te)]
        for k, a, b in inner:
            parts.extend([(k, "inner_train", a), (k, "inner_val", b)])
        for k, role, idx in parts:
            frames.append(pd.DataFrame(dict(
                dataset="cf", model=MODEL, mode="full", seed=seed, Fold=fold,
                inner_fold=k, role=role, subject=s[idx], row_id=ids[idx])))
    return pd.concat(frames, ignore_index=True)


def run_seed(data, splits, selections, out, seed, digest):
    X, y, s, ids = data
    folder = out / f"seed_{seed}"
    models = folder / "models" / MODEL
    models.mkdir(parents=True, exist_ok=False)
    train, test, selected, persons = [], [], [], []
    for fold, (tr, te, _) in sorted(splits.items()):
        choice = selections[fold]
        p, epochs = json.loads(choice["params"]), choice["refit_epochs"]
        model, epoch = fit(X, y, s, tr, None, p, seed, epochs=epochs)
        assert epoch == epochs
        steps = min(epochs, 30) + 2 * max(0, epochs - 30)
        meta = dict(dataset="cf", model=MODEL, mode="full", seed=seed,
                    Fold=fold, test_subject=int(s[te][0]))
        count = sum(q.numel() for q in model.parameters())
        assert count == 13553
        path = models / f"fold_{fold:03d}.pt"
        torch.save(dict(
            state_dict={k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()},
            metadata=meta, params=p, grid_index=choice["grid_index"],
            refit_epochs=epochs, epochs_run=epoch, optimizer_steps=steps,
            train_row_ids=torch.as_tensor(ids[tr]).long(),
            test_row_ids=torch.as_tensor(ids[te]).long(),
            train_subjects=sorted(map(int, np.unique(s[tr]))),
            test_subject=int(s[te][0]), npz_sha256=digest,
            selection_seed=2026, prediction_clip=[90., 100.],
            n_parameters=count), path)
        selected.append(dict(choice, **{}) | meta | dict(
            selection_seed=2026, retuned=False, epochs_run=epoch,
            optimizer_steps=steps, n_parameters=count, n_train=len(tr),
            n_test=len(te), model_path=str(path.relative_to(out))))
        for role, idx, frames in (("train", tr, train), ("test", te, test)):
            pred, target = predict(model, X[idx]), y[idx].ravel()
            frames.append(pd.DataFrame(dict(
                **meta, row_id=ids[idx], subject=s[idx], force=X[idx, 5],
                R=X[idx, 4], y=target, y_hat_raw=pred, y_hat=pred,
                error=pred.astype(float)-target.astype(float), split=role)))
            if role == "test":
                persons.append(person_metrics(target, pred, s[idx]).assign(**meta))
        print(f"seed={seed} fold={fold} wd={p['wd']} epochs={epochs}", flush=True)
    test, train, persons = map(lambda a: pd.concat(a, ignore_index=True),
                               (test, train, persons))
    np.testing.assert_array_equal(np.sort(test.row_id), np.sort(ids))
    for name, frame in dict(predictions=test, train_predictions=train,
                            selected_params=selected, subject_metrics=persons,
                            fold_assignments=assignments(data, splits, seed)).items():
        save_csv(folder / f"{name}.csv", frame)
    return persons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    configure_imports()
    torch.set_num_threads(1)
    digest = hashlib.sha256(args.npz.read_bytes()).hexdigest()
    data = load_data(args.npz)
    splits = build_splits(data)
    args.out.mkdir(parents=True, exist_ok=False)
    selections, tuning, details = {}, [], []
    for fold, (_, _, inner) in sorted(splits.items()):
        selections[fold], candidates, rows = tune(data, inner, fold)
        tuning.extend(candidates)
        details.extend(rows)
    save_csv(args.out / "tuning.csv", tuning)
    save_csv(args.out / "inner_metrics.csv", details)
    persons = pd.concat([run_seed(data, splits, selections, args.out, seed, digest)
                         for seed in SEEDS], ignore_index=True)
    avg = persons.groupby(["Fold", "subject"], as_index=False)[
        ["MAE", "RMSE", "bias"]].mean()
    save_csv(args.out / "seed_averaged_subject_metrics.csv", avg)
    save_csv(args.out / "seed_averaged_macro_metrics.csv",
             pd.DataFrame([avg[["MAE", "RMSE", "bias"]].mean()]))
    print(avg[["MAE", "RMSE", "bias"]].mean().to_string())


if __name__ == "__main__":
    main()

# Four candidates, three inner folds, tuning at seed 2026 only.
# All seeds reuse fixed selections, median epochs and native splits.
# Optimizer steps are derived from plain_fit's prescribed schedule.
# Assertions require running without Python -O.
# Historical saved split CSV equality is not independently verified.
# Code has not been execution-tested.
