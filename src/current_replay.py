from src import ROOT
import numpy as np
import pandas as pd
from pathlib import Path
import portable
import run_force_core as base
import audit_mae_routes as ar

MODELS = ("full", "no_force")
FIELDS = ("y", "r_corr", "spo2_phys", "delta")

def replay(study, cfg, out, seeds, folds):
    study, out = Path(study), Path(out)
    seeds, folds = tuple(seeds), tuple(folds)
    assert seeds and folds
    assert len(set(seeds)) == len(seeds)
    assert len(set(folds)) == len(folds)
    assert not out.exists()
    manifest = portable.verify_manifest(study, ROOT)
    data = base.load_data(cfg["npz"])
    splits = base.folds(base.load_splits(cfg["splits"], data), data)
    raw, F, y, subject, ids = data
    y, subject, ids = [np.asarray(x).reshape(-1) for x in (y, subject, ids)]
    selected = pd.read_csv(study/"selected_params.csv", float_precision="round_trip")
    saved = pd.read_csv(study/"test_predictions.csv", float_precision="round_trip")
    selected = selected[selected["model"].isin(MODELS) & selected["seed"].isin(seeds) & selected["Fold"].isin(folds)].copy()
    assert selected["dataset"].nunique() == 1
    dataset = selected["dataset"].iloc[0]
    saved = saved[saved["dataset"].eq(dataset)].copy()
    keys = ["model", "seed", "Fold"]
    expected = {(m, s, f) for m in MODELS for s in seeds for f in folds}
    assert not selected.duplicated(keys).any()
    assert set(selected[keys].itertuples(index=False, name=None)) == expected
    predictions, audits = [], []
    for row in selected.sort_values(keys).itertuples(index=False):
        seed, fold = int(row.seed), int(row.Fold)
        split = splits[fold]
        held, tr, te, inner = split
        assert not np.intersect1d(tr, te).size
        assert not np.intersect1d(subject[tr], subject[te]).size
        assert np.unique(subject[te]).size == 1
        assert np.all(subject[te] == held)
        saved_rows = saved[saved["model"].eq(row.model) & saved["seed"].eq(seed) & saved["Fold"].eq(fold)].copy()
        assert len(saved_rows) == len(te)
        assert saved_rows["row_id"].is_unique
        saved_rows = saved_rows.set_index("row_id").loc[ids[te]].reset_index()
        np.testing.assert_array_equal(saved_rows["row_id"], ids[te])
        np.testing.assert_array_equal(saved_rows["subject"], subject[te])
        np.testing.assert_array_equal(saved_rows["y_true"].to_numpy(np.float32), y[te].astype(np.float32))
        model, audit, state = ar.restore(study, row, data, split, cfg, manifest)
        natural, neutral = ar.verify_replay(model, audit, data, te, saved_rows)
        result = pd.DataFrame(dict(dataset=dataset, model=row.model, seed=seed, Fold=fold, row_id=ids[te], subject=subject[te], y_true=y[te]))
        for route, values in (("natural", natural), ("neutral", neutral)):
            for field in FIELDS:
                arr = np.asarray(values[field]).reshape(-1)
                assert len(arr) == len(te), (route, field)
                assert np.isfinite(arr).all(), (route, field)
                result[f"{route}_{field}"] = arr
        result["y_hat"] = result["natural_y"]
        predictions.append(result)
        diff = result["y_hat"].to_numpy(np.float64) - saved_rows["y_hat"].to_numpy(np.float64)
        np.testing.assert_allclose(diff, 0., atol=1e-5, rtol=0.)
        audits.append(dict(dataset=dataset, model=row.model, seed=seed, Fold=fold, n_rows=len(te), max_abs_diff=float(np.max(np.abs(diff))), replay_verified=True))
        print(f"REPLAY {row.model} seed={seed} Fold={fold}", flush=True)
    d = pd.concat(predictions, ignore_index=True)
    d = d.sort_values(keys+["row_id"]).reset_index(drop=True)
    assert not d.duplicated(keys+["row_id"]).any()
    assert len(audits) == len(expected)
    indices = np.concatenate([splits[f][2] for f in folds])
    assert len(np.unique(indices)) == len(indices)
    expected_ids = np.sort(ids[indices])
    for model in MODELS:
        for seed in seeds:
            g = d[d["model"].eq(model) & d["seed"].eq(seed)]
            np.testing.assert_array_equal(np.sort(g["row_id"]), expected_ids)
    assert len(d) == len(expected_ids)*len(MODELS)*len(seeds)
    d["error"] = d["y_hat"].astype(np.float64) - d["y_true"].astype(np.float64)
    d["abs_error"] = d["error"].abs()
    d["sq_error"] = d["error"]**2
    person_seed = d.groupby(["dataset", "model", "seed", "subject"], as_index=False).agg(n_rows=("row_id", "size"), MAE=("abs_error", "mean"), MSE=("sq_error", "mean"))
    person_seed["RMSE"] = np.sqrt(person_seed["MSE"])
    g = person_seed.groupby(["dataset", "model", "subject"])
    assert g["seed"].nunique().eq(len(seeds)).all()
    assert g["n_rows"].nunique().eq(1).all()
    person = g[["MAE", "RMSE"]].mean().reset_index()
    person["n_rows"] = g["n_rows"].first().to_numpy()
    person["n_seeds"] = g["seed"].nunique().to_numpy()
    macro = person.groupby(["dataset", "model"], as_index=False).agg(MAE=("MAE", "mean"), RMSE=("RMSE", "mean"), n_subjects=("subject", "nunique"))
    macro["n_seeds"] = len(seeds)
    macro["n_folds"] = len(folds)
    assert len(macro) == len(MODELS)
    assert macro["n_subjects"].eq(len(folds)).all()
    assert len(person) == len(MODELS)*len(folds)
    assert len(person_seed) == len(expected)
    portable.verify_manifest(study, ROOT)
    out.mkdir(parents=True, exist_ok=False)
    d.to_csv(out/"predictions.csv", index=False)
    person_seed.to_csv(out/"person_seed_metrics.csv", index=False)
    person.to_csv(out/"per_person_metrics.csv", index=False)
    macro.to_csv(out/"macro_metrics.csv", index=False)
    pd.DataFrame(audits).to_csv(out/"replay_audit.csv", index=False)
    print(macro.to_string(index=False))
    return macro
