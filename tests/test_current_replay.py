import sys
from src import ROOT
sys.path.insert(0, str(ROOT/"src"))
import numpy as np
import pandas as pd
import pytest
import torch
import portable
import audit_mae_routes as ar
from current_setup import setup
from current_replay import replay

SEED, FOLD = 2026, 1
ATOL = 1e-5
MODELS = ("full", "no_force")
FIELDS = ("y", "r_corr", "spo2_phys", "delta")

@pytest.fixture(scope="module")
def context():
    import json
    settings = json.loads((ROOT/"config"/"cpu.yaml").read_text(encoding="utf-8"))
    study = (ROOT/settings["study"]).resolve(strict=True)
    config = (ROOT/settings["model_config"]).resolve(strict=True)
    assert study.is_relative_to(ROOT)
    assert config.is_relative_to(ROOT)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_initialized()
    cfg, data, splits, manifest, _ = setup(study, config, ROOT)
    cfg["trainer"] = str(portable.resolve_input(cfg["trainer"], ROOT))
    return study, cfg, data, splits, manifest

def load_rows(study, filename, model):
    d = pd.read_csv(study/filename, float_precision="round_trip")
    d = d[d["dataset"].eq("cf") & d["model"].eq(model) & d["seed"].eq(SEED) & d["Fold"].eq(FOLD)].copy()
    assert len(d) > 0
    return d

def restore_fold(context, name):
    study, cfg, data, splits, manifest = context
    selected = load_rows(study, "selected_params.csv", name)
    assert len(selected) == 1
    row = next(selected.itertuples(index=False))
    split = splits[FOLD]
    held, tr, te, inner = split
    model, audit, state = ar.restore(study, row, data, split, cfg, manifest)
    _, _, y, subject, ids = data
    y, subject, ids = [np.asarray(x).reshape(-1) for x in (y, subject, ids)]
    saved = load_rows(study, "test_predictions.csv", name)
    assert len(saved) == len(te)
    assert saved["row_id"].is_unique
    saved = saved.set_index("row_id").loc[ids[te]].reset_index()
    np.testing.assert_array_equal(saved["row_id"], ids[te])
    np.testing.assert_array_equal(saved["subject"], subject[te])
    np.testing.assert_array_equal(saved["y_true"].to_numpy(np.float32), y[te].astype(np.float32))
    natural, neutral = ar.verify_replay(model, audit, data, te, saved)
    return model, natural, neutral, saved

def test_full_parameter_count(context):
    model, natural, neutral, saved = restore_fold(context, "full")
    assert sum(p.numel() for p in model.parameters()) == 339
    assert all(p.device.type == "cpu" for p in model.parameters())

@pytest.mark.parametrize("name", MODELS)
def test_zero_residual(context, name):
    _, natural, neutral, _ = restore_fold(context, name)
    for values in (natural, neutral):
        delta = np.asarray(values["delta"]).reshape(-1)
        np.testing.assert_array_equal(delta, np.zeros_like(delta))
        np.testing.assert_allclose(values["y"], values["spo2_phys"], atol=ATOL, rtol=0.)

def test_no_force_invariance(context):
    _, natural, neutral, _ = restore_fold(context, "no_force")
    for field in FIELDS:
        np.testing.assert_allclose(natural[field], neutral[field], atol=ATOL, rtol=0.)

@pytest.mark.parametrize("name", MODELS)
def test_saved_prediction_parity(context, name):
    _, natural, neutral, saved = restore_fold(context, name)
    for values in (natural, neutral):
        for field in FIELDS:
            x = np.asarray(values[field]).reshape(-1)
            assert len(x) == len(saved)
            assert np.isfinite(x).all()
    np.testing.assert_allclose(np.asarray(natural["y"]).reshape(-1), saved["y_hat"].to_numpy(), atol=ATOL, rtol=0.)

def test_current_replay(context, tmp_path):
    study, cfg, data, splits, manifest = context
    out = tmp_path/"replay"
    macro = replay(study, cfg, out, [SEED], [FOLD])
    pred = pd.read_csv(out/"predictions.csv", float_precision="round_trip")
    assert set(pred["model"]) == set(MODELS)
    assert set(pred["seed"]) == {SEED}
    assert set(pred["Fold"]) == {FOLD}
    assert set(pred["dataset"]) == {"cf"}
    te = splits[FOLD][2]
    ids = np.asarray(data[4]).reshape(-1)
    assert len(pred) == 2*len(te)
    assert not pred.duplicated(["model", "row_id"]).any()
    for name, g in pred.groupby("model"):
        np.testing.assert_array_equal(np.sort(g["row_id"]), np.sort(ids[te]))
        assert g["subject"].nunique() == 1
        e = g["y_hat"].to_numpy()-g["y_true"].to_numpy()
        row = macro[macro["model"].eq(name)]
        assert len(row) == 1
        assert row["MAE"].iloc[0] == pytest.approx(np.abs(e).mean())
        assert row["RMSE"].iloc[0] == pytest.approx(np.sqrt((e**2).mean()))
    assert len(macro) == 2
    assert macro["n_subjects"].eq(1).all()
    assert macro["n_seeds"].eq(1).all()
    assert macro["n_folds"].eq(1).all()
    for name in ("predictions.csv", "person_seed_metrics.csv", "per_person_metrics.csv", "macro_metrics.csv", "replay_audit.csv"):
        assert (out/name).is_file()
    pd.testing.assert_frame_equal(macro.reset_index(drop=True), pd.read_csv(out/"macro_metrics.csv"), check_exact=False, atol=1e-12, rtol=0.)
    assert portable.verify_manifest(study, ROOT) == manifest
    assert not torch.cuda.is_initialized()
