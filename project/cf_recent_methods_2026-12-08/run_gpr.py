# run_gpr.py
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import joblib

import train_cf as tc
import recent_data as rd
import recent_features as features
import recent_gpr as rg


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)

def load_data(path):
    raw, y, s, ids = rd.load(path)
    X, names = features.extract(raw)

    require(X.shape == (1620, len(names)), "Feature shape mismatch")
    require(len(set(names)) == len(names), "Duplicate feature names")
    require(np.isfinite(X).all(), "Nonfinite features")
    require(len(np.unique(s)) == 9, "Expected nine subjects")

    data = dict(
        ids=ids, subject=s, y=y,
        X={rg.MODEL: X},
        common=np.ones(len(ids), dtype=bool),
        valid_acdc=np.ones(len(ids), dtype=bool),
        valid_lit=np.ones(len(ids), dtype=bool))

    return data, names


def configure_trainer(names):
    rg.configure(tc)
    tc.FEATURE_NAMES[rg.MODEL] = list(names)
    require(tc.MODELS == (rg.MODEL,), "Unexpected configured models")
    require(len(tc.parameter_grid(rg.MODEL)) == 4, "Invalid grid")

def save_tables(tables, out):
    require(isinstance(tables, dict), "Expected table dictionary")

    for name, table in tables.items():
        require(isinstance(table, pd.DataFrame), f"Invalid table: {name}")
        require(Path(name).name == name, "Invalid table name")
        table.to_csv(out/f"{name}.csv", index=False)


def verify_models(out):
    index = pd.read_csv(out/"model_index.csv")
    require(len(index) == 9, "Expected nine fitted GPR models")
    require(index["Fold"].is_unique, "Duplicate model folds")
    require(index["model"].eq(rg.MODEL).all(), "Unexpected model")

    for row in index.itertuples(index=False):
        path = (out/row.model_path).resolve()
        require(path.is_relative_to(out), "Escaping model path")
        require(path.is_file(), "Missing saved model")
        require(sha256(path) == row.sha256, "Model hash mismatch")

    return index

def verify_predictions(out, data):
    d = pd.read_csv(out/"predictions.csv", float_precision="round_trip")
    require(d["model"].eq(rg.MODEL).all(), "Unexpected predictions")
    require(d["row_id"].is_unique, "Duplicate test rows")

    ids = data["ids"]
    require(set(d["row_id"]) == set(ids), "Test coverage mismatch")
    d = d.set_index("row_id").loc[ids]

    np.testing.assert_array_equal(d["subject"], data["subject"])
    np.testing.assert_array_equal(
        d["y"].to_numpy(np.float32),
        data["y"].astype(np.float32))

    require(d["valid"].all(), "Unexpected invalid predictions")
    require(np.isfinite(d[["y_raw", "y_hat"]]).all().all(),
            "Nonfinite predictions")
    np.testing.assert_array_equal(
        d["y_hat"].to_numpy(), np.clip(d["y_raw"], 90., 100.))

def kernel_diagnostics(out, index, names):
    records, selected_features = [], []
    names = np.asarray(names)

    for row in index.itertuples(index=False):
        estimator = joblib.load(out/row.model_path)
        selector = estimator.named_steps["selector"]
        gpr = estimator.named_steps["regressor"]

        selected = selector.get_support(indices=True)
        require(len(selected) == gpr.X_train_.shape[1],
                "Selected feature count mismatch")
        require(selector.n_features_in_ == len(names),
                "Feature name coverage mismatch")

        records.append(dict(
            Fold=row.Fold, model=row.model,
            n_selected=len(selected),
            initial_length_scale=float(np.sqrt(len(selected))),
            optimized_length_scale=float(gpr.kernel_.k1.k2.length_scale),
            optimized_kernel=str(gpr.kernel_),
            log_marginal_likelihood=float(gpr.log_marginal_likelihood_value_),
            selected_features=json.dumps(names[selected].tolist())))

        for i in selected:
            selected_features.append(dict(
                Fold=row.Fold, model=row.model,
                feature_index=int(i), feature_name=str(names[i]),
                f_score=float(selector.scores_[i])))

    pd.DataFrame(records).to_csv(
        out/"kernel_diagnostics.csv", index=False)
    pd.DataFrame(selected_features).to_csv(
        out/"selected_features.csv", index=False)

def main():
    parser = argparse.ArgumentParser()
    for name in ("npz", "splits", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()

    out = args.out.resolve()
    require(not out.exists() or not any(out.iterdir()), "Output must be fresh")
    out.mkdir(parents=True, exist_ok=True)

    inputs = dict(npz=args.npz.resolve(), splits=args.splits.resolve(),
                  runner=Path(__file__).resolve())

    for module in (tc, rd, features, rg):
        inputs[module.__name__] = Path(module.__file__).resolve()

    hashes = {k: sha256(p) for k, p in inputs.items()}
    data, names = load_data(args.npz)
    configure_trainer(names)
    outer, splits = tc.load_splits(args.splits, data)

    pd.DataFrame(dict(
        feature_index=np.arange(len(names)),
        feature_name=names)).to_csv(out/"feature_names.csv", index=False)

    with threadpool_limits(limits=1):
        tables = tc.run(data, outer, splits, out)

    save_tables(tables, out)
    index = verify_models(out)
    verify_predictions(out, data)
    kernel_diagnostics(out, index, names)

    require(hashes == {k: sha256(p) for k, p in inputs.items()},
            "Inputs changed during run")

    outputs = {
        str(p.relative_to(out)): sha256(p)
        for p in sorted(out.rglob("*")) if p.is_file()}

    summary = dict(
        status="pass", dataset="cf", model=rg.MODEL,
        n_rows=len(data["ids"]),
        n_subjects=len(np.unique(data["subject"])),
        n_features=len(names), n_models=len(index),
        parameter_grid=rg.GRID,
        feature_selection="training_only_f_regression",
        feature_scaling="training_only_StandardScaler",
        target_normalization="training_only",
        kernel_optimization="log_marginal_likelihood",
        optimizer_restarts=0,
        initial_length_scale="sqrt_selected_feature_count",
        optimized_kernel_recorded=True,
        selected_feature_names_recorded=True,
        clipping_bounds=[90., 100.],
        force_input=False, threadpool_limit=1,
        checkpoint_hashes_verified=True,
        test_prediction_parity_verified=True,
        inputs={k: dict(path=str(p), sha256=hashes[k])
                for k, p in inputs.items()},
        outputs=outputs)

    (out/"summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8")

    print(f"{rg.MODEL}: {len(names)} features, {len(index)} models")
    if "model_comparison" in tables:
        print(tables["model_comparison"].to_string(index=False))


if __name__ == "__main__":
    main()
