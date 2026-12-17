# train_lit.py
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression


MODELS = (
    "SVR_ACDC", "kNN_FFT_RMS", "OLS_FFT_RMS",
    "OLS_R_linear", "OLS_R_quadratic",
)

FEATURE_NAMES = {
    "SVR_ACDC": ["ACir", "DCir", "ACred", "DCred"],
    "kNN_FFT_RMS": ["R_fft", "AC_RMS_ratio"],
    "OLS_FFT_RMS": ["R_fft", "AC_RMS_ratio"],
    "OLS_R_linear": ["R_fft"],
    "OLS_R_quadratic": ["R_fft", "R_fft_squared"],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False),
        encoding="utf-8")


def load_data(npz_path, features_path):
    with np.load(npz_path, allow_pickle=False) as z:
        ids = (z["row_id"].reshape(-1) if "row_id" in z.files
               else np.arange(len(z["Sub"].reshape(-1))))
        subject = z["Sub"].reshape(-1)
        y = z["SpO2_mean"].reshape(-1).astype(np.float64)
        raw = z["phys_feat_segments"].astype(np.float64)

    n = len(ids)
    require(len(np.unique(ids)) == n, "Duplicate NPZ IDs")
    require(len(subject) == len(y) == n, "NPZ length mismatch")
    require(raw.shape == (n, 5), "Invalid physical feature shape")
    require(np.isfinite(y).all(), "Nonfinite labels")
    require(pd.notna(subject).all(), "Missing subject IDs")

    features = read_csv(features_path)

    required = {"row_id", "R_fft", "AC_RMS_ratio", "valid"}
    require(required <= set(features.columns),
            "Missing literature feature columns")
    require(features["row_id"].is_unique, "Duplicate feature IDs")
    require(set(features["row_id"]) == set(ids),
            "NPZ/literature feature coverage mismatch")

    features = features.set_index("row_id").loc[ids].reset_index()
    np.testing.assert_array_equal(features["row_id"], ids)

    require(pd.api.types.is_bool_dtype(features["valid"]),
            "Invalid feature validity dtype")

    if "subject" in features:
        np.testing.assert_array_equal(features["subject"], subject)

    lit = features[["R_fft", "AC_RMS_ratio"]].to_numpy(dtype=float)
    valid_lit = features["valid"].to_numpy(dtype=bool)

    require(np.isfinite(lit[valid_lit]).all(),
            "Nonfinite valid literature features")
    require(np.all(lit[valid_lit] > 0.),
            "Nonpositive valid literature features")
    require(np.isnan(lit[~valid_lit]).all(),
            "Invalid literature rows must contain NaN")

    acdc = raw[:, :4]
    valid_acdc = (
        np.isfinite(acdc).all(axis=1)
        & (acdc[:, 0] > 0.)
        & (acdc[:, 2] > 0.))

    # Common support for all three models.
    common = valid_acdc & valid_lit

    require(common.any(), "No common valid feature support")

    return dict(
        ids=ids, subject=subject, y=y,
        X={
            "SVR_ACDC": acdc,
            "kNN_FFT_RMS": lit,
            "OLS_FFT_RMS": lit,
            "OLS_R_linear": lit[:, :1],
            "OLS_R_quadratic": np.column_stack([
                lit[:, 0], np.square(lit[:, 0])]),
        },
        valid_acdc=valid_acdc,
        valid_lit=valid_lit,
        common=common)


def positions(ids, lookup):
    require(pd.Series(ids).is_unique, "Duplicate partition IDs")
    require(all(x in lookup for x in ids), "Unknown split row ID")

    return np.array([lookup[x] for x in ids], dtype=np.int64)


def role_positions(table, role, lookup):
    return positions(
        table.loc[table["role"].eq(role), "row_id"].to_numpy(),
        lookup)


def verify_partition(train, test, expected, subject):
    require(len(train) > 0 and len(test) > 0, "Empty partition")
    require(not np.intersect1d(train, test).size,
            "Overlapping partition rows")

    np.testing.assert_array_equal(
        np.sort(np.concatenate([train, test])),
        np.sort(expected))

    require(not set(subject[train]) & set(subject[test]),
            "Subject leakage")


def load_splits(path, data):
    splits = read_csv(path)

    required = {
        "Fold", "inner_fold", "role", "row_id", "subject",
    }
    require(required <= set(splits.columns),
            "Missing frozen split columns")

    # Expected schema:
    # outer_train, outer_test, inner_train, inner_val.
    allowed = {"outer_train", "outer_test", "inner_train", "inner_val"}

    require(set(splits["role"]) == allowed,
            "Unexpected frozen split roles")
    require(splits["Fold"].notna().all(), "Missing outer fold IDs")
    require(splits["row_id"].notna().all(), "Missing split row IDs")

    lookup = {x: i for i, x in enumerate(data["ids"])}
    subject = data["subject"]

    require(splits["row_id"].isin(lookup).all(),
            "Unknown split IDs")

    expected_subject = splits["row_id"].map(
        dict(zip(data["ids"], subject)))

    np.testing.assert_array_equal(splits["subject"], expected_subject)

    outer, all_test = [], []
    all_positions = np.arange(len(subject))

    for fold, g in splits.groupby("Fold", sort=True):
        tr = role_positions(g, "outer_train", lookup)
        te = role_positions(g, "outer_test", lookup)

        verify_partition(tr, te, all_positions, subject)

        held = np.unique(subject[te])
        require(len(held) == 1, "Outer fold is not LOSO")

        inner = []
        inner_rows = g[g["role"].isin(["inner_train", "inner_val"])]

        require(inner_rows["inner_fold"].notna().all(),
                "Missing inner fold IDs")

        for inner_fold, h in inner_rows.groupby("inner_fold", sort=True):
            itr = role_positions(h, "inner_train", lookup)
            iva = role_positions(h, "inner_val", lookup)

            verify_partition(itr, iva, tr, subject)

            inner.append(dict(
                inner_fold=inner_fold,
                train=itr, val=iva))

        require(len(inner) == 3, "Expected three inner folds")
        val_subjects = [
            set(subject[p["val"]]) for p in inner]
        for a, b in itertools.combinations(val_subjects, 2):
            require(not a & b, "Overlapping inner validation subjects")
        require(set.union(*val_subjects) == set(subject[tr]),
                "Incomplete inner validation subject coverage")
        np.testing.assert_array_equal(
            np.sort(np.concatenate([p["val"] for p in inner])),
            np.sort(tr))

        outer.append(dict(
            Fold=fold,
            test_subject=held[0],
            train=tr, test=te,
            inner=inner))

        all_test.extend(te.tolist())

    np.testing.assert_array_equal(
        np.sort(all_test), all_positions)

    require(len(outer) == len(np.unique(subject)),
            "Incorrect LOSO fold count")

    return outer, splits


def restrict_partition(idx, data):
    return idx[data["common"][idx]]


def parameter_grid(model):
    if model == "SVR_ACDC":
        return [
            dict(C=C, gamma=gamma)
            for C, gamma in itertools.product(
                (1., 10.), ("scale", .1))
        ]

    if model == "kNN_FFT_RMS":
        return [
            dict(n_neighbors=k)
            for k in (15, 31, 63, 127)
        ]

    if model in ("OLS_FFT_RMS", "OLS_R_linear", "OLS_R_quadratic"):
        return [{}]

    raise ValueError(f"Unknown model: {model}")


def make_model(model, params):
    if model == "SVR_ACDC":
        estimator = SVR(
            kernel="rbf", epsilon=.05, **params)

    elif model == "kNN_FFT_RMS":
        estimator = KNeighborsRegressor(
            weights="distance",
            metric="minkowski", p=2,
            n_jobs=1, **params)

    elif model in ("OLS_FFT_RMS", "OLS_R_linear", "OLS_R_quadratic"):
        estimator = LinearRegression(
            fit_intercept=True, n_jobs=1)

    else:
        raise ValueError(f"Unknown model: {model}")

    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", estimator),
    ])


def fit_partition(data, model, params, train):
    require(len(train) > 0, "Empty valid training partition")
    require(data["common"][train].all(),
            "Invalid training feature support")

    if model == "kNN_FFT_RMS":
        require(params["n_neighbors"] <= len(train),
                "k exceeds valid training sample count")

    X = data["X"][model][train]
    y = data["y"][train]

    require(np.isfinite(X).all(), "Nonfinite training features")
    require(np.isfinite(y).all(), "Nonfinite training labels")

    estimator = make_model(model, params)
    if model in (
        "SVR_ACDC", "OLS_FFT_RMS",
        "OLS_R_linear", "OLS_R_quadratic"
    ):
        subjects = data["subject"][train]
        unique, inverse, counts = np.unique(
            subjects, return_inverse=True, return_counts=True)
        weights = len(train)/(len(unique)*counts[inverse])

        np.testing.assert_allclose(weights.mean(), 1.)
        np.testing.assert_allclose(
            np.bincount(inverse, weights=weights),
            len(train)/len(unique))

        estimator.fit(X, y, regressor__sample_weight=weights)
    else:
        estimator.fit(X, y)

    scaler = estimator.named_steps["scaler"]

    np.testing.assert_allclose(
        scaler.mean_, X.mean(axis=0),
        atol=1e-10, rtol=1e-10)

    np.testing.assert_allclose(
        scaler.var_, X.var(axis=0, ddof=0),
        atol=1e-10, rtol=1e-10)

    require(np.all(np.asarray(scaler.n_samples_seen_) == len(train)),
            "Scaler training count mismatch")

    return estimator


def predict_partition(estimator, data, model, idx, raw=False):
    require(data["common"][idx].all(),
            "Invalid prediction feature support")

    if len(idx) == 0:
        return np.empty(0, dtype=float)

    X = data["X"][model][idx]
    prediction = np.asarray(estimator.predict(X), dtype=float)

    require(prediction.shape == (len(idx),),
            "Prediction shape mismatch")
    require(np.isfinite(prediction).all(), "Nonfinite prediction")

    return prediction if raw else np.clip(prediction, 90., 100.)


def person_metrics(y, prediction, subject):
    require(len(y) == len(prediction) == len(subject),
            "Metric length mismatch")

    rows = []

    for person in np.unique(subject):
        mask = subject == person
        error = prediction[mask]-y[mask]

        rows.append(dict(
            subject=person,
            n_rows=int(mask.sum()),
            MAE=float(np.mean(np.abs(error))),
            RMSE=float(np.sqrt(np.mean(error**2))),
            bias=float(np.mean(error))))

    return pd.DataFrame(
        rows, columns=["subject", "n_rows", "MAE", "RMSE", "bias"])


def validation_score(data, idx, prediction):
    metrics = person_metrics(
        data["y"][idx], prediction, data["subject"][idx])

    require(len(metrics) > 0, "Empty validation metrics")

    mae = float(metrics["MAE"].mean())
    rmse = float(metrics["RMSE"].mean())

    return dict(
        val_MAE=mae,
        val_RMSE=rmse,
        val_score=mae+rmse,
        n_val_rows=len(idx),
        n_val_subjects=len(metrics))


def verify_common_coverage(data, original, restricted):
    np.testing.assert_array_equal(
        restricted, original[data["common"][original]])

    require(len(restricted) > 0, "Empty common-support partition")

    require(set(data["subject"][restricted]) ==
            set(data["subject"][original]),
            "Common support removes an entire partition subject")


def prepare_fold(data, fold):
    train = restrict_partition(fold["train"], data)
    test = restrict_partition(fold["test"], data)

    verify_common_coverage(data, fold["train"], train)
    verify_common_coverage(data, fold["test"], test)

    verify_partition(
        train, test, np.flatnonzero(data["common"]),
        data["subject"])

    inner = []

    for part in fold["inner"]:
        itr = restrict_partition(part["train"], data)
        iva = restrict_partition(part["val"], data)

        verify_common_coverage(data, part["train"], itr)
        verify_common_coverage(data, part["val"], iva)

        verify_partition(itr, iva, train, data["subject"])

        inner.append(dict(
            inner_fold=part["inner_fold"],
            train=itr, val=iva))

    return dict(
        Fold=fold["Fold"],
        test_subject=fold["test_subject"],
        train=train, test=test,
        inner=inner)


def evaluate_candidate(data, fold, model, params, candidate_id):
    diagnostics = []

    if model == "kNN_FFT_RMS":
        min_train = min(len(p["train"]) for p in fold["inner"])

        if params["n_neighbors"] > min_train:
            return dict(
                Fold=fold["Fold"],
                model=model,
                candidate_id=candidate_id,
                params=json.dumps(params),
                eligible=False,
                reason="k_exceeds_inner_training_size",
                val_MAE=np.nan,
                val_RMSE=np.nan,
                val_score=np.nan,
                n_inner_folds=len(fold["inner"])), diagnostics

    for part in fold["inner"]:
        tr, va = part["train"], part["val"]

        estimator = fit_partition(data, model, params, tr)
        prediction = predict_partition(estimator, data, model, va)

        metrics = validation_score(data, va, prediction)

        diagnostics.append(dict(
            Fold=fold["Fold"],
            inner_fold=part["inner_fold"],
            model=model,
            candidate_id=candidate_id,
            params=json.dumps(params),
            n_train_rows=len(tr),
            n_train_subjects=len(np.unique(data["subject"][tr])),
            scaler_train_only_verified=True,
            **metrics))

    table = pd.DataFrame(diagnostics)
    weights = table["n_val_subjects"].to_numpy(dtype=float)
    require(len(weights) == 3, "Expected three validation folds")
    require(np.all(weights > 0.), "Empty validation subject group")
    require(weights.sum() == len(np.unique(
        data["subject"][fold["train"]])),
        "Validation subject count mismatch")
    mae = float(np.average(table["val_MAE"], weights=weights))
    rmse = float(np.average(table["val_RMSE"], weights=weights))

    return dict(
        Fold=fold["Fold"],
        model=model,
        candidate_id=candidate_id,
        params=json.dumps(params),
        eligible=True,
        reason="",
        val_MAE=mae,
        val_RMSE=rmse,
        val_score=mae+rmse,
        n_val_subjects_total=int(weights.sum()),
        n_inner_folds=len(table)), diagnostics


def select_candidate(data, fold, model):
    candidates, diagnostics = [], []
    grid = parameter_grid(model)

    for candidate_id, params in enumerate(grid):
        record, inner = evaluate_candidate(
            data, fold, model, params, candidate_id)

        candidates.append(record)
        diagnostics.extend(inner)

    eligible = [c for c in candidates if c["eligible"]]

    require(len(eligible) > 0,
            f"No eligible candidates: {model}, Fold {fold['Fold']}")

    best = min(
        eligible,
        key=lambda c: (c["val_score"], c["candidate_id"]))

    params = grid[best["candidate_id"]]

    return params, best, candidates, diagnostics


def prediction_rows(data, original, valid_idx,
                    prediction, fold, model, role, raw_prediction):
    require(len(valid_idx) == len(prediction),
            "Prediction support mismatch")

    pred = pd.Series(prediction, index=valid_idx)
    y_hat = pred.reindex(original).to_numpy(dtype=float)
    require(len(raw_prediction) == len(valid_idx), "Raw length mismatch")
    raw = pd.Series(raw_prediction, index=valid_idx)
    y_raw = raw.reindex(original).to_numpy(dtype=float)
    np.testing.assert_array_equal(y_hat, np.clip(y_raw, 90., 100.))
    valid = data["common"][original]

    require(np.isfinite(y_hat[valid]).all(),
            "Missing valid prediction")
    require(np.isnan(y_hat[~valid]).all(),
            "Invalid row received prediction")

    return pd.DataFrame(dict(
        Fold=fold["Fold"],
        test_subject=fold["test_subject"],
        model=model,
        role=role,
        row_id=data["ids"][original],
        subject=data["subject"][original],
        y=data["y"][original],
        y_hat=y_hat,
        y_raw=y_raw,
        valid_acdc=data["valid_acdc"][original],
        valid_lit=data["valid_lit"][original],
        valid=valid))


def save_model(estimator, path, data, model, train, test):
    joblib.dump(estimator, path)
    restored = joblib.load(path)

    for idx in (train, test):
        original = predict_partition(estimator, data, model, idx)
        replay = predict_partition(restored, data, model, idx)

        np.testing.assert_array_equal(original, replay)
        np.testing.assert_array_equal(
            predict_partition(estimator, data, model, idx, raw=True),
            predict_partition(restored, data, model, idx, raw=True))

    return sha256(path)


def run_fold(data, original_fold, fold, model, out):
    params, best, candidates, diagnostics = select_candidate(
        data, fold, model)

    train, test = fold["train"], fold["test"]

    estimator = fit_partition(data, model, params, train)

    train_raw = predict_partition(estimator, data, model, train, raw=True)
    test_raw = predict_partition(estimator, data, model, test, raw=True)
    train_pred = np.clip(train_raw, 90., 100.)
    test_pred = np.clip(test_raw, 90., 100.)

    predictions = prediction_rows(
        data, original_fold["test"], test,
        test_pred, fold, model, "outer_test", test_raw)

    train_predictions = prediction_rows(
        data, original_fold["train"], train,
        train_pred, fold, model, "outer_train", train_raw)

    model_path = out/"models"/model/f"fold_{fold['Fold']}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    digest = save_model(
        estimator, model_path, data, model, train, test)

    scaler = estimator.named_steps["scaler"]

    index = dict(
        Fold=fold["Fold"],
        test_subject=fold["test_subject"],
        model=model,
        model_path=str(model_path.relative_to(out)),
        sha256=digest,
        params=json.dumps(params),
        feature_names=json.dumps(FEATURE_NAMES[model]),
        scaler_mean=json.dumps(scaler.mean_.tolist()),
        scaler_scale=json.dumps(scaler.scale_.tolist()),
        n_train_original=len(original_fold["train"]),
        n_test_original=len(original_fold["test"]),
        n_train_valid=len(train),
        n_test_valid=len(test),
        n_train_subjects=len(np.unique(data["subject"][train])),
        scaler_train_only_verified=True,
        model_replay_verified=True)

    print(
        f"{model} | Fold {fold['Fold']} | "
        f"params={params} | "
        f"test coverage={len(test)}/{len(original_fold['test'])}",
        flush=True)

    return (
        predictions, train_predictions,
        best, candidates, diagnostics, index)


def verify_predictions(predictions, data):
    require("y_raw" in predictions, "Missing raw predictions")
    valid = predictions["valid"].to_numpy(dtype=bool)
    raw = predictions["y_raw"].to_numpy(dtype=float)
    require(np.isfinite(raw[valid]).all(), "Nonfinite raw prediction")
    require(np.isnan(raw[~valid]).all(), "Invalid row has raw prediction")
    np.testing.assert_array_equal(
        predictions["y_hat"], np.clip(raw, 90., 100.))
    ids = data["ids"]

    for model in MODELS:
        g = predictions[predictions["model"].eq(model)]

        require(len(g) == len(ids), "Incomplete test coverage")
        require(g["row_id"].is_unique, "Duplicate test predictions")
        require(set(g["row_id"]) == set(ids), "Missing test IDs")

        g = g.set_index("row_id").loc[ids]

        np.testing.assert_array_equal(g["subject"], data["subject"])
        np.testing.assert_array_equal(g["y"], data["y"])
        np.testing.assert_array_equal(g["valid"], data["common"])

        require(np.isfinite(g.loc[g["valid"], "y_hat"]).all(),
                "Missing valid predictions")
        require(g.loc[~g["valid"], "y_hat"].isna().all(),
                "Invalid rows have predictions")

    reference = predictions[
        predictions["model"].eq(MODELS[0])].sort_values("row_id")

    for model in MODELS[1:]:
        g = predictions[
            predictions["model"].eq(model)].sort_values("row_id")

        for col in ("row_id", "Fold", "subject", "y", "valid"):
            np.testing.assert_array_equal(g[col], reference[col])


def verify_train_predictions(predictions, data, outer):
    require("y_raw" in predictions, "Missing raw predictions")
    valid = predictions["valid"].to_numpy(dtype=bool)
    raw = predictions["y_raw"].to_numpy(dtype=float)
    require(np.isfinite(raw[valid]).all(), "Nonfinite raw prediction")
    require(np.isnan(raw[~valid]).all(), "Invalid row has raw prediction")
    np.testing.assert_array_equal(
        predictions["y_hat"], np.clip(raw, 90., 100.))
    for fold in outer:
        idx = fold["train"]
        expected_ids = data["ids"][idx]

        for model in MODELS:
            g = predictions[
                predictions["Fold"].eq(fold["Fold"])
                & predictions["model"].eq(model)]

            require(g["row_id"].is_unique,
                    "Duplicate training predictions")

            require(set(g["row_id"]) == set(expected_ids),
                    "Training prediction coverage mismatch")

            g = g.set_index("row_id").loc[expected_ids]

            np.testing.assert_array_equal(g["subject"], data["subject"][idx])
            np.testing.assert_array_equal(g["y"], data["y"][idx])
            np.testing.assert_array_equal(g["valid"], data["common"][idx])

            require(np.isfinite(g.loc[g["valid"], "y_hat"]).all(),
                    "Missing valid training predictions")

            require(g.loc[~g["valid"], "y_hat"].isna().all(),
                    "Invalid training rows have predictions")


def summarize_test(predictions):
    rows = []

    for (model, fold), g in predictions.groupby(["model", "Fold"]):
        valid = g[g["valid"]]

        metrics = person_metrics(
            valid["y"].to_numpy(),
            valid["y_hat"].to_numpy(),
            valid["subject"].to_numpy())

        require(len(metrics) == 1, "Invalid LOSO test metrics")

        metrics.insert(0, "Fold", fold)
        metrics.insert(0, "model", model)
        metrics["n_original_rows"] = len(g)
        metrics["coverage"] = len(valid)/len(g)

        rows.append(metrics)

    return pd.concat(rows, ignore_index=True)


def summarize_train(predictions):
    rows = []

    for (model, fold), g in predictions.groupby(["model", "Fold"]):
        valid = g[g["valid"]]

        metrics = person_metrics(
            valid["y"].to_numpy(),
            valid["y_hat"].to_numpy(),
            valid["subject"].to_numpy())

        metrics.insert(0, "Fold", fold)
        metrics.insert(0, "model", model)

        rows.append(metrics)

    fold_person = pd.concat(rows, ignore_index=True)

    # First average repeated outer-training evaluations per person.
    person = (
        fold_person.groupby(["model", "subject"], as_index=False)
        .agg(
            MAE=("MAE", "mean"),
            RMSE=("RMSE", "mean"),
            bias=("bias", "mean"),
            n_folds=("Fold", "nunique")))

    return fold_person, person


def summarize_models(test, train):
    rows = []

    for model in MODELS:
        te = test[test["model"].eq(model)]
        tr = train[train["model"].eq(model)]

        rows.append(dict(
            model=model,
            n_test_subjects=len(te),
            n_test_rows=int(te["n_rows"].sum()),
            n_original_test_rows=int(te["n_original_rows"].sum()),
            test_coverage=float(
                te["n_rows"].sum()/te["n_original_rows"].sum()),
            test_MAE=float(te["MAE"].mean()),
            test_RMSE=float(te["RMSE"].mean()),
            test_bias=float(te["bias"].mean()),
            train_MAE=float(tr["MAE"].mean()),
            train_RMSE=float(tr["RMSE"].mean()),
            train_bias=float(tr["bias"].mean()),
            MAE_gap=float(te["MAE"].mean()-tr["MAE"].mean()),
            RMSE_gap=float(te["RMSE"].mean()-tr["RMSE"].mean())))

    return pd.DataFrame(rows)


def coverage_rows(data):
    d = pd.DataFrame(dict(
        row_id=data["ids"],
        subject=data["subject"],
        valid_acdc=data["valid_acdc"],
        valid_lit=data["valid_lit"],
        common_valid=data["common"]))

    summary = (
        d.groupby("subject", as_index=False)
        .agg(
            n_original=("row_id", "size"),
            n_valid_acdc=("valid_acdc", "sum"),
            n_valid_lit=("valid_lit", "sum"),
            n_common=("common_valid", "sum")))

    summary["common_fraction"] = (
        summary["n_common"]/summary["n_original"])

    return d, summary


def split_coverage(splits, data):
    d = splits.copy()

    lookup = dict(zip(data["ids"], data["common"]))
    d["common_valid"] = d["row_id"].map(lookup)

    require(d["common_valid"].notna().all(),
            "Unmapped split validity")

    return d


def run(data, outer, splits, out):
    predictions, train_predictions = [], []
    selected, candidates, diagnostics, index = [], [], [], []

    # Validate every restricted fold before fitting any model.
    prepared = [prepare_fold(data, fold) for fold in outer]

    for original, fold in zip(outer, prepared):
        for model in MODELS:
            result = run_fold(data, original, fold, model, out)
            te, tr, best, grid, inner, entry = result

            predictions.append(te)
            train_predictions.append(tr)
            selected.append(best)
            candidates.extend(grid)
            diagnostics.extend(inner)
            index.append(entry)

    predictions = pd.concat(predictions, ignore_index=True)
    train_predictions = pd.concat(train_predictions, ignore_index=True)

    verify_predictions(predictions, data)
    verify_train_predictions(train_predictions, data, outer)

    test = summarize_test(predictions)
    train_fold_person, train_person = summarize_train(train_predictions)

    comparison = summarize_models(test, train_person)
    coverage, person_coverage = coverage_rows(data)

    return dict(
        predictions=predictions,
        train_predictions=train_predictions,
        candidate_scores=pd.DataFrame(candidates),
        selected_candidates=pd.DataFrame(selected),
        inner_diagnostics=pd.DataFrame(diagnostics),
        model_index=pd.DataFrame(index),
        test_person_metrics=test,
        train_fold_person_metrics=train_fold_person,
        train_person_metrics=train_person,
        model_comparison=comparison,
        row_coverage=coverage,
        person_coverage=person_coverage,
        split_assignments=split_coverage(splits, data))


def main():
    parser = argparse.ArgumentParser()

    for name in ("npz", "features", "splits", "out"):
        parser.add_argument("--"+name, type=Path, required=True)

    args = parser.parse_args()
    out = args.out.resolve()

    require(not out.exists() or not any(out.iterdir()),
            "Output directory must be fresh")

    out.mkdir(parents=True, exist_ok=True)

    inputs = dict(
        npz=args.npz.resolve(),
        features=args.features.resolve(),
        splits=args.splits.resolve(),
        trainer=Path(__file__).resolve())

    try:
        hashes = {k: sha256(p) for k, p in inputs.items()}

        data = load_data(inputs["npz"], inputs["features"])
        outer, splits = load_splits(inputs["splits"], data)

        tables = run(data, outer, splits, out)

        for name, table in tables.items():
            table.to_csv(out/f"{name}.csv", index=False)

        require(hashes == {k: sha256(p) for k, p in inputs.items()},
                "Inputs changed during training")

        restored = read_csv(out/"predictions.csv")
        verify_predictions(restored, data)

        for row in tables["model_index"].itertuples(index=False):
            require(sha256(out/row.model_path) == row.sha256,
                    "Saved model hash mismatch")

        n = len(data["ids"])
        n_common = int(data["common"].sum())

        summary = dict(
            status="pass",
            models=list(MODELS),
            feature_names=FEATURE_NAMES,
            parameter_grids={
                model: parameter_grid(model) for model in MODELS},
            n_original_rows=n,
            n_common_valid_rows=n_common,
            n_invalid_rows=n-n_common,
            common_coverage=n_common/n,
            n_subjects=len(np.unique(data["subject"])),
            n_outer_folds=len(outer),
            n_inner_folds_per_outer=[
                len(fold["inner"]) for fold in outer],
            n_saved_models=len(tables["model_index"]),
            n_candidate_evaluations=len(tables["candidate_scores"]),
            n_inner_fits=len(tables["inner_diagnostics"]),
            frozen_outer_LOSO_verified=True,
            frozen_inner_roles_verified=True,
            split_subject_disjointness_verified=True,
            split_regeneration_performed=False,
            common_feature_support_verified=True,
            scaler_train_only_verified=True,
            hyperparameter_selection="inner_validation_only",
            validation_score="person_macro_MAE_plus_RMSE",
            inner_aggregation="validation_person_count_weighted",
            three_inner_folds_verified=True,
            inner_validation_subject_disjointness_verified=True,
            inner_validation_row_coverage_verified=True,
            R_only_control_source="R_fft",
            R_only_control_degrees=[1, 2],
            test_aggregation="equal_person_mean",
            train_aggregation="fold_mean_per_person_then_person_mean",
            svr_epsilon=.05,
            knn_weights="distance",
            knn_distance="euclidean",
            prediction_clipping=True,
            prediction_bounds=[90., 100.],
            raw_predictions_retained=True,
            validation_uses_clipped_predictions=True,
            subject_balanced_models=[
                "SVR_ACDC", "OLS_FFT_RMS",
                "OLS_R_linear", "OLS_R_quadratic"],
            sample_weight_definition="N/(S*n_subject)",
            scaler_subject_weighted=False,
            row_id_fallback="arange_if_missing",
            invalid_feature_imputation=False,
            invalid_prediction_representation="NaN",
            all_original_test_ids_preserved=True,
            test_labels_used_for_selection=False,
            model_serialization_replay_verified=True,
            original_inputs_modified=False,
            inputs={
                k: dict(path=str(p), sha256=hashes[k])
                for k, p in inputs.items()},
            outputs={
                str(p.relative_to(out)): sha256(p)
                for p in sorted(out.rglob("*")) if p.is_file()})

        write_json(out/"summary.json", summary)

        print("\nModel comparison:")
        print(tables["model_comparison"].to_string(index=False))

        print("\nPerson coverage:")
        print(tables["person_coverage"].to_string(index=False))

    except Exception as exc:
        write_json(out/"failure.json", dict(
            status="failed",
            error_type=type(exc).__name__,
            error=str(exc)))
        raise


if __name__ == "__main__":
    main()
