# patch_train_lit.py
from pathlib import Path

path = Path("train_lit.py")
source = path.read_text(encoding="utf-8")


def replace(old, new):
    global source
    if source.count(old) != 1:
        raise RuntimeError(f"Expected exactly one match:\n{old}")
    source = source.replace(old, new, 1)


replace(
    'ids = z["row_id"].reshape(-1)',
    'ids = (z["row_id"].reshape(-1) if "row_id" in z.files\n'
    '               else np.arange(len(z["Sub"].reshape(-1))))'
)

replace('kernel="rbf", epsilon=.1', 'kernel="rbf", epsilon=.05')
replace('            weights="uniform",',
        '            weights="distance",')

# Subject-balanced regression weights, normalized to mean one.
replace(
    '    estimator.fit(X, y)',
    '''    if model in ("SVR_ACDC", "OLS_FFT_RMS"):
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
        estimator.fit(X, y)'''
)

# Clip predictions for evaluation; retain optional raw predictions.
replace(
    'def predict_partition(estimator, data, model, idx):',
    'def predict_partition(estimator, data, model, idx, raw=False):'
)

replace(
    '    return prediction\n',
    '    return prediction if raw else np.clip(prediction, 85., 100.)\n'
)

replace(
    'prediction, fold, model, role):',
    'prediction, fold, model, role, raw_prediction):'
)

replace(
    '    y_hat = pred.reindex(original).to_numpy(dtype=float)',
    '''    y_hat = pred.reindex(original).to_numpy(dtype=float)
    require(len(raw_prediction) == len(valid_idx), "Raw length mismatch")
    raw = pd.Series(raw_prediction, index=valid_idx)
    y_raw = raw.reindex(original).to_numpy(dtype=float)
    np.testing.assert_array_equal(y_hat, np.clip(y_raw, 85., 100.))'''
)

replace('        y_hat=y_hat,', '        y_hat=y_hat,\n        y_raw=y_raw,')

# Outer predictions retain both raw and clipped values.
replace(
    '    train_pred = predict_partition(estimator, data, model, train)\n'
    '    test_pred = predict_partition(estimator, data, model, test)',
    '''    train_raw = predict_partition(estimator, data, model, train, raw=True)
    test_raw = predict_partition(estimator, data, model, test, raw=True)
    train_pred = np.clip(train_raw, 85., 100.)
    test_pred = np.clip(test_raw, 85., 100.)'''
)

replace(
    'test_pred, fold, model, "outer_test")',
    'test_pred, fold, model, "outer_test", test_raw)'
)

replace(
    'train_pred, fold, model, "outer_train")',
    'train_pred, fold, model, "outer_train", train_raw)'
)

# Verify raw model replay as well as clipped replay.
replace(
    '        np.testing.assert_array_equal(original, replay)',
    '''        np.testing.assert_array_equal(original, replay)
        np.testing.assert_array_equal(
            predict_partition(estimator, data, model, idx, raw=True),
            predict_partition(restored, data, model, idx, raw=True))'''
)

# Verify raw predictions in both train and test tables.
for function in ("verify_predictions", "verify_train_predictions"):
    start = source.index(f"def {function}(")
    end = source.index("\n", start)

    source = source[:end+1] + '''    require("y_raw" in predictions, "Missing raw predictions")
    valid = predictions["valid"].to_numpy(dtype=bool)
    raw = predictions["y_raw"].to_numpy(dtype=float)
    require(np.isfinite(raw[valid]).all(), "Nonfinite raw prediction")
    require(np.isnan(raw[~valid]).all(), "Invalid row has raw prediction")
    np.testing.assert_array_equal(
        predictions["y_hat"], np.clip(raw, 85., 100.))
''' + source[end+1:]

# Update manifest metadata.
replace('svr_epsilon=.1,', 'svr_epsilon=.05,')
replace('knn_weights="uniform",', 'knn_weights="distance",')
replace(
    'prediction_clipping=False,',
    '''prediction_clipping=True,
            prediction_bounds=[85., 100.],
            raw_predictions_retained=True,
            validation_uses_clipped_predictions=True,
            subject_balanced_models=["SVR_ACDC", "OLS_FFT_RMS"],
            sample_weight_definition="N/(S*n_subject)",
            scaler_subject_weighted=False,
            row_id_fallback="arange_if_missing",'''
)

# Validate syntax before modifying the original file.
compile(source, str(path), "exec")

backup = path.with_suffix(".py.bak")
if backup.exists():
    raise FileExistsError(f"Backup already exists: {backup}")

backup.write_bytes(path.read_bytes())
path.write_text(source, encoding="utf-8")

print(f"Patched: {path}")
print(f"Backup: {backup}")

# Run: python patch_train_lit.py
#
# Decisions:
# - Subject weights apply to SVR/OLS regression, not StandardScaler.
# - kNN uses inverse-distance weighting without subject weights.
# - Inner validation and outer metrics use clipped predictions.
# - Both prediction CSVs retain y_raw and clipped y_hat.
# - Invalid rows remain NaN in both prediction columns.
# - Frozen splits, common support and parameter grids are unchanged.
# - Exact replacement checks prevent silently patching another version.
# - Syntax is checked when the patcher runs; not execution-tested here.
