# patch_train_lit_v2.py
from pathlib import Path

path = Path("train_lit.py")
source = path.read_text(encoding="utf-8")


def replace(old, new):
    global source
    if source.count(old) != 1:
        raise RuntimeError(f"Expected exactly one match:\n{old}")
    source = source.replace(old, new, 1)


# Add R-only linear and quadratic controls.
replace(
    'MODELS = ("SVR_ACDC", "kNN_FFT_RMS", "OLS_FFT_RMS")',
    '''MODELS = (
    "SVR_ACDC", "kNN_FFT_RMS", "OLS_FFT_RMS",
    "OLS_R_linear", "OLS_R_quadratic",
)'''
)

replace(
    '    "OLS_FFT_RMS": ["R_fft", "AC_RMS_ratio"],',
    '''    "OLS_FFT_RMS": ["R_fft", "AC_RMS_ratio"],
    "OLS_R_linear": ["R_fft"],
    "OLS_R_quadratic": ["R_fft", "R_fft_squared"],'''
)

replace(
    '            "OLS_FFT_RMS": lit,',
    '''            "OLS_FFT_RMS": lit,
            "OLS_R_linear": lit[:, :1],
            "OLS_R_quadratic": np.column_stack([
                lit[:, 0], np.square(lit[:, 0])]),'''
)

replace(
    '    if model == "OLS_FFT_RMS":',
    '    if model in ("OLS_FFT_RMS", "OLS_R_linear", "OLS_R_quadratic"):'
)

replace(
    '    elif model == "OLS_FFT_RMS":',
    '    elif model in ("OLS_FFT_RMS", "OLS_R_linear", "OLS_R_quadratic"):'
)

# Extend subject-balanced regression to both controls.
replace(
    '    if model in ("SVR_ACDC", "OLS_FFT_RMS"):',
    '''    if model in (
        "SVR_ACDC", "OLS_FFT_RMS",
        "OLS_R_linear", "OLS_R_quadratic"
    ):'''
)

# Exactly three disjoint inner validation subject groups,
# jointly covering every outer-training subject.
replace(
    '        require(len(inner) > 0, "Missing frozen inner folds")',
    '''        require(len(inner) == 3, "Expected three inner folds")
        val_subjects = [
            set(subject[p["val"]]) for p in inner]
        for a, b in itertools.combinations(val_subjects, 2):
            require(not a & b, "Overlapping inner validation subjects")
        require(set.union(*val_subjects) == set(subject[tr]),
                "Incomplete inner validation subject coverage")
        np.testing.assert_array_equal(
            np.sort(np.concatenate([p["val"] for p in inner])),
            np.sort(tr))'''
)

# Weight inner-fold macro metrics by validation-person counts.
replace(
    '    table = pd.DataFrame(diagnostics)',
    '''    table = pd.DataFrame(diagnostics)
    weights = table["n_val_subjects"].to_numpy(dtype=float)
    require(len(weights) == 3, "Expected three validation folds")
    require(np.all(weights > 0.), "Empty validation subject group")
    require(weights.sum() == len(np.unique(
        data["subject"][fold["train"]])),
        "Validation subject count mismatch")
    mae = float(np.average(table["val_MAE"], weights=weights))
    rmse = float(np.average(table["val_RMSE"], weights=weights))'''
)

replace(
    '        val_MAE=float(table["val_MAE"].mean()),\n'
    '        val_RMSE=float(table["val_RMSE"].mean()),\n'
    '        val_score=float(table["val_score"].mean()),',
    '''        val_MAE=mae,
        val_RMSE=rmse,
        val_score=mae+rmse,
        n_val_subjects_total=int(weights.sum()),'''
)

# Update manifest metadata.
replace(
    'inner_aggregation="equal_inner_fold_mean",',
    '''inner_aggregation="validation_person_count_weighted",
            three_inner_folds_verified=True,
            inner_validation_subject_disjointness_verified=True,
            inner_validation_row_coverage_verified=True,
            R_only_control_source="R_fft",
            R_only_control_degrees=[1, 2],'''
)

replace(
    'subject_balanced_models=["SVR_ACDC", "OLS_FFT_RMS"],',
    '''subject_balanced_models=[
                "SVR_ACDC", "OLS_FFT_RMS",
                "OLS_R_linear", "OLS_R_quadratic"],'''
)

# Validate syntax before writing.
compile(source, str(path), "exec")

backup = path.with_suffix(".py.v2.bak")
if backup.exists():
    raise FileExistsError(backup)

backup.write_bytes(path.read_bytes())
path.write_text(source, encoding="utf-8")

print(f"Patched: {path}")
print(f"Backup: {backup}")
