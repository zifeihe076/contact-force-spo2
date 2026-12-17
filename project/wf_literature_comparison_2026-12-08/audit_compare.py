# audit_compare.py
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

LOW, HIGH = 85., 100.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def load_reference(path):
    with np.load(path, allow_pickle=False) as z:
        subject = z["Sub"].reshape(-1)
        ids = z["row_id"].reshape(-1) if "row_id" in z else np.arange(len(subject))
        y = z["SpO2_mean"].reshape(-1).astype(float)

    d = pd.DataFrame(dict(row_id=ids, subject=subject, y=y))
    require(d["row_id"].is_unique, "Duplicate reference IDs")
    require(d.notna().all().all(), "Missing reference values")
    require(np.isfinite(y).all(), "Nonfinite reference labels")
    return d

def load_predictions(runs, controls):
    lit = read_csv(runs/"predictions.csv")
    ctrl = read_csv(controls/"predictions.csv")

    require({"seed", "split"} <= set(ctrl.columns),
            "Missing control seed/split columns")

    ctrl = ctrl[ctrl["split"].eq("test")].copy()
    if "y_hat_raw" in ctrl.columns:
        ctrl["y_raw"] = ctrl["y_hat_raw"]
    require(not ctrl.empty, "No control test predictions")
    require(ctrl["seed"].notna().all(), "Missing control seeds")

    if "role" in lit:
        lit = lit[lit["role"].eq("outer_test")].copy()

    lit["seed"] = "deterministic"
    lit["source"], ctrl["source"] = "literature", "control"
    require(not set(lit["model"]) & set(ctrl["model"]),
            "Overlapping model names")

    for d in (lit, ctrl):
        required = {"model", "seed", "row_id", "subject", "y", "y_hat"}
        require(required <= set(d.columns), "Missing prediction columns")
        if "y_raw" not in d:
            d["y_raw"] = np.nan

    return pd.concat([lit, ctrl], ignore_index=True)

def verify_predictions(d, reference):
    ref = reference.set_index("row_id")
    keys = ["model", "seed"]

    require(d[keys+["row_id"]].notna().all().all(), "Missing identities")
    require(not d.duplicated(keys+["row_id"]).any(), "Duplicate predictions")
    require(d["row_id"].isin(ref.index).all(), "Unknown prediction IDs")

    for identity, g in d.groupby(keys):
        require(set(g["row_id"]) == set(ref.index),
                f"Incomplete original row coverage: {identity}")

        expected = ref.loc[g["row_id"]]
        np.testing.assert_array_equal(g["subject"], expected["subject"])
        require(np.isfinite(g["y"]).all(), "Nonfinite prediction labels")
        np.testing.assert_array_equal(
            g["y"].to_numpy(dtype=np.float32),
            expected["y"].to_numpy(dtype=np.float32),
            err_msg="Label mismatch after float32 restoration")

    require(not np.isinf(d["y_hat"]).any(), "Infinite predictions")
    require(not np.isinf(d["y_raw"]).any(), "Infinite raw predictions")
    require(d.loc[d["y_hat"].isna(), "y_raw"].isna().all(),
            "Raw prediction exists for invalid row")

def common_support(d, reference):
    support = np.ones(len(reference), dtype=bool)
    ids = reference["row_id"].to_numpy()

    for _, g in d.groupby(["model", "seed"]):
        aligned = g.set_index("row_id").loc[ids]
        support &= np.isfinite(aligned["y_hat"].to_numpy())

    require(support.any(), "Empty common prediction support")
    require(set(reference.loc[support, "subject"]) ==
            set(reference["subject"]), "Common support loses a subject")

    coverage = reference.copy()
    coverage["common_valid"] = support

    matched = d[d["row_id"].isin(ids[support])].copy()

    for _, g in matched.groupby(["model", "seed"]):
        np.testing.assert_array_equal(
            np.sort(g["row_id"]), np.sort(ids[support]))

    return matched, coverage

def error_metrics(y, prediction):
    error = np.asarray(prediction, float)-np.asarray(y, float)
    require(len(error) > 0, "Empty metric support")
    require(np.isfinite(error).all(), "Nonfinite errors")

    bias = float(error.mean())
    mse = float(np.mean(error**2))
    centered_mse = float(np.mean((error-bias)**2))

    np.testing.assert_allclose(
        mse, centered_mse+bias**2, atol=1e-10, rtol=1e-10)

    return dict(
        n_rows=len(error),
        MAE=float(np.mean(np.abs(error))),
        RMSE=float(np.sqrt(mse)),
        bias=bias,
        centered_RMSE=float(np.sqrt(centered_mse)),
        MSE=mse,
        centered_MSE=centered_mse)

def clipping_metrics(g):
    raw = g["y_raw"].to_numpy(dtype=float)
    pred = g["y_hat"].to_numpy(dtype=float)
    available = np.isfinite(raw)

    result = dict(
        n_raw_available=int(available.sum()),
        raw_coverage=float(available.mean()),
        n_output_below=int(np.sum(pred < LOW)),
        n_output_above=int(np.sum(pred > HIGH)),
        n_output_at_lower=int(np.sum(pred == LOW)),
        n_output_at_upper=int(np.sum(pred == HIGH)),
        n_raw_below=np.nan, n_raw_above=np.nan,
        n_changed=np.nan, clipping_fraction=np.nan,
        clipping_replay_verified=False)

    if not available.all():
        return result

    clipped = np.clip(raw, LOW, HIGH)
    changed = raw != clipped
    verified = bool(np.allclose(pred, clipped, atol=1e-10, rtol=0.))

    result.update(
        n_raw_below=int(np.sum(raw < LOW)),
        n_raw_above=int(np.sum(raw > HIGH)),
        n_changed=int(changed.sum()),
        clipping_fraction=float(changed.mean()),
        clipping_replay_verified=verified)

    if g["source"].eq("literature").all():
        require(verified, "Literature clipping replay mismatch")

    raw_metrics = error_metrics(g["y"], raw)
    clipped_metrics = error_metrics(g["y"], clipped)

    for metric in ("MAE", "RMSE", "bias", "centered_RMSE"):
        result[f"raw_{metric}"] = raw_metrics[metric]
        result[f"clipped_{metric}"] = clipped_metrics[metric]

    for metric in ("MAE", "RMSE"):
        result[f"clipping_{metric}_gain"] = (
            raw_metrics[metric]-clipped_metrics[metric])

    return result

def summarize(d, keys):
    rows = []

    for identity, g in d.groupby(keys, sort=True):
        identity = identity if isinstance(identity, tuple) else (identity,)

        rows.append(dict(
            **dict(zip(keys, identity)),
            n_subjects=g["subject"].nunique(),
            **error_metrics(g["y"], g["y_hat"]),
            **clipping_metrics(g)))

    return pd.DataFrame(rows)


def seed_average(table, keys):
    numeric = [
        c for c in table.select_dtypes(include=np.number).columns
        if c not in keys+["seed"]]

    result = table.groupby(keys, as_index=False)[numeric].mean()
    counts = table.groupby(keys)["seed"].nunique().rename("n_seeds")

    return result.merge(counts.reset_index(), on=keys, validate="one_to_one")

def macro_metrics(person):
    metrics = ["MAE", "RMSE", "bias", "centered_RMSE",
               "MSE", "centered_MSE"]

    result = person.groupby(["model", "source"], as_index=False)[metrics].mean()

    counts = person.groupby(["model", "source"])["subject"].nunique()
    result = result.merge(
        counts.rename("n_subjects").reset_index(),
        on=["model", "source"], validate="one_to_one")

    result["RMSE_from_person_MSE"] = np.sqrt(result["MSE"])
    result["centered_RMSE_from_person_MSE"] = np.sqrt(result["centered_MSE"])

    return result

def audit(d, reference):
    verify_predictions(d, reference)
    matched, coverage = common_support(d, reference)

    keys = ["model", "source", "seed"]
    person_seed = summarize(matched, keys+["subject"])
    pooled_seed = summarize(matched, keys)

    person = seed_average(person_seed, ["model", "source", "subject"])
    pooled = seed_average(pooled_seed, ["model", "source"])

    native = d[np.isfinite(d["y_hat"])].copy()
    native_pooled = summarize(native, keys)

    return dict(
        row_coverage=coverage,
        matched_predictions=matched,
        person_seed_metrics=person_seed,
        seed_averaged_subject_metrics=person,
        macro_metrics=macro_metrics(person),
        pooled_seed_metrics=pooled_seed,
        pooled_metrics=pooled,
        native_support_pooled_metrics=native_pooled)

def main():
    parser = argparse.ArgumentParser()

    for name in ("runs", "controls", "npz", "out"):
        parser.add_argument("--"+name, type=Path, required=True)

    args = parser.parse_args()
    out = args.out.resolve()

    require(not out.exists() or not any(out.iterdir()),
            "Output directory must be fresh")
    out.mkdir(parents=True, exist_ok=True)

    inputs = dict(
        literature=args.runs/"predictions.csv",
        controls=args.controls/"predictions.csv",
        npz=args.npz,
        auditor=Path(__file__).resolve())

    hashes = {k: sha256(p) for k, p in inputs.items()}

    reference = load_reference(args.npz)
    d = load_predictions(args.runs, args.controls)
    tables = audit(d, reference)

    for name, table in tables.items():
        table.to_csv(out/f"{name}.csv", index=False)

    require(hashes == {k: sha256(p) for k, p in inputs.items()},
            "Inputs changed during audit")

    coverage = tables["row_coverage"]
    n_common = int(coverage["common_valid"].sum())

    summary = dict(
        status="pass",
        n_original_rows=len(reference),
        n_common_rows=n_common,
        common_fraction=n_common/len(reference),
        n_subjects=int(reference["subject"].nunique()),
        n_models=int(d["model"].nunique()),
        row_subject_label_parity_verified=True,
        matched_row_support_verified=True,
        label_comparison="exact_after_float32_cast",
        control_raw_column_priority=["y_hat_raw", "y_raw"],
        bias_definition="mean_prediction_minus_label",
        centered_RMSE_definition="RMSE_after_mean_error_removal",
        seed_aggregation="metric_mean_across_seeds",
        clipping_bounds=[LOW, HIGH],
        missing_raw_predictions_imputed=False,
        model_refitting_performed=False,
        inputs={k: dict(path=str(p.resolve()), sha256=hashes[k])
                for k, p in inputs.items()},
        outputs={p.name: sha256(p) for p in sorted(out.iterdir())})

    (out/"summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8")

    columns = ["model", "MAE", "RMSE", "bias", "centered_RMSE"]

    print(f"Matched support: {n_common}/{len(reference)}")
    print("\nPerson-macro metrics:")
    print(tables["macro_metrics"][columns].to_string(index=False))

    print("\nPooled metrics:")
    print(tables["pooled_metrics"][columns].to_string(index=False))


if __name__ == "__main__":
    main()
