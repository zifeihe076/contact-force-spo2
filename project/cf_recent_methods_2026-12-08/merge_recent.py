# merge_recent.py
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import compare_lit as cl
import audit_cf as ac

MODELS = ("FCN", "DCT", "GPR_2023")
SEEDS = {2026, 2027, 2028}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")

def load_predictions(path, source, model=None):
    d = read_csv(path/"predictions.csv")

    if "split" in d:
        d = d[d["split"].eq("test")].copy()
    if "role" in d:
        d = d[d["role"].eq("outer_test")].copy()

    require(not d.empty, f"Empty test predictions: {path}")

    if "seed" not in d:
        require(model == "GPR_2023", "Missing prediction seeds")
        d["seed"] = "deterministic"

    if "y_hat_raw" in d:
        d["y_raw"] = d["y_hat_raw"]
    elif "y_raw" not in d:
        d["y_raw"] = np.nan

    d["raw_rejected"] = False
    d["raw_rejected_value"] = np.nan

    if source == "control":
        raw = d["y_raw"].to_numpy(dtype=float)
        pred = d["y_hat"].to_numpy(dtype=float)
        rejected = np.isfinite(raw) & (
            np.clip(raw, ac.LOW, ac.HIGH) != pred)

        d.loc[rejected, "raw_rejected"] = True
        d.loc[rejected, "raw_rejected_value"] = raw[rejected]
        d.loc[rejected, "y_raw"] = np.nan

    d["source"] = source
    require(d["seed"].notna().all(), "Missing seed values")
    return d

def load_recent(path, model):
    d = load_predictions(path, "literature", model)
    require(d["model"].eq(model).all(), f"Unexpected model: {path}")

    if model in ("FCN", "DCT"):
        require(set(d["seed"]) == SEEDS, f"Seed mismatch: {model}")
    else:
        require(d["seed"].nunique() == 1, "Expected one GPR fit per fold")

    return d


def merge_predictions(fcn, dct, gpr, controls):
    recent = pd.concat([
        load_recent(fcn, "FCN"),
        load_recent(dct, "DCT"),
        load_recent(gpr, "GPR_2023")], ignore_index=True)

    ctrl = load_predictions(controls, "control")
    require(not set(recent["model"]) & set(ctrl["model"]),
            "Overlapping model names")
    require(cl.BASELINE in set(ctrl["model"]), "Missing Full baseline")

    return pd.concat([recent, ctrl], ignore_index=True)

def load_saved_metrics(path, model=None):
    candidates = [
        path/"seed_averaged_subject_metrics.csv",
        path/"test_person_metrics.csv"]

    file = next((p for p in candidates if p.is_file()), None)
    require(file is not None, f"Missing person metrics: {path}")
    d = read_csv(file)

    if "split" in d:
        d = d[d["split"].eq("test")].copy()

    if model is not None:
        require(d["model"].eq(model).all(), "Unexpected metric model")

    require(not d.duplicated(["model", "subject"]).any(),
            "Duplicate seed-averaged person metrics")

    return d[["model", "subject", "MAE", "RMSE"]], file

def merge_saved_metrics(paths):
    tables, inputs = [], {}

    for model, path in paths.items():
        d, file = load_saved_metrics(
            path, None if model == "controls" else model)
        d["source"] = "control" if model == "controls" else "literature"
        tables.append(d)
        inputs[f"{model}_metrics"] = file

    d = pd.concat(tables, ignore_index=True)
    require(not d.duplicated(["model", "subject"]).any(),
            "Duplicate merged person metrics")

    return d, inputs

def verify_saved_metrics(saved, audited):
    keys = ["model", "subject"]
    a = saved.set_index(keys).sort_index()
    b = audited.set_index(keys).sort_index()

    pd.testing.assert_index_equal(a.index, b.index)
    np.testing.assert_allclose(
        a[["MAE", "RMSE"]], b[["MAE", "RMSE"]],
        atol=1e-5, rtol=0.)


def verify_subject_support(person, reference):
    subjects = sorted(reference["subject"].unique().tolist())

    for model, g in person.groupby("model"):
        require(set(g["subject"]) == set(subjects),
                f"Subject support mismatch: {model}")
        require(g["subject"].is_unique, "Duplicate person metrics")

    require(np.isfinite(person[["MAE", "RMSE"]]).all().all(),
            "Nonfinite person metrics")

    return subjects

def compare(person, subjects, out):
    macro = cl.macro_metrics(person)
    bootstrap, gains = cl.paired_bootstrap(person, subjects)

    macro.to_csv(out/"model_comparison.csv", index=False)
    bootstrap.to_csv(out/"paired_bootstrap.csv", index=False)
    gains.to_csv(out/"paired_person_gains.csv", index=False)

    cl.MODEL_LABELS.update({
        "FCN": "FCN",
        "DCT": "DCT",
        "GPR_2023": "GPR (2023)",
    })

    cl.plot_metrics(macro, out)
    cl.plot_bootstrap(bootstrap, out)

    return macro

def main():
    parser = argparse.ArgumentParser()

    for name in ("fcn", "dct", "gpr", "controls", "npz", "out"):
        parser.add_argument("--"+name, type=Path, required=True)

    args = parser.parse_args()
    out = args.out.resolve()
    require(not out.exists() or not any(out.iterdir()), "Output must be fresh")
    out.mkdir(parents=True, exist_ok=True)

    paths = dict(FCN=args.fcn, DCT=args.dct,
                 GPR_2023=args.gpr, controls=args.controls)

    saved, metric_inputs = merge_saved_metrics(paths)
    inputs = dict(
        npz=args.npz, merger=Path(__file__),
        comparator=Path(cl.__file__), auditor=Path(ac.__file__),
        **metric_inputs)

    inputs.update({f"{k}_predictions": p/"predictions.csv"
                   for k, p in paths.items()})
    hashes = {k: sha256(p) for k, p in inputs.items()}

    reference = ac.load_reference(args.npz)
    require(len(reference) == 1620, "Expected 1620 CF rows")
    require(reference["subject"].nunique() == 9, "Expected nine subjects")
    require((ac.LOW, ac.HIGH) == (90., 100.), "Incorrect CF bounds")

    predictions = merge_predictions(
        args.fcn, args.dct, args.gpr, args.controls)

    rejected = predictions.loc[predictions["raw_rejected"]].copy()
    rejected.to_csv(out/"rejected_control_raw.csv", index=False)

    print(f"Rejected control raw predictions: {len(rejected)}", flush=True)

    tables = ac.audit(predictions, reference)
    coverage = tables["row_coverage"]
    person = tables["seed_averaged_subject_metrics"]
    subjects = verify_subject_support(person, reference)

    complete = bool(coverage["common_valid"].all())

    if complete:
        verify_saved_metrics(saved, person)

    predictions.to_csv(out/"predictions.csv", index=False)
    saved.to_csv(out/"original_person_metrics.csv", index=False)

    for name, table in tables.items():
        table.to_csv(out/f"{name}.csv", index=False)

    macro = compare(person, subjects, out)

    require(hashes == {k: sha256(p) for k, p in inputs.items()},
            "Inputs changed during merge")

    seed_counts = predictions.groupby("model")["seed"].nunique()

    summary = dict(
        status="pass", dataset="cf",
        n_rows=len(reference), n_subjects=len(subjects),
        n_models=int(predictions["model"].nunique()),
        n_common_rows=int(coverage["common_valid"].sum()),
        complete_common_support=complete,
        seeds_preserved=True,
        seeds_per_model={k: int(v) for k, v in seed_counts.items()},
        row_subject_label_parity_verified=True,
        matched_row_support_verified=True,
        saved_metric_parity_verified=complete,
        n_rejected_control_raw=len(rejected),
        control_raw_rejection_rule="clip_raw_not_equal_to_saved_y_hat",
        saved_outputs_modified=False,
        clipping_bounds=[90., 100.],
        seed_aggregation="metric_mean_across_seeds",
        person_aggregation="equal_subject_mean",
        baseline=cl.BASELINE,
        bootstrap_repeats=cl.N_BOOT,
        bootstrap_seed=cl.SEED,
        bootstrap_unit="subject",
        stored_gain="Full_error_minus_comparator_error",
        plotted_gain="comparator_error_minus_Full_error",
        positive_plotted_gain="Full_better",
        model_refitting_performed=False,
        inputs={k: dict(path=str(p.resolve()), sha256=hashes[k])
                for k, p in inputs.items()},
        outputs={str(p.relative_to(out)): sha256(p)
                 for p in sorted(out.rglob("*")) if p.is_file()})

    (out/"summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8")

    print(f"Matched rows: {summary['n_common_rows']}/1620")
    print(macro[["model", "MAE", "RMSE"]].to_string(index=False))


if __name__ == "__main__":
    main()
