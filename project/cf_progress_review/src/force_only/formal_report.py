# formal_report.py
import argparse
import json
from contextlib import contextmanager
from pathlib import Path


import pandas as pd
import force_report as fr


MODELS = (
    "branch_full", "force_mlp", "branch_no_force",
    "constant_mean", "constant_median"
)


LABELS = {
    **{m: fr.LABELS[m] for m in MODELS},
    "force_mlp": "Force only (MLP)"
}


COMPARISONS = tuple((m, "branch_full") for m in MODELS[1:])

SCORE_TABLES = (
    "predictions", "train_predictions",
    "subject_metrics", "train_subject_metrics",
    "macro_metrics", "seed_averaged_subject_metrics",
    "seed_averaged_macro_metrics",
    "train_test_gaps", "seed_averaged_train_test_gaps",
    "macro_train_test_gaps",
    "force_bin_samples", "force_bin_metrics",
    "subject_force_drift", "seed_averaged_force_bin_metrics",
    "seed_averaged_subject_force_drift", "macro_force_drift",
    "macro_force_bin_profiles",
    "selected_params", "run_provenance"
)


PASSTHROUGH_TABLES = ("fold_force_bins",)

def parse_args():
    p = argparse.ArgumentParser()


    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)


    return p.parse_args()

@contextmanager
def patched_report():
    original = fr.MODELS, fr.LABELS, fr.COMPARISONS


    try:
        fr.MODELS = MODELS
        fr.LABELS = LABELS.copy()
        fr.COMPARISONS = COMPARISONS


        yield


    finally:
        fr.MODELS, fr.LABELS, fr.COMPARISONS = original

def read_table(source, name):
    path = source / f"{name}.csv"
    frame = pd.read_csv(path, float_precision="round_trip")


    if frame.empty:
        raise ValueError(f"Empty source table: {name}")


    return frame




def filter_models(frame, name):
    if "model" not in frame:
        raise ValueError(f"Missing model column: {name}")


    unknown = set(frame["model"]) - set(fr.MODELS)


    if unknown:
        raise ValueError(f"Unexpected source models: {unknown}")


    return frame.loc[frame["model"].isin(MODELS)].copy()

def load_reports(source):
    reports = {}


    for name in SCORE_TABLES:
        original = read_table(source, name)
        reports[name] = filter_models(original, name)


        if reports[name].empty:
            raise ValueError(f"No retained rows: {name}")


    for name in PASSTHROUGH_TABLES:
        reports[name] = read_table(source, name)


    return reports

def validate_coverage(reports):
    persons = reports["subject_metrics"]
    averaged = reports["seed_averaged_subject_metrics"]


    for dataset, g in persons.groupby("dataset"):
        expected = {
            (model, seed)
            for model in MODELS
            for seed in fr.SEEDS
        }


        actual = set(zip(g["model"], g["seed"]))


        if actual != expected:
            raise ValueError(f"Incomplete model/seed coverage: {dataset}")


        keys = ["model", "seed", "Fold", "subject"]


        if g.duplicated(keys).any():
            raise ValueError("Duplicate person metrics.")

    for dataset, g in averaged.groupby("dataset"):
        if set(g["model"]) != set(MODELS):
            raise ValueError(f"Incomplete averaged models: {dataset}")


        if not g["n_seeds"].eq(len(fr.SEEDS)).all():
            raise ValueError("Incomplete seed averaging.")


        reference = None


        for model in MODELS:
            h = g.loc[g["model"].eq(model)]
            h = h.sort_values(["Fold", "subject"])


            keys = ["Fold", "subject", "n_samples"]
            identity = h[keys].reset_index(drop=True)


            if reference is None:
                reference = identity
            else:
                pd.testing.assert_frame_equal(reference, identity)

def validate_preserved_scores(source, reports):
    for name in SCORE_TABLES:
        original = read_table(source, name)


        expected = original.loc[
            original["model"].isin(MODELS)
        ].reset_index(drop=True)


        actual = reports[name].reset_index(drop=True)


        pd.testing.assert_frame_equal(
            actual, expected,
            check_exact=True,
            check_dtype=True
        )


    for name in PASSTHROUGH_TABLES:
        pd.testing.assert_frame_equal(
            reports[name], read_table(source, name),
            check_exact=True
        )

def recompute_pairs(reports):
    specifications = (
        ("seed_averaged_subject_metrics",
         ("MAE", "RMSE"),
         "paired_subject_gains", "paired_intervals"),


        ("seed_averaged_train_test_gaps",
         fr.GAP_METRICS,
         "paired_gap_gains", "paired_gap_intervals"),


        ("seed_averaged_subject_force_drift",
         fr.DRIFT_METRICS,
         "paired_drift_gains", "paired_drift_intervals")
    )


    for source, metrics, gain_name, interval_name in specifications:
        gains = fr.paired_gains(reports[source], metrics)


        reports[gain_name] = gains
        reports[interval_name] = fr.paired_intervals(gains)

def validate_comparisons(reports):
    names = (
        "paired_intervals",
        "paired_gap_intervals",
        "paired_drift_intervals"
    )


    for name in names:
        frame = reports[name]


        for _, g in frame.groupby(["dataset", "metric"]):
            actual = set(zip(g["baseline"], g["candidate"]))


            if actual != set(COMPARISONS):
                raise ValueError(f"Incomplete comparisons: {name}")


            if len(g) != len(COMPARISONS):
                raise ValueError(f"Duplicate comparisons: {name}")


        if not frame["candidate"].eq("branch_full").all():
            raise ValueError("Expected full model as candidate.")

def add_labels(reports):
    for frame in reports.values():
        for key in ("model", "baseline", "candidate"):
            if key not in frame:
                continue


            labels = frame[key].map(LABELS)


            if labels.isna().any():
                raise ValueError(f"Unknown model label: {key}")


            frame[f"{key}_label"] = labels

def save_tables(reports, out):
    for name, frame in reports.items():
        for key in ("model", "baseline", "candidate"):
            if key in frame:
                if frame[key].eq("branch_force_only").any():
                    raise ValueError(f"Excluded model retained: {name}")


        frame.to_csv(out / f"{name}.csv", index=False)

def save_settings(args):
    source_path = args.source / "report_settings.json"
    original = json.loads(source_path.read_text(encoding="utf-8"))


    settings = {
        **original,
        "source_report": str(args.source.resolve()),
        "report_type": "formal_five_model_comparison",
        "models": list(MODELS),
        "model_labels": LABELS,
        "excluded_models": ["branch_force_only"],
        "comparisons": [list(pair) for pair in COMPARISONS],
        "comparison_candidate": "branch_full",
        "gain_definition": "baseline_minus_candidate",
        "original_scores_preserved": True,
        "paired_intervals_recomputed": True,
        "source_validation_repeated": False,
        "model_retraining": False,
        "prediction_recomputed": False,
        "hyperparameter_retuning": False
    }

    settings.update({
        "test_based_selection": False,
        "force_bins_recomputed_from_training": False,
        "force_drift_scores_recomputed": False,
        "plotting_module": "force_report",
        "model_exclusion_scope": "report_presentation",
        "source_report_settings": original
    })


    (args.out / "report_settings.json").write_text(
        json.dumps(settings, indent=2),
        encoding="utf-8"
    )

def print_summary(reports):
    macro = reports["seed_averaged_macro_metrics"]


    columns = [
        "dataset", "model_label", "n_subjects",
        "MAE_mean", "MAE_SD", "RMSE_mean", "RMSE_SD"
    ]


    print("\nFormal model comparison:")
    print(macro[columns].round(4).to_string(index=False))


    intervals = reports["paired_intervals"]


    columns = [
        "dataset", "baseline_label", "candidate_label",
        "metric", "mean_gain", "ci_lower", "ci_upper"
    ]


    print("\nFull model versus controls:")
    print(intervals[columns].round(4).to_string(index=False))

def main():
    args = parse_args()


    reports = load_reports(args.source)


    validate_coverage(reports)
    validate_preserved_scores(args.source, reports)


    with patched_report():
        recompute_pairs(reports)
        validate_comparisons(reports)
        add_labels(reports)


        args.out.mkdir(parents=True, exist_ok=False)


        save_tables(reports, args.out)
        save_settings(args)


        fr.make_plots(reports, args.out)


    print_summary(reports)
    print(f"\nSaved to: {args.out.resolve()}")

if __name__ == "__main__":
    main()

# Implementation notes:
# - Reads completed force_report CSVs exclusively.
# - Preserves retained numerical scores exactly in memory.
# - Keeps all three seeds and existing subject-level metrics.
# - Recomputes paired gains and person-bootstrap confidence intervals.
# - Reuses all eight force_report plotting functions.
# - Restores original force_report globals after execution.
# - Excludes the old force-only architecture from formal tables/plots.
# - Does not modify the original report.
# - No training, inference, rebinning or hyperparameter selection.
# - Assumes the source report has already passed row/split validation.
# - Smaller generalization gaps do not necessarily imply better models.
# - Code has not been execution-tested.
