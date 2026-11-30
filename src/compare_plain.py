# compare_plain.py
import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from repro_common import configure_imports

SEEDS = (2026, 2027, 2028)
TRAINED = ("branch_full", "plain_mlp", "branch_no_force", "force_mlp")
MODELS = TRAINED + ("constant_mean", "constant_median")
LABELS = dict(zip(MODELS, (
    "Full", "Plain MLP", "No force", "Force only (MLP)",
    "Mean constant", "Median constant"
)))
COMPARISONS = tuple((m, "branch_full") for m in MODELS[1:])
TABLES = ("predictions", "train_predictions", "selected_params")
SPLIT_KEYS = ["Fold", "inner_fold", "role", "subject", "row_id"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    df = pd.read_csv(path, float_precision="round_trip")
    require(not df.empty, f"Empty table: {path}")
    return df


def load_inputs(args):
    tables = {}
    for name in (*TABLES, "run_provenance"):
        df = read(args.baseline / f"{name}.csv")
        tables[name] = df.loc[df.dataset.eq("cf") &
                              df.model.isin(set(TRAINED)-{"plain_mlp"})].copy()
    assignments, provenance = [], []
    for seed in SEEDS:
        folder = args.plain / f"seed_{seed}"
        for name in (*TABLES, "fold_assignments"):
            df = read(folder / f"{name}.csv")
            require(df.seed.eq(seed).all() and df.dataset.eq("cf").all()
                    and df.model.eq("plain_mlp").all(), "Plain metadata mismatch")
            if name == "fold_assignments":
                assignments.append(df)
            else:
                tables[name] = pd.concat([tables[name], df], ignore_index=True)
        selected = read(folder / "selected_params.csv")
        hashes = set()
        for _, row in selected.iterrows():
            ckpt = torch.load(args.plain / row.model_path,
                              map_location="cpu", weights_only=True)
            require(ckpt["metadata"]["seed"] == seed, "Checkpoint seed")
            require(ckpt["metadata"]["Fold"] == row.Fold, "Checkpoint fold")
            require(ckpt["params"] == json.loads(row.params), "Checkpoint params")
            require(ckpt["refit_epochs"] == row.refit_epochs, "Checkpoint epochs")
            require(ckpt["optimizer_steps"] == row.optimizer_steps, "Checkpoint steps")
            require(ckpt["n_parameters"] == 13553, "Parameter count")
            hashes.add(ckpt["npz_sha256"])
        require(len(hashes) == 1, "Plain NPZ hash mismatch")
        provenance.append(dict(dataset="cf", model="plain_mlp", seed=seed,
                               source_run=str(folder.resolve()),
                               npz_sha256=hashes.pop(), trainer_sha256=None))
    tables["run_provenance"] = pd.concat(
        [tables["run_provenance"], pd.DataFrame(provenance)], ignore_index=True)
    return tables, pd.concat(assignments, ignore_index=True)


def validate(fr, tables, assignments, source):
    expected = {(m, s) for m in TRAINED for s in SEEDS}
    for name, df in tables.items():
        require(set(zip(df.model, df.seed)) == expected, f"Coverage: {name}")
    provenance = tables["run_provenance"]
    require(not provenance.duplicated(["model", "seed"]).any(), "Duplicate run")
    require(provenance.npz_sha256.notna().all()
            and provenance.npz_sha256.nunique() == 1, "NPZ hash mismatch")
    reference = read(source)
    fr.validate_splits(reference)
    canonical = fr.canonical(reference, SPLIT_KEYS)[SPLIT_KEYS]
    for seed in SEEDS:
        df = assignments.loc[assignments.seed.eq(seed)]
        fr.validate_splits(df)
        pd.testing.assert_frame_equal(
            canonical, fr.canonical(df, SPLIT_KEYS)[SPLIT_KEYS], check_dtype=False)
    for name, role in (("predictions", "outer_test"),
                       ("train_predictions", "outer_train")):
        df = tables[name]
        ref = df.loc[df.model.eq("branch_full") & df.seed.eq(2026)]
        for (model, seed), g in df.groupby(["model", "seed"]):
            fr.validate_coverage(g, reference, role)
            # Concatenation introduces NaN R values for ForceMLP.
            h = g.drop(columns=["R"], errors="ignore") if model == "force_mlp" else g
            fr.validate_matched(ref, h)
            require(g.y_hat.between(90., 100.).all(), "Native bounds")
    selected = tables["selected_params"]
    fr.validate_selections(selected)
    for _, g in selected.groupby(["model", "seed"]):
        require(set(g.Fold) == set(reference.Fold), "Selected fold coverage")
    plain = selected.loc[selected.model.eq("plain_mlp")]
    e = plain.refit_epochs.to_numpy()
    require(plain.selection_seed.eq(2026).all(), "Selection seed")
    require(plain.n_parameters.eq(13553).all(), "Parameter count")
    require(((e >= 31) & (e <= 240) & (e == np.floor(e))).all(), "Epoch bounds")
    np.testing.assert_array_equal(plain.optimizer_steps, 30 + 2*(e-30))


@contextmanager
def patched_report(fr):
    original = fr.MODELS, fr.LABELS, fr.COMPARISONS
    try:
        fr.MODELS, fr.LABELS, fr.COMPARISONS = MODELS, LABELS.copy(), COMPARISONS
        yield
    finally:
        fr.MODELS, fr.LABELS, fr.COMPARISONS = original


def main():
    p = argparse.ArgumentParser()
    for key in ("baseline", "plain", "out"):
        p.add_argument(f"--{key}", required=True, type=Path)
    args = p.parse_args()
    configure_imports()
    import force_report as fr
    torch.set_num_threads(1)
    source = args.baseline.parent / "runs/cf/full/seed_2026/fold_assignments.csv"
    tables, assignments = load_inputs(args)
    validate(fr, tables, assignments, source)
    args.out.mkdir(parents=True, exist_ok=False)
    with patched_report(fr):
        reports = fr.build_reports(tables)
        require(set(reports["seed_averaged_macro_metrics"].model) == set(MODELS),
                "Incomplete report models")
        reports["plain_fold_assignments"] = assignments
        reports["reference_fold_assignments"] = read(source)
        for name, df in reports.items():
            for key in ("model", "baseline", "candidate"):
                if key in df:
                    df[f"{key}_label"] = df[key].map(LABELS)
            df.to_csv(args.out / f"{name}.csv", index=False, float_format="%.17g")
        fr.make_plots(reports, args.out)
    settings = dict(dataset="cf", models=MODELS, labels=LABELS, seeds=SEEDS,
                    comparisons=COMPARISONS, reference_splits=str(source.resolve()),
                    plain_inner_splits_verified=True, matched_outer_splits=True,
                    baseline_inner_splits_reverified=False, constants_recomputed=True,
                    seed_aggregation="mean_person_metrics", macro_aggregation="equal_person",
                    bootstrap_unit="paired_person", gain="baseline_minus_full",
                    model_retraining=False, test_selection=False)
    (args.out / "report_settings.json").write_text(json.dumps(settings, indent=2))
    print(reports["seed_averaged_macro_metrics"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()

# Baseline constants are removed and rebuilt from training labels.
# Plain inner/outer splits must exactly match the specified full source.
# Baseline outer rows are checked; other baseline inner splits are not reverified.
# Bootstrap, gaps, drift and plots reuse force_report unchanged.
# No training or prediction recomputation. Not execution-tested.
