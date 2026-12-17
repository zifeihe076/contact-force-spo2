# Chrome-authored training parity audit.
import argparse
import hashlib
import json
import re
from pathlib import Path
import pandas as pd
SEEDS = (2026, 2027, 2028)
MODELS = ("branch_full", "branch_r_only", "branch_no_force")
SPLIT_COLS = ["Fold", "test_subject", "inner_fold", "role", "row_id", "subject"]
ROLES = ("outer_train", "outer_test", "inner_train", "inner_val")

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)

def run_path(args, model, seed):
    if model == "branch_r_only":
        return args.r_only / "runs" / f"seed_{seed}"
    mode = "full" if model == "branch_full" else "ppg"
    return args.controls / "runs" / "wf" / mode / f"seed_{seed}"

def load_settings(path):
    settings = json.loads(path.read_text(encoding="utf-8"))
    require("grid" in settings, f"Missing grid: {path}")
    require("npz_sha256" in settings, f"Missing NPZ hash: {path}")
    require(isinstance(settings["grid"], list), f"Invalid grid: {path}")
    require(bool(settings["grid"]), f"Empty grid: {path}")
    digest = settings["npz_sha256"]
    require(isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", digest),
            f"Invalid NPZ hash: {path}")
    return settings["grid"], digest.lower()

def load_assignments(path):
    df = pd.read_csv(path, float_precision="round_trip")
    require(set(SPLIT_COLS).issubset(df.columns), f"Missing columns: {path}")
    df = df[SPLIT_COLS].copy()
    require(not df.empty, f"Empty assignments: {path}")
    require(not df.isna().any().any(), f"Missing split values: {path}")
    require(not df.duplicated().any(), f"Duplicate assignments: {path}")
    require(df.role.isin(ROLES).all(), f"Unexpected split role: {path}")
    for key in ("Fold", "inner_fold", "row_id", "subject", "test_subject"):
        values = pd.to_numeric(df[key], errors="raise")
        require(values.mod(1).eq(0).all(), f"Noninteger {key}: {path}")
        df[key] = values.astype("int64")
    require(df.row_id.ge(0).all(), f"Negative row IDs: {path}")
    require(set(df.Fold) == set(range(1, 28)), f"Invalid fold coverage: {path}")
    require(df.subject.nunique() == 27, f"Expected 27 subjects: {path}")
    return df.sort_values(SPLIT_COLS).reset_index(drop=True)

def validate_assignments(df):
    outer = df.loc[df.role.isin(["outer_train", "outer_test"])]
    inner = df.loc[df.role.isin(["inner_train", "inner_val"])]
    require(outer.inner_fold.eq(0).all(), "Invalid outer inner_fold")
    require(inner.inner_fold.isin([1, 2, 3]).all(), "Invalid inner fold")
    require(df.groupby("row_id").subject.nunique().eq(1).all(),
            "Inconsistent row-to-subject mapping")
    all_ids = set(df.row_id)
    test_ids = []
    for fold, g in df.groupby("Fold"):
        require(g.test_subject.nunique() == 1, "Ambiguous held-out subject")
        held = g.test_subject.iloc[0]
        tr = g.loc[g.role.eq("outer_train")]
        te = g.loc[g.role.eq("outer_test")]
        require(not tr.empty and not te.empty, f"Empty outer fold: {fold}")
        require(not tr.row_id.duplicated().any(), "Duplicate outer train IDs")
        require(not te.row_id.duplicated().any(), "Duplicate outer test IDs")
        train, test = set(tr.row_id), set(te.row_id)
        require(not train & test, f"Outer row leakage: {fold}")
        require(train | test == all_ids, f"Incomplete outer fold: {fold}")
        require(te.subject.eq(held).all(), f"Incorrect test subject: {fold}")
        require(tr.subject.ne(held).all(), f"Outer subject leakage: {fold}")
        test_ids.extend(te.row_id.tolist())
        inner_g = g.loc[g.role.isin(["inner_train", "inner_val"])]
        require(set(inner_g.inner_fold) == {1, 2, 3}, "Missing inner folds")
        val_ids = []
        for k, h in inner_g.groupby("inner_fold"):
            a = h.loc[h.role.eq("inner_train")]
            b = h.loc[h.role.eq("inner_val")]
            require(not a.empty and not b.empty, "Empty inner partition")
            require(not a.row_id.duplicated().any(), "Duplicate inner train IDs")
            require(not b.row_id.duplicated().any(), "Duplicate inner val IDs")
            ai, bi = set(a.row_id), set(b.row_id)
            require(not ai & bi, f"Inner row leakage: {fold}/{k}")
            require(ai | bi == train, f"Inner coverage mismatch: {fold}/{k}")
            require(not set(a.subject) & set(b.subject), "Inner subject leakage")
            require(h.subject.ne(held).all(), "Outer test subject in inner split")
            val_ids.extend(b.row_id.tolist())
        require(len(val_ids) == len(train) and set(val_ids) == train,
                f"Incomplete or repeated inner validation coverage: {fold}")
    require(len(test_ids) == len(all_ids) and set(test_ids) == all_ids,
            "Incomplete or repeated outer test coverage")
    return dict(n_assignments=len(df), n_rows=len(all_ids),
                n_subjects=int(df.subject.nunique()), n_outer_folds=int(df.Fold.nunique()),
                n_outer_train=len(df.loc[df.role.eq("outer_train")]),
                n_outer_test=len(df.loc[df.role.eq("outer_test")]),
                n_inner_train=len(df.loc[df.role.eq("inner_train")]),
                n_inner_val=len(df.loc[df.role.eq("inner_val")]))

def compare_assignments(reference, candidate):
    pd.testing.assert_frame_equal(reference, candidate, check_dtype=True, check_exact=True)

def audit_runs(args):
    reference_grid = reference_hash = reference_splits = None
    records, inputs = [], {}
    for seed in SEEDS:
        for model in MODELS:
            root = run_path(args, model, seed)
            settings_path = root / "settings.json"
            splits_path = root / "fold_assignments.csv"
            run_id = f"{model}/seed_{seed}"
            inputs[run_id] = {
                "settings": {"path": str(settings_path.resolve()), "sha256": sha256(settings_path)},
                "fold_assignments": {"path": str(splits_path.resolve()), "sha256": sha256(splits_path)}}
            grid, npz_hash = load_settings(settings_path)
            splits = load_assignments(splits_path)
            counts = validate_assignments(splits)
            grid_json = canonical_json(grid)
            if reference_grid is None:
                reference_grid = grid_json
                reference_hash = npz_hash
                reference_splits = splits.copy()
            require(grid_json == reference_grid, f"Grid mismatch: {run_id}")
            require(npz_hash == reference_hash, f"NPZ hash mismatch: {run_id}")
            try:
                compare_assignments(reference_splits, splits)
            except AssertionError as exc:
                raise ValueError(f"Split mismatch: {run_id}\n{exc}") from exc
            records.append(dict(model=model, seed=seed, grid_match=True,
                npz_hash_match=True, fold_assignments_match=True, split_integrity_verified=True,
                n_grid_candidates=len(grid), grid_sha256=hashlib.sha256(grid_json.encode()).hexdigest(),
                npz_sha256=npz_hash, **counts))
            print(f"PASS: {run_id}", flush=True)
    audit = pd.DataFrame(records)
    require(len(audit) == 9, "Expected nine audited runs")
    require(not audit.duplicated(["model", "seed"]).any(), "Duplicate runs")
    return audit, inputs, reference_splits, json.loads(reference_grid)

def verify_inputs(inputs):
    for run_id, files in inputs.items():
        for name, entry in files.items():
            require(sha256(entry["path"]) == entry["sha256"], f"Input changed: {run_id}/{name}")

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser()
    for key in ("r-only", "controls", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    require(not args.out.exists(), "Output directory must be fresh")
    audit, inputs, splits, grid = audit_runs(args)
    verify_inputs(inputs)
    args.out.mkdir(parents=True, exist_ok=False)
    audit.to_csv(args.out / "parity_audit.csv", index=False)
    splits.to_csv(args.out / "canonical_fold_assignments.csv", index=False)
    write_json(args.out / "canonical_grid.json", grid)
    summary = dict(status="pass", dataset="wf", models=list(MODELS), seeds=list(SEEDS),
        n_runs=len(audit), n_settings_files=9, n_assignment_files=9, n_subjects=27,
        n_outer_folds=27, n_inner_folds=3, reference_run="branch_full/seed_2026",
        n_grid_candidates=len(grid), grid_order_preserved=True, all_grids_match=True,
        all_npz_hashes_match=True, npz_sha256=audit.npz_sha256.iloc[0],
        all_fold_assignments_match=True, compared_split_columns=SPLIT_COLS,
        split_comparison="exact_sorted_rows", split_integrity_verified=True,
        n_assignments_per_run=len(splits), model_seed_metadata_excluded_from_split_comparison=True,
        actual_npz_file_hash_independently_verified=False, selected_hyperparameters_compared=False,
        checkpoint_weights_compared=False, source_files_modified=False)
    write_json(args.out / "summary.json", summary)
    verify_inputs(inputs)
    outputs = {p.name: sha256(p) for p in sorted(args.out.iterdir()) if p.is_file()}
    write_json(args.out / "hashes.json", dict(inputs=inputs, outputs=outputs))
    print("\nPASS: all nine runs have matching grids, NPZ hashes and splits.")
    print(f"Grid candidates: {len(grid)}")
    print(f"Assignments per run: {len(splits):,}")
    print(f"NPZ SHA256: {summary['npz_sha256']}")
    print(f"Saved: {args.out.resolve()}")

if __name__ == "__main__":
    main()
