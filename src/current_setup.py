from pathlib import Path
import json
import pandas as pd
import portable
import run_force_core as base

def setup(study, config, root):
    root = Path(root).resolve(strict=True)
    study = Path(study).resolve(strict=True)
    if not isinstance(config, dict):
        config = json.loads(Path(config).read_text(encoding="utf-8"))
    cfg = dict(config["datasets"]["cf"])
    for key in ("npz", "splits"):
        cfg[key] = str(portable.resolve_input(cfg[key], root))
    manifest = portable.verify_manifest(study, root)
    data = base.load_data(cfg["npz"])
    splits = base.folds(base.load_splits(cfg["splits"], data), data)
    selected = pd.read_csv(study/"selected_params.csv", float_precision="round_trip")
    selected = selected[selected["dataset"].eq("cf") & selected["model"].eq("full")].copy()
    assert not selected.duplicated(["seed", "Fold"]).any()
    assert set(splits) == set(range(1, 10))
    expected = {(seed, fold) for seed in (2026, 2027, 2028) for fold in range(1, 10)}
    observed = set(zip(selected["seed"], selected["Fold"]))
    assert observed == expected, "Incomplete CF Full coverage"
    assert len(selected) == 27
    selected = selected.sort_values(["seed", "Fold"]).reset_index(drop=True)
    return cfg, data, splits, manifest, selected
