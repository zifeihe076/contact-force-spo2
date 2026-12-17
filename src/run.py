import argparse
import json
import os
import subprocess
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from measure import measure
from src import ROOT
src_path = str(ROOT / "src")
if src_path in sys.path:
    sys.path.remove(src_path)
sys.path.insert(0, src_path)
import torch
import portable
import gate_main
import review_gate
from current_setup import setup
from current_replay import replay
from src.receipt import build_receipt

def resolve_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()

def load_config(path):
    cfg = json.loads(resolve_path(path).read_text(encoding="utf-8"))
    missing = {"npz", "index", "seeds", "folds", "limit", "out"} - cfg.keys()
    if missing:
        raise ValueError(f"Missing config keys: {sorted(missing)}")
    for key in ("npz", "index", "out"):
        cfg[key] = resolve_path(cfg[key])
    if not cfg["index"].is_file():
        raise FileNotFoundError(cfg["index"])
    for key in ("seeds", "folds"):
        values = cfg[key]
        if not isinstance(values, list) or not values or any(type(v) is not int for v in values) or len(set(values)) != len(values):
            raise ValueError(f"Invalid {key}")
    if not set(cfg["seeds"]).issubset({2026, 2027, 2028}):
        raise ValueError("Unsupported seed")
    if not set(cfg["folds"]).issubset(range(1, 10)):
        raise ValueError("Unsupported fold")
    limit = cfg["limit"]
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit must be a positive integer or null")
    cfg["out_base"] = cfg["out"]
    cfg["out"] = cfg["out_base"] / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return cfg

def prepare_npz(npz):
    if npz.is_file():
        return False
    npz.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(SRC / "preprocess.py"), "--dataset", "cf", "--out", str(npz.parent)], cwd=str(ROOT), env=os.environ.copy(), check=True)
    if not npz.is_file():
        raise FileNotFoundError(npz)
    return True

def load_index(cfg):
    import pandas as pd
    index = pd.read_csv(cfg["index"], float_precision="round_trip")
    if not {"seed", "Fold", "model_path", "sha256"}.issubset(index.columns):
        raise ValueError("Incomplete checkpoint index")
    index = index.loc[index.seed.isin(cfg["seeds"]) & index.Fold.isin(cfg["folds"])].copy()
    expected = {(s, f) for s in cfg["seeds"] for f in cfg["folds"]}
    if set(zip(index.seed, index.Fold)) != expected or index.duplicated(["seed", "Fold"]).any():
        raise ValueError("Incomplete or duplicate checkpoint coverage")
    index["model_path"] = index["model_path"].map(lambda p: str(resolve_path(p)))
    for path in index["model_path"]:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return index

def execute(cfg):
    study = (ROOT/cfg["study"]).resolve()
    config = (ROOT/cfg["model_config"]).resolve()
    out = (ROOT/cfg["out"]).resolve()
    for path in (study, config, out):
        if not path.is_relative_to(ROOT):
            raise ValueError(f"Path escapes ROOT: {path}")
    seeds = list(cfg["seeds"])
    folds = list(cfg["folds"])
    limit = cfg.get("limit")
    assert seeds and len(seeds) == len(set(seeds))
    assert folds and len(folds) == len(set(folds))
    model_cfg, data, splits, manifest, selected = setup(study, config, ROOT)
    model_cfg["trainer"] = str(portable.resolve_input(model_cfg["trainer"], ROOT))
    assert set(seeds) <= set(selected["seed"])
    assert set(folds) <= set(splits)
    torch.set_num_threads(int(cfg.get("torch_num_threads", 1)))
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA already initialized")
    out.mkdir(parents=True, exist_ok=True)
    if cfg.get("comparison"):
        replay(study, model_cfg, out/"comparison", seeds, folds)
    index = load_index(cfg)
    opener = gate_main.make_opener(study, data, splits, model_cfg, manifest, selected)
    with gate_main.patch_open_fold(opener):
        result = review_gate.run_gate(model_cfg["npz"], index, seeds, folds, limit, out/"gate")
    return result, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    args = parser.parse_args()
    config_path = resolve_path(args.config)
    cfg = load_config(config_path)
    cfg["out"].mkdir(parents=True, exist_ok=False)
    npz_existed = cfg["npz"].is_file()
    (result, preprocessed), compute = measure(lambda: execute(cfg))
    compute.update({"dataset": "cf", "device": args.device, "project_root": str(ROOT), "config_path": str(config_path), "npz_path": str(cfg["npz"]), "index_path": str(cfg["index"]), "output_base": str(cfg["out_base"]), "output_path": str(cfg["out"]), "gate_output_path": str(cfg["out"] / "gate"), "seeds": cfg["seeds"], "folds": cfg["folds"], "limit": cfg["limit"], "npz_existed_before_run": npz_existed, "preprocessing_included": preprocessed, "preprocessing_method": "subprocess" if preprocessed else "cached_npz", "checkpoint_loading_included": True, "evaluation_included": True, "report_writing_included": True, "model_retraining": False, "path_resolution": "project_root"})
    compute.update({
        "project_root": ".",
        "config_path": str(Path(config_path).resolve().relative_to(ROOT)),
        "npz_path": str(Path(cfg["npz"]).resolve().relative_to(ROOT)),
        "index_path": str(Path(cfg["index"]).resolve().relative_to(ROOT)),
        "output_base": str(Path(cfg["out_base"]).resolve().relative_to(ROOT)),
        "output_path": str(Path(cfg["out"]).resolve().relative_to(ROOT)),
        "gate_output_path": str((Path(cfg["out"]) / "gate").resolve().relative_to(ROOT)),
    })
    path = cfg["out"] / "compute.json"
    path.write_text(json.dumps(compute, indent=2, allow_nan=False), encoding="utf-8")
    build_receipt(cfg["out"], ROOT)
    experiments = ROOT / "experiments"
    experiments.mkdir(parents=True, exist_ok=True)
    for filename in ("receipt.json", "compute.json"):
        shutil.copy2(Path(cfg["out"]) / filename, experiments / filename)
    print(f"Elapsed: {compute['elapsed_seconds']:.3f} s; peak RSS: {compute['peak_rss_mib']:.2f} MiB")
    print(f"Run directory: {cfg['out']}")
    return result

if __name__ == "__main__":
    main()
