# route_runner.py
import argparse
import importlib
import sys
from functools import wraps
from pathlib import Path
from r_only import attach_route


def patch_initializer(bf):
    original = bf.initialize_model

    @wraps(original)
    def initialize_model(*args, **kwargs):
        model = original(*args, **kwargs)
        attach_route(model)
        return model

    bf.initialize_model = initialize_model
    return original


def patch_checkpoint(br):
    import torch
    original = br.save_checkpoint

    @wraps(original)
    def save_checkpoint(model, data, meta, tr, te, p, selected, info, args):
        relative = original(model, data, meta, tr, te, p, selected, info, args)
        root = Path(args.out).resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid checkpoint path: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        ckpt["metadata"] = {**ckpt["metadata"], "model": "branch_r_only", "force_route": "R_only"}
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(ckpt, temporary)
        temporary.replace(path)
        return relative

    br.save_checkpoint = save_checkpoint
    return original


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--core", required=True, type=Path)
    args, remaining = parser.parse_known_args()
    core = args.core.resolve()
    if not core.is_dir():
        raise FileNotFoundError(core)
    seed_parser = argparse.ArgumentParser(add_help=False)
    seed_parser.add_argument("--seed", required=True, type=int)
    seed_args, _ = seed_parser.parse_known_args(remaining)
    seed = seed_args.seed
    if seed not in (2026, 2027, 2028):
        raise ValueError(f"Unsupported seed: {seed}")
    entry = "literature_run" if seed == 2026 else "literature_refit"
    old_argv, old_path = sys.argv[:], sys.path[:]
    sys.path.insert(0, str(core))
    try:
        bf = importlib.import_module("branch_fit")
        br = importlib.import_module("branch_run")
        original_init = patch_initializer(bf)
        original_save = br.save_checkpoint
        try:
            patch_checkpoint(br)
            runner = importlib.import_module(entry)
            sys.argv = [str(core / f"{entry}.py"), *remaining]
            runner.main()
        finally:
            bf.initialize_model = original_init
            br.save_checkpoint = original_save
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path


if __name__ == "__main__":
    main()

# CSV IDs remain unchanged for frozen core validators.
# Checkpoints are identified as branch_r_only / R_only.
# Inference must reattach the route hook before prediction.
