# Chrome-authored runner around the unchanged route_runner/core modules.
import os
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
import route_runner
from physics_only import convert

def patch_checkpoint(br):
    original = br.save_checkpoint
    def save_checkpoint(model, data, meta, tr, te, p, selected, info, args):
        if sum(p.numel() for p in model.parameters()) != 339:
            raise ValueError("Expected 339 physics-only parameters")
        relative = original(model, data, meta, tr, te, p, selected, info, args)
        root = Path(args.out).resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid checkpoint path: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        metadata = dict(ckpt["metadata"])
        if metadata["model"] != meta["model"]:
            raise ValueError("Unexpected checkpoint model ID")
        metadata["architecture"] = "physics_only"
        ckpt["metadata"] = metadata
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            torch.save(ckpt, tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        return relative
    br.save_checkpoint = save_checkpoint
    return original

def main():
    original_route = route_runner.attach_route
    original_patch = route_runner.patch_checkpoint
    try:
        route_runner.attach_route = convert
        route_runner.patch_checkpoint = patch_checkpoint
        route_runner.main()
    finally:
        route_runner.attach_route = original_route
        route_runner.patch_checkpoint = original_patch

if __name__ == "__main__":
    main()
