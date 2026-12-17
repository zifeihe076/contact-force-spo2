# ch5_core.py
import hashlib
import importlib.util
import random
import sys
from pathlib import Path


import numpy as np
import torch


EXPERIMENT = "pinn_phys_no_wave"
DEVICE = "cpu"


MODEL_CLASSES = (
    "CfControlledAblationNet",
    "WFPPGAblationNet"
)


REQUIRED = ("Config", "apply_experiment_preset")

def detect_model_class(trainer):
    candidates = [
        name for name in MODEL_CLASSES
        if callable(getattr(trainer, name, None))
    ]


    if not candidates:
        raise AttributeError(
            f"No supported model class in {trainer.__name__}. "
            f"Expected one of {MODEL_CLASSES}."
        )


    if len(candidates) != 1:
        raise ValueError(
            f"Ambiguous trainer model classes: {candidates}"
        )


    return getattr(trainer, candidates[0])

def validate_trainer(trainer):
    missing = [
        name for name in REQUIRED
        if not callable(getattr(trainer, name, None))
    ]


    if missing:
        raise AttributeError(f"Missing trainer interfaces: {missing}")


    detect_model_class(trainer)


    return trainer




def load_trainer(path):
    path = Path(path).expanduser().resolve()


    if not path.is_file():
        raise FileNotFoundError(path)


    digest = hashlib.sha256(str(path).encode()).hexdigest()[:16]
    name = f"ch5_trainer_{digest}"

    if name in sys.modules:
        return validate_trainer(sys.modules[name])


    spec = importlib.util.spec_from_file_location(name, path)


    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import trainer: {path}")


    trainer = importlib.util.module_from_spec(spec)
    sys.modules[name] = trainer


    try:
        spec.loader.exec_module(trainer)
        validate_trainer(trainer)
    except BaseException:
        sys.modules.pop(name, None)
        raise


    return trainer

def set_seed(seed):
    seed = int(seed)


    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be in [0, 2**32).")


    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)




def make_base(trainer, seed=2026):
    model_class = detect_model_class(trainer)


    cfg = trainer.Config()
    cfg.experiment_name = EXPERIMENT
    cfg.seed = int(seed)
    cfg.device = DEVICE


    result = trainer.apply_experiment_preset(cfg)

    # Support both in-place and returned-config preset implementations.
    if result is not None:
        cfg = result


    cfg.seed = int(seed)
    cfg.device = DEVICE


    set_seed(seed)


    model = model_class(cfg).to(DEVICE)


    return cfg, model

# Preserved public APIs:
#   load_trainer(path) -> trainer module
#   set_seed(seed)
#   make_base(trainer, seed=2026) -> (cfg, model)
#
# Automatic model detection:
#   CfControlledAblationNet -> CF trainer
#   WFPPGAblationNet        -> WF-PPG trainer
#
# Both trainers retain their native Config defaults and presets.
# Experiment preset remains "pinn_phys_no_wave".
# Only experiment_name, seed and device are explicitly assigned.
# No configuration bounds are overridden.
# No layers, parameter shapes or forward methods are modified.
# Ambiguous model detection fails explicitly.
# CF and WF trainer modules have independent import-cache entries.

# Compatibility notes:
# - Assumes both trainers support "pinn_phys_no_wave".
# - Assumes both model constructors accept Config as their argument.
# - Native configuration bounds remain controlled by each trainer.
# - Downstream Ch5Model still requires compatible forward signatures,
#   layer names and output dictionary keys.
# - Neither original trainer source was available for inspection.
# - Cross-trainer compatibility has not been execution-tested.
