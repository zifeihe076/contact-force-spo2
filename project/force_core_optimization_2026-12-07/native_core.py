# native_core.py
from pathlib import Path

import numpy as np
import torch

import ch5_core
import literature_grid


def initialize_args(data, tr, cfg, mode, seed):
    raw, F, y, subject, ids = data
    tr = np.asarray(tr, dtype=np.int64)

    dataset = cfg["dataset"]
    trainer = ch5_core.load_trainer(Path(cfg["trainer"]))
    p = literature_grid.grid(dataset)[0]

    torch.manual_seed(seed)
    np.random.seed(seed)

    raw_tr = torch.as_tensor(raw[tr], dtype=torch.float32)
    F_tr = torch.as_tensor(F[tr], dtype=torch.float32).reshape(-1, 1)
    y_tr = torch.as_tensor(y[tr], dtype=torch.float32).reshape(-1, 1)

    if raw_tr.shape != (len(tr), 5):
        raise ValueError("Expected Nx5 optical features")
    if F_tr.shape != (len(tr), 1) or y_tr.shape != (len(tr), 1):
        raise ValueError("Training tensor shape mismatch")

    args = (trainer, raw_tr, F_tr, y_tr, p, seed, mode)
    return args, {}


# Native signature: initialize_model(trainer, raw, F, y, p, seed, mode).
# All training tensors are CPU float32.
# Normalization inputs contain training rows only.
# First literature grid entry retained as fixed native configuration.
# Assumes cfg["trainer"] is already resolved.
# Not execution-tested.
