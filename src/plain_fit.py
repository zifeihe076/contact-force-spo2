# plain_fit.py
import random
import numpy as np
import torch
import torch.nn.functional as F

from plain_model import PlainMLP


def fit(X, y, s, tr, va, p, seed, epochs=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    X = torch.as_tensor(X, dtype=torch.float32).cpu()
    y = torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1).cpu()
    s = torch.as_tensor(s).reshape(-1).cpu()

    tr = torch.as_tensor(tr, dtype=torch.long).reshape(-1)
    va = None if va is None else torch.as_tensor(
        va, dtype=torch.long
    ).reshape(-1)

    fixed = epochs is not None
    budget = int(epochs if fixed else p.get("epochs", 240))
    warm = 30
    patience = 25
    beta = p.get("beta", 1.0)

    if not 1 <= budget <= 240:
        raise ValueError("Epoch budget must be within [1, 240].")

    if not fixed and budget <= warm:
        raise ValueError("Tuning requires at least 31 epochs.")

    if not len(X) == len(y) == len(s):
        raise ValueError("Input length mismatch.")

    if not len(tr) or len(torch.unique(tr)) != len(tr):
        raise ValueError("Invalid training indices.")

    if (tr < 0).any() or (tr >= len(X)).any():
        raise ValueError("Training indices out of range.")

    if fixed and va is not None:
        raise ValueError("Fixed refit must not receive validation rows.")

    if not fixed:
        if va is None or not len(va):
            raise ValueError("Early stopping requires validation rows.")

        if len(torch.unique(va)) != len(va):
            raise ValueError("Duplicate validation indices.")

        if (va < 0).any() or (va >= len(X)).any():
            raise ValueError("Validation indices out of range.")

        if torch.isin(tr, va).any():
            raise ValueError("Training/validation row overlap.")

        if torch.isin(s[tr], s[va]).any():
            raise ValueError("Training/validation subject overlap.")

    Xt, yt, st = X[tr], y[tr], s[tr]

    # Training-only normalization and initial bias.
    model = PlainMLP(Xt, yt).cpu()

    # Apply weight decay to all trainable parameters, including biases.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=p.get("lr", 0.003),
        weight_decay=p.get("wd", 0.001)
    )

    def balanced_mean(values, subjects):
        values = values.reshape(-1)
        return torch.stack([
            values[subjects == person].mean()
            for person in torch.unique(subjects)
        ]).mean()

    def balanced_rmse(pred, target, subjects):
        error = (
            pred.reshape(-1).double()
            - target.reshape(-1).double()
        )

        return torch.stack([
            error[subjects == person].square().mean().sqrt()
            for person in torch.unique(subjects)
        ]).mean()

    best_state = None
    best_epoch = 0
    best_rmse = float("inf")
    stale = 0

    for epoch in range(1, budget + 1):
        model.train()

        # Epochs 1-30: one update; epochs 31+: two updates.
        n_steps = 1 if epoch <= warm else 2

        for _ in range(n_steps):
            optimizer.zero_grad(set_to_none=True)

            pred = model(Xt)
            errors = F.smooth_l1_loss(
                pred, yt, beta=beta, reduction="none"
            )
            loss = balanced_mean(errors, st)

            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss.")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0,
                error_if_nonfinite=True
            )

            optimizer.step()

        if fixed:
            continue

        if epoch <= warm:
            continue

        # Evaluate once per epoch, after all optimizer updates.
        model.eval()

        with torch.no_grad():
            val_pred = model(X[va])
            val_rmse = balanced_rmse(val_pred, y[va], s[va]).item()

        if not np.isfinite(val_rmse):
            raise FloatingPointError("Nonfinite validation RMSE.")

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1

        if stale >= patience:
            break

    if fixed:
        best_epoch = budget
    else:
        if best_state is None:
            raise RuntimeError("No eligible validation checkpoint.")
        model.load_state_dict(best_state, strict=True)

    model.eval()

    return model, best_epoch


# All optimizer updates use subject-balanced supervised Huber.
# AdamW weight decay applies to all parameters, including biases.
# Epochs 1-30: one optimizer update per epoch.
# Epochs 31-240: two optimizer updates per epoch.
# Maximum optimizer updates: 450.
# First eligible checkpoint: epoch 31.
# Selection criterion: mean individual-subject validation RMSE.
# Patience: 25 epochs, not optimizer updates.
# Fixed refit executes exactly the requested number of epochs.
# Fixed refit returns final weights without validation.
# Code has not been execution-tested.
