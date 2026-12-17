# ch5_fit.py
import copy
import random


import numpy as np
import torch
from torch import nn


from ch5_model import Ch5Model


DEVICE = "cpu"
EPS = 1e-8
GRAD_CLIP = 5.0
EMA_DECAY = 0.9
PHYS_WEIGHT_INIT = 0.25
PHYS_WEIGHT_MIN = 0.05
PHYS_WEIGHT_MAX = 2.0

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)




def prepare_data(raw, F, y):
    raw = torch.as_tensor(raw, dtype=torch.float32, device=DEVICE)
    F = torch.as_tensor(F, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
    y = torch.as_tensor(y, dtype=torch.float32, device=DEVICE).reshape(-1, 1)


    if raw.ndim != 2 or raw.shape[1] != 5:
        raise ValueError("Expected raw features of shape (N, 5).")


    if not len(raw) == len(F) == len(y) or len(raw) == 0:
        raise ValueError("Invalid sample counts.")


    if not all(torch.isfinite(x).all() for x in (raw, F, y)):
        raise ValueError("Nonfinite data.")


    return raw, F, y

def validate_indices(ids, n):
    ids = np.asarray(ids)


    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Expected one-dimensional integer indices.")


    if not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("Empty or duplicate indices.")


    if (ids < 0).any() or (ids >= n).any():
        raise ValueError("Indices out of range.")


    return torch.as_tensor(ids, dtype=torch.long)

def zero_last_linear(module):
    layers = [m for m in module.modules() if isinstance(m, nn.Linear)]


    if not layers:
        raise ValueError("Expected at least one Linear layer.")


    with torch.no_grad():
        layers[-1].weight.zero_()


        if layers[-1].bias is not None:
            layers[-1].bias.zero_()

def stable_init(model, raw, y):
    base = model.base


    zero_last_linear(base.delta_head)
    zero_last_linear(base.r_correction_mlp)


    with torch.no_grad():
        a = nn.functional.softplus(base.alpha_raw) + 1e-6
        R_mean = raw[:, 4].mean()


        q = ((y.mean() - 90.0) / 10.0).clamp(
            1e-6, 1.0 - 1e-6
        )


        beta = -torch.logit(q) - a * R_mean
        base.beta.copy_(beta.reshape_as(base.beta))

def build_optimizer(model, p):
    force_params = list(model.base.force_mlp.parameters())
    force_ids = {id(param) for param in force_params}


    other_params = [
        param for param in model.parameters()
        if id(param) not in force_ids
    ]


    groups = [
        {
            "params": other_params,
            "lr": p["lr"],
            "weight_decay": p["wd"]
        },
        {
            "params": force_params,
            "lr": p["lr"] * p["force_lr"],
            "weight_decay": p["force_wd"]
        }
    ]

    return torch.optim.AdamW(groups)




def set_force_warmup(model, epoch, p):
    warming = epoch < p["warm"]


    for param in model.base.force_mlp.parameters():
        param.requires_grad_(not warming)


    return warming




def force_dropout(model, F, p):
    if model.mode not in ("full", "force_only") or p["drop"] <= 0:
        return F


    mask = torch.rand_like(F) < p["drop"]


    return torch.where(mask, model.force_mean.expand_as(F), F)

def unpack_outputs(outputs):
    return (
        outputs["y"].reshape(-1, 1),
        outputs["spo2_phys"].reshape(-1, 1)
    )




def shared_parameters(model):
    base = model.base


    candidates = [
        *base.r_correction_mlp.parameters(),
        base.alpha_raw,
        base.beta
    ]


    params = {
        id(p): p for p in candidates if p.requires_grad
    }


    return list(params.values())

def gradient_norm(loss, params):
    if not params:
        raise ValueError("No trainable shared parameters.")


    grads = torch.autograd.grad(
        loss,
        params,
        retain_graph=True,
        create_graph=False,
        allow_unused=True
    )


    squared_norm = sum(
        float(g.detach().double().square().sum())
        for g in grads if g is not None
    )


    return squared_norm ** 0.5

def physics_weight(model, data_loss, phys_loss, p):
    if p["phys"] != "adaptive":
        return float(p["phys"]), None, None, None


    params = shared_parameters(model)
    g_data = gradient_norm(data_loss, params)
    g_phys = gradient_norm(phys_loss, params)


    if not np.isfinite([g_data, g_phys]).all():
        raise RuntimeError("Nonfinite adaptive gradient norms.")


    previous = model._phys_weight_ema
    ratio = g_data / max(g_phys, EPS)


    target = float(np.clip(
        ratio, PHYS_WEIGHT_MIN, PHYS_WEIGHT_MAX
    ))

    updated = EMA_DECAY * previous + (1.0 - EMA_DECAY) * target


    model._phys_weight_ema = float(np.clip(
        updated, PHYS_WEIGHT_MIN, PHYS_WEIGHT_MAX
    ))


    return previous, g_data, g_phys, ratio




def compute_loss(model, raw, F, y, p):
    pred, phys = unpack_outputs(model(raw, F))


    if pred.shape != y.shape or phys.shape != y.shape:
        raise ValueError("Unexpected output shape.")


    beta = float(p["beta"])


    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("SmoothL1 beta must be finite and positive.")

    data_loss = nn.functional.smooth_l1_loss(
        pred, y, beta=beta
    )


    phys_loss = nn.functional.smooth_l1_loss(
        phys, y, beta=beta
    )


    weight, g_data, g_phys, ratio = physics_weight(
        model, data_loss, phys_loss, p
    )


    loss = data_loss + weight * phys_loss


    return loss, {
        "data_loss": float(data_loss.detach()),
        "phys_loss": float(phys_loss.detach()),
        "phys_weight": weight,
        "data_grad_norm": g_data,
        "phys_grad_norm": g_phys,

        "grad_norm_ratio": ratio,
        "phys_weight_next": (
            model._phys_weight_ema
            if p["phys"] == "adaptive" else weight
        ),
        "loss": float(loss.detach())
    }




def train_epoch(model, optimizer, raw, F, y, epoch, p):
    model.train()
    warming = set_force_warmup(model, epoch, p)


    optimizer.zero_grad(set_to_none=True)


    if warming:
        F_input = model.force_mean.expand_as(F)
    else:
        F_input = force_dropout(model, F, p)

    loss, info = compute_loss(model, raw, F_input, y, p)


    if not torch.isfinite(loss):
        raise RuntimeError(f"Nonfinite loss at epoch {epoch + 1}.")


    loss.backward()


    grad_norm = nn.utils.clip_grad_norm_(
        model.parameters(),
        GRAD_CLIP,
        error_if_nonfinite=True
    )


    optimizer.step()


    info["grad_norm"] = float(grad_norm)
    info["warmup"] = warming
    info["force_frozen"] = warming


    return info

@torch.no_grad()
def evaluate(model, raw, F, y):
    model.eval()


    pred, _ = unpack_outputs(model(raw, F))


    if pred.shape != y.shape or not torch.isfinite(pred).all():
        raise RuntimeError("Invalid validation predictions.")


    pred = pred.clamp(90.0, 100.0)
    error = pred - y


    return {
        "MAE": float(error.abs().mean()),
        "RMSE": float(error.square().mean().sqrt())
    }

def snapshot(model):
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }




def validate_config(p):
    for key in ("lr", "beta", "force_lr"):
        if not np.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"Invalid positive parameter: {key}")


    for key in ("wd", "force_wd"):
        if not np.isfinite(p[key]) or p[key] < 0:
            raise ValueError(f"Invalid weight decay: {key}")


    if not 0 <= p["drop"] <= 1:
        raise ValueError("Invalid force dropout probability.")

    for key in ("warm", "epochs", "patience"):
        if not isinstance(p[key], (int, np.integer)):
            raise ValueError(f"Expected integer parameter: {key}")


    if p["warm"] < 0 or p["epochs"] <= 0 or p["patience"] <= 0:
        raise ValueError("Invalid training schedule.")


    if p["phys"] != "adaptive":
        if not np.isfinite(p["phys"]) or p["phys"] < 0:
            raise ValueError("Invalid physics loss weight.")




def fit_once(trainer, raw, F, y, tr, va, p, seed, mode, epochs=None):
    validate_config(p)
    set_seed(seed)


    raw, F, y = prepare_data(raw, F, y)
    tr = validate_indices(tr, len(raw))

    fixed = epochs is not None


    if fixed and not isinstance(epochs, (int, np.integer)):
        raise ValueError("Fixed epochs must be an integer.")


    limit = int(epochs if fixed else p["epochs"])


    if limit <= 0:
        raise ValueError("Epoch count must be positive.")


    if not fixed and limit <= p["warm"]:
        raise ValueError("No post-warmup epochs for model selection.")


    if not fixed:
        va = validate_indices(va, len(raw))


        if np.intersect1d(tr.numpy(), va.numpy()).size:
            raise ValueError("Training/validation overlap.")


    Xa, Fa, ya = raw[tr], F[tr], y[tr]

    model = Ch5Model(
        trainer,
        Xa,
        Fa,
        seed=seed,
        mode=mode,
        norm_corr=p["norm_corr"]
    ).to(DEVICE)


    stable_init(model, Xa, ya)
    model._phys_weight_ema = PHYS_WEIGHT_INIT


    optimizer = build_optimizer(model, p)


    best_state = None
    best_rmse = float("inf")
    best_epoch = None
    best_ema = None
    stale = 0
    history = []

    for epoch in range(limit):
        info = train_epoch(
            model, optimizer, Xa, Fa, ya, epoch, p
        )


        row = {"epoch": epoch + 1, **info}


        if fixed or epoch < p["warm"]:
            row["selection_eligible"] = False
            history.append(row)
            continue


        scores = evaluate(model, raw[va], F[va], y[va])


        row.update({
            "val_MAE": scores["MAE"],
            "val_RMSE": scores["RMSE"],
            "selection_eligible": True
        })

        history.append(row)


        if scores["RMSE"] < best_rmse:
            best_rmse = scores["RMSE"]
            best_epoch = epoch + 1
            best_state = snapshot(model)
            best_ema = model._phys_weight_ema
            stale = 0
        else:
            stale += 1


        if stale >= p["patience"]:
            break


    if fixed:
        best_epoch = limit
        best_state = snapshot(model)
        best_ema = model._phys_weight_ema
    elif best_state is None:
        raise RuntimeError("No valid post-warmup checkpoint.")

    model.load_state_dict(best_state)
    model._phys_weight_ema = best_ema


    for param in model.base.force_mlp.parameters():
        param.requires_grad_(True)


    model.eval()


    best_scores = None


    if not fixed:
        best_scores = evaluate(model, raw[va], F[va], y[va])


        if not np.isclose(
            best_scores["RMSE"], best_rmse,
            atol=1e-7, rtol=1e-6
        ):
            raise RuntimeError("Best checkpoint replay mismatch.")

    return model, {
        "seed": int(seed),
        "mode": mode,
        "params": copy.deepcopy(p),
        "fixed_epochs": fixed,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "early_stopped": not fixed and len(history) < limit,
        "val_MAE": None if fixed else best_scores["MAE"],
        "val_RMSE": None if fixed else best_scores["RMSE"],
        "n_train": len(tr),
        "n_val": 0 if fixed else len(va),
        "warmup_epochs": int(p["warm"]),
        "phys_weight_ema": model._phys_weight_ema,
        "history": history
    }

# Final training protocol:
#
# - CPU, full-batch AdamW, gradient clipping at 5.
# - Train-only normalization and stable sigmoid initialization.
# - Zero final layers of delta_head and r_correction_mlp.
# - Preserve alpha_raw; initialize beta using training mean R/y.
# - SmoothL1 for both prediction and physics losses.
# - Adaptive gradient norms over R MLP, alpha_raw and beta.
# - EMA initialized independently to 0.25 for every fit.
# - EMA decay 0.9, weight range [0.05, 2.0].
# - Updated adaptive weight applies to the following epoch.
# - Warmup masks force to its training mean and freezes force_mlp.
# - Post-warmup dropout applies to full and force_only.
# - Force-specific learning rate and weight decay.
# - Validation and checkpoint selection begin after warmup.
# - Fixed-epoch refits perform no validation.
# - Best checkpoint tensors are independently cloned.
# - Original network architecture remains unchanged.

# Integration notes:
#
# - fit_once signature and (model, info) return format preserved.
# - Restores EMA state alongside the best model checkpoint.
# - Fixed-epoch counts include warmup epochs.
# - Validation metrics use clipped predictions in [90, 100].
# - Training losses use unclipped outputs.
# - Fixed physics weights skip gradient norm calculations.
# - Adaptive balancing remains active during warmup.
# - Caller controls subject separation and CPU thread limits.
# - Requires ch5_model.py and the updated eight-config ch5_grid.py.
# - Assumes the trainer exposes the specified layers, parameters
#   and dictionary outputs.
# - Code has not been execution-tested.
