# branch_fit.py
import copy


import numpy as np
import torch
from torch import nn


from ch5_model import Ch5Model
from ch5_fit_base import (
    set_seed, prepare_data, validate_indices,
    stable_init, snapshot, build_optimizer
)
from branch_losses import (
    fit_force_bins, apply_force_bins,
    subject_balanced_huber, centered_mse, centered_support
)


GRAD_CLIP = 5.0

# Configuration:
# p["dataset"]: "cf" or "wf"
# p["schedule"]: "joint" or "alternating"
# p["center"]: centered MSE weight for the physics branch
# p["phys"]: physical prediction loss weight
# p["delta"]: residual regularization weight
# p["ppg_gate"]: fixed optical residual branch gate
# p["warm"]: physical-only warmup epochs
#
# Existing optimizer parameters:
# lr, wd, force_lr, force_wd
#
# Existing training parameters:
# beta, epochs, patience, norm_corr

def validate_config(p):
    if p["dataset"] not in ("cf", "wf"):
        raise ValueError("Unknown dataset.")


    if p["schedule"] not in ("joint", "alternating"):
        raise ValueError("Unknown training schedule.")


    for key in ("center", "phys", "delta", "wd", "force_wd"):
        if not np.isfinite(p[key]) or p[key] < 0:
            raise ValueError(f"Invalid weight: {key}")


    for key in ("lr", "force_lr", "beta"):
        if not np.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"Invalid positive parameter: {key}")


    for key in ("warm", "epochs", "patience"):
        if not isinstance(p[key], (int, np.integer)):
            raise ValueError(f"Expected integer: {key}")

    if p["warm"] < 0 or p["epochs"] <= 0 or p["patience"] <= 0:
        raise ValueError("Invalid epoch schedule.")


    if not 0 <= float(p["ppg_gate"]) <= 1:
        raise ValueError("Invalid PPG gate.")




def prepare_subjects(subject, n):
    subject = torch.as_tensor(subject).reshape(-1)


    if len(subject) != n or not torch.isfinite(subject).all():
        raise ValueError("Invalid subject IDs.")


    if not torch.equal(subject, subject.round()):
        raise ValueError("Expected integer subject IDs.")


    return subject.long().cpu()

def validate_separation(tr, va, subject):
    if np.intersect1d(tr.numpy(), va.numpy()).size:
        raise ValueError("Training/validation row overlap.")


    if np.intersect1d(
        subject[tr].numpy(), subject[va].numpy()
    ).size:
        raise ValueError("Training/validation subject overlap.")




def physical_parameters(model):
    base = model.base


    params = [
        *base.r_correction_mlp.parameters(),
        base.alpha_raw,
        base.beta
    ]


    return list({id(x): x for x in params}.values())

def residual_parameters(model):
    physical_ids = {id(x) for x in physical_parameters(model)}


    return [
        x for x in model.parameters()
        if id(x) not in physical_ids
    ]




def set_trainable(model, stage):
    physical_ids = {id(x) for x in physical_parameters(model)}


    for param in model.parameters():
        if stage == "physical":
            active = id(param) in physical_ids
        elif stage == "residual":
            active = id(param) not in physical_ids
        elif stage == "joint":
            active = True
        else:
            raise ValueError(f"Unknown stage: {stage}")

        param.requires_grad_(active)




def unpack_outputs(outputs, y):
    pred = outputs["y"].reshape(-1, 1)
    phys = outputs["spo2_phys"].reshape(-1, 1)
    delta = outputs["delta"].reshape(-1, 1)


    for x in (pred, phys, delta):
        if x.shape != y.shape or not torch.isfinite(x).all():
            raise ValueError("Invalid model output.")


    return pred, phys, delta

# Balanced losses for both prediction heads.
# Centered supervision is applied to the physical branch.


def compute_losses(model, raw, F, y, subject, force_bin, p):
    outputs = model(raw, F)
    pred, phys, delta = unpack_outputs(outputs, y)


    main = subject_balanced_huber(
        pred, y, subject, beta=p["beta"]
    )


    physical = subject_balanced_huber(
        phys, y, subject, beta=p["beta"]
    )


    centered = centered_mse(
        phys, y, subject, force_bin
    )


    delta_loss = delta.square().mean()

    return {
        "main": main,
        "physical": physical,
        "centered": centered,
        "delta": delta_loss
    }




def stage_loss(losses, p, stage):
    physical = losses["physical"] + p["center"] * losses["centered"]


    if stage == "physical":
        return physical


    residual = losses["main"] + p["delta"] * losses["delta"]


    if stage == "residual":
        return residual


    if stage == "joint":
        return residual + p["phys"] * physical


    raise ValueError(f"Unknown stage: {stage}")

def loss_diagnostics(losses, total, p):
    return {
        "loss": float(total.detach()),
        "data_loss": float(losses["main"].detach()),
        "phys_loss": float(losses["physical"].detach()),
        "centered_loss": float(losses["centered"].detach()),
        "delta_loss": float(losses["delta"].detach()),
        "delta_RMS": float(losses["delta"].detach().sqrt()),
        "center_weight": float(p["center"]),
        "phys_weight": float(p["phys"]),
        "delta_weight": float(p["delta"])
    }




def optimization_step(model, optimizer, batch, p, stage):
    model.train()
    set_trainable(model, stage)


    optimizer.zero_grad(set_to_none=True)

    losses = compute_losses(model, *batch, p)
    total = stage_loss(losses, p, stage)


    if not torch.isfinite(total):
        raise RuntimeError(f"Nonfinite {stage} loss.")


    total.backward()


    active = [x for x in model.parameters() if x.requires_grad]


    grad_norm = nn.utils.clip_grad_norm_(
        active, GRAD_CLIP, error_if_nonfinite=True
    )


    optimizer.step()


    return {
        **loss_diagnostics(losses, total, p),
        "grad_norm": float(grad_norm),
        "n_trainable_params": sum(x.numel() for x in active)
    }

@torch.no_grad()
def evaluate_losses(model, batch, p):
    model.eval()


    losses = compute_losses(model, *batch, p)
    total = stage_loss(losses, p, "joint")


    return loss_diagnostics(losses, total, p)




def train_epoch(model, optimizer, batch, epoch, p):
    warming = epoch < p["warm"]


    if warming:
        info = optimization_step(
            model, optimizer, batch, p, "physical"
        )


        return {
            **info, "warmup": True,
            "training_stage": "physical_warmup",
            "n_optimizer_steps": 1
        }

    if p["schedule"] == "joint":
        info = optimization_step(
            model, optimizer, batch, p, "joint"
        )


        return {
            **info, "warmup": False,
            "training_stage": "joint",
            "n_optimizer_steps": 1
        }


    # Alternating: physical update, then residual update.
    physical = optimization_step(
        model, optimizer, batch, p, "physical"
    )


    residual = optimization_step(
        model, optimizer, batch, p, "residual"
    )

    # Recompute diagnostics after both updates.
    info = evaluate_losses(model, batch, p)


    return {
        **info,
        "warmup": False,
        "training_stage": "alternating",
        "n_optimizer_steps": 2,
        "physical_step_loss": physical["loss"],
        "residual_step_loss": residual["loss"],
        "physical_grad_norm": physical["grad_norm"],
        "residual_grad_norm": residual["grad_norm"],
        "grad_norm": max(
            physical["grad_norm"], residual["grad_norm"]
        )
    }

# Validation uses native model outputs, without additional clipping.


@torch.no_grad()
def evaluate(model, raw, F, y, subject):
    model.eval()


    pred, phys, delta = unpack_outputs(model(raw, F), y)
    rows = []


    for held in torch.unique(subject):
        mask = subject == held
        error = pred[mask] - y[mask]
        phys_error = phys[mask] - y[mask]


        rows.append({
            "MAE": float(error.abs().mean()),
            "RMSE": float(error.square().mean().sqrt()),
            "phys_MAE": float(phys_error.abs().mean()),
            "phys_RMSE": float(phys_error.square().mean().sqrt())
        })

    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
    }




def serialize_bins(bins):
    return {
        key: value.tolist() if torch.is_tensor(value) else value
        for key, value in bins.items()
    }




def initialize_model(trainer, raw, F, y, p, seed, mode):
    model = Ch5Model(
        trainer, raw, F, seed=seed,
        mode=mode, norm_corr=p["norm_corr"]
    )


    stable_init(model, raw, y)
    model.set_ppg_gate(p["ppg_gate"])

    # Retain the trainer's native output bounds and architecture.
    return model




def fit_once(trainer, raw, F, y, subject, tr, va,
             p, seed, mode, epochs=None):
    validate_config(p)
    set_seed(seed)


    raw, F, y = prepare_data(raw, F, y)
    subject = prepare_subjects(subject, len(raw))
    tr = validate_indices(tr, len(raw))


    fixed = epochs is not None


    if fixed and not isinstance(epochs, (int, np.integer)):
        raise ValueError("Fixed epochs must be an integer.")


    limit = int(epochs if fixed else p["epochs"])

    if limit <= 0:
        raise ValueError("Epoch count must be positive.")


    if not fixed:
        if limit <= p["warm"]:
            raise ValueError("No post-warmup selection epochs.")


        va = validate_indices(va, len(raw))
        validate_separation(tr, va, subject)


    Xa, Fa, ya, sa = raw[tr], F[tr], y[tr], subject[tr]


    # Force bins are fitted independently for each training split.
    bins = fit_force_bins(Fa, p["dataset"])
    force_bin = apply_force_bins(Fa, bins)


    batch = (Xa, Fa, ya, sa, force_bin)
    support = centered_support(sa, force_bin)

    model = initialize_model(
        trainer, Xa, Fa, ya, p, seed, mode
    )


    optimizer = build_optimizer(model, p)


    best_state = None
    best_epoch = None
    best_rmse = float("inf")
    stale = 0
    history = []


    for epoch in range(limit):
        info = train_epoch(
            model, optimizer, batch, epoch, p
        )


        row = {"epoch": epoch + 1, **info}


        eligible = not fixed and epoch >= p["warm"]
        row["selection_eligible"] = eligible

        if not eligible:
            history.append(row)
            continue


        scores = evaluate(
            model, raw[va], F[va], y[va], subject[va]
        )


        row.update({
            f"val_{key}": value for key, value in scores.items()
        })


        history.append(row)


        if scores["RMSE"] < best_rmse:
            best_rmse = scores["RMSE"]
            best_epoch = epoch + 1
            best_state = snapshot(model)
            stale = 0
        else:
            stale += 1

        if stale >= p["patience"]:
            break


    if fixed:
        best_epoch = limit
        best_state = snapshot(model)


    if best_state is None:
        raise RuntimeError("No valid checkpoint.")


    model.load_state_dict(best_state, strict=True)


    set_trainable(model, "joint")
    model.eval()


    scores = None


    if not fixed:
        scores = evaluate(
            model, raw[va], F[va], y[va], subject[va]
        )

        if not np.isclose(
            scores["RMSE"], best_rmse, atol=1e-7, rtol=1e-6
        ):
            raise RuntimeError("Best checkpoint replay mismatch.")


    return model, {
        "seed": int(seed),
        "mode": mode,
        "params": copy.deepcopy(p),
        "dataset": p["dataset"],
        "schedule": p["schedule"],
        "fixed_epochs": fixed,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "optimizer_steps": sum(r["n_optimizer_steps"] for r in history),
        "early_stopped": not fixed and len(history) < limit,
        "val_MAE": None if fixed else scores["MAE"],
        "val_RMSE": None if fixed else scores["RMSE"],
        "val_phys_MAE": None if fixed else scores["phys_MAE"],

        "val_phys_RMSE": None if fixed else scores["phys_RMSE"],
        "n_train": len(tr),
        "n_val": 0 if fixed else len(va),
        "n_train_subjects": len(torch.unique(sa)),
        "warmup_epochs": int(p["warm"]),
        "ppg_gate": float(model.ppg_gate.item()),
        "force_bins": serialize_bins(bins),
        "centered_support": support,
        "history": history
    }

# Define:
#
# L_main = subject_balanced_huber(y_hat, y)
# L_phys = subject_balanced_huber(spo2_phys, y)
# L_cent = centered_mse(spo2_phys, y, subject, force_bin)
# L_delta = mean(delta**2)
#
# Physical objective:
# L_P = L_phys + p["center"] * L_cent
#
# Residual objective:
# L_D = L_main + p["delta"] * L_delta
#
# Joint objective:
# L_J = L_D + p["phys"] * L_P

# Integration notes:
# - Physical warmup retains actual force, subject to mode masking.
# - Centered supervision applies only to spo2_phys.
# - Singleton groups contribute to both balanced Huber losses.
# - Singleton groups are excluded only from centered MSE.
# - CF force bins use round(F/0.2).
# - WF force bins use training-only quintiles.
# - One AdamW optimizer preserves separate parameter moments.
# - Frozen parameters receive no gradient or AdamW decay.
# - Validation uses native outputs without external [90,100] clipping.
# - Early stopping uses equal-subject validation RMSE.
# - Fixed-epoch refits never access validation rows.
# - No adaptive EMA or force dropout in this implementation.

# Assumptions and limitations:
# - Configuration keys are dataset, schedule and center.
# - Alternating performs two optimizer steps per post-warmup epoch;
#   joint performs one. Equal epochs do not mean equal update budgets.
# - Centered MSE uses equal eligible-group weighting.
# - Native model bounds are not overwritten.
# - Imported stable_init still assumes the CF sigmoid range [90,100].
#   If WF uses different physical bounds, stable_init must be adapted
#   to its native bounds before running WF experiments.
# - Existing ch5_nested.py must pass subject into fit_once.
# - Existing report helpers must not impose CF clipping on WF outputs.
# - Code has not been execution-tested.


def stable_init(model, raw, y):
    from ch5_fit_base import zero_last_linear


    zero_last_linear(model.base.delta_head)
    zero_last_linear(model.base.r_correction_mlp)


    lo = float(model.cfg.spo2_min)
    hi = float(model.cfg.spo2_max)


    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("Invalid native SpO2 bounds.")


    with torch.no_grad():
        alpha = nn.functional.softplus(model.base.alpha_raw) + 1e-6
        R_mean = raw[:, 4].mean()
        q = ((y.mean() - lo) / (hi - lo)).clamp(1e-6, 1 - 1e-6)
        beta = -torch.logit(q) - alpha * R_mean
        model.base.beta.copy_(beta.reshape_as(model.base.beta))

def train_epoch(model, optimizer, batch, epoch, p):
    if epoch < p["warm"]:
        info = optimization_step(
            model, optimizer, batch, p, "physical"
        )


        return {
            **info,
            "warmup": True,
            "training_stage": "physical_warmup",
            "n_optimizer_steps": 1
        }


    if p["schedule"] == "joint":
        stages = ("joint", "joint")
    elif p["schedule"] == "alternating":
        stages = ("physical", "residual")
    else:
        raise ValueError(f"Unknown schedule: {p['schedule']}")

    first = optimization_step(
        model, optimizer, batch, p, stages[0]
    )


    second = optimization_step(
        model, optimizer, batch, p, stages[1]
    )


    info = evaluate_losses(model, batch, p)


    info.update({
        "warmup": False,
        "training_stage": p["schedule"],
        "n_optimizer_steps": 2,
        "step1_loss": first["loss"],
        "step2_loss": second["loss"],
        "step1_grad_norm": first["grad_norm"],
        "step2_grad_norm": second["grad_norm"],
        "grad_norm": max(first["grad_norm"], second["grad_norm"])
    })

    if p["schedule"] == "alternating":
        info.update({
            "physical_step_loss": first["loss"],
            "residual_step_loss": second["loss"],
            "physical_grad_norm": first["grad_norm"],
            "residual_grad_norm": second["grad_norm"]
        })


    # Both schedules now have equal optimizer-step budgets.
    # Per-branch update counts still differ.
    # Native sigmoid sign convention is assumed unchanged.
    # Not execution-tested.
    return info


def compute_losses(model, raw, F, y, subject, force_bin, p):
    outputs = model(raw, F)
    pred, phys, delta = unpack_outputs(outputs, y)


    main = subject_balanced_huber(
        pred, y, subject, beta=p["beta"]
    )
    physical = subject_balanced_huber(
        phys, y, subject, beta=p["beta"]
    )


    # Subject-balanced delta penalty.
    inverse = subject_indices(subject, delta.device)
    n_subjects = int(inverse.max().item()) + 1
    delta_means, _ = group_mean(
        delta.reshape(-1).square(), inverse, n_subjects
    )
    delta_loss = delta_means.mean()

    # Deterministic centered losses with autograd preserved.
    flags = [(m, m.training) for m in model.modules()]
    model.eval()


    try:
        eval_outputs = model(raw, F)
        pred_eval, phys_eval, _ = unpack_outputs(eval_outputs, y)


        centered_phys = centered_mse(
            phys_eval, y, subject, force_bin
        )
        centered_final = centered_mse(
            pred_eval, y, subject, force_bin
        )
    finally:
        for module, flag in flags:
            module.training = flag

    return {
        "main": main,
        "physical": physical,
        "centered": centered_phys,
        "centered_phys": centered_phys,
        "centered_final": centered_final,
        "delta": delta_loss
    }




def stage_loss(losses, p, stage):
    physical = (
        losses["physical"]
        + p["center"] * losses["centered_phys"]
    )


    residual = (
        losses["main"]
        + p["center"] * losses["centered_final"]
        + p["delta"] * losses["delta"]
    )

    if stage == "physical":
        return physical


    if stage == "residual":
        return residual


    if stage == "joint":
        return residual + p["phys"] * physical


    raise ValueError(f"Unknown stage: {stage}")

from branch_losses import subject_indices, group_mean

def loss_diagnostics(losses, total, p):
    return {
        "loss": float(total.detach()),
        "data_loss": float(losses["main"].detach()),
        "phys_loss": float(losses["physical"].detach()),
        "centered_loss": float(losses["centered_phys"].detach()),
        "centered_phys_loss": float(losses["centered_phys"].detach()),
        "centered_final_loss": float(losses["centered_final"].detach()),
        "delta_loss": float(losses["delta"].detach()),
        "delta_RMS": float(losses["delta"].detach().sqrt()),
        "center_weight": float(p["center"]),
        "phys_weight": float(p["phys"]),
        "delta_weight": float(p["delta"])
    }

# Notes:
# - Both centered losses share p["center"].
# - Eval-mode forward preserves gradients during optimization.
# - No torch.no_grad() is introduced inside compute_losses.
# - Existing evaluate_losses() remains gradient-free.
# - Original module training flags are restored.
# - Delta penalty gives equal weight to every subject.
# - Singleton exclusion applies only to centered losses.
# - "centered" remains a backward-compatible physical-loss alias.
# - delta_RMS now represents subject-balanced RMS.
# - Optimizer-step budgets and parameter freezing remain unchanged.
# - Not execution-tested.


import weakref
from torch.nn.functional import smooth_l1_loss


from branch_losses import (
    subject_indices, subject_force_indices, validate_vectors
)


_GROUP_CACHE = {}




def tensor_signature(x):
    return (
        id(x), x.data_ptr(), x._version,
        tuple(x.shape), tuple(x.stride()),
        x.dtype, x.device
    )




def clear_group_cache():
    _GROUP_CACHE.clear()

@torch.no_grad()
def build_group_cache(subject, force_bin, device):
    s = subject_indices(subject, device)
    groups, g = subject_force_indices(subject, force_bin, device)


    validate_vectors(s, g)


    ns = int(s.max().item()) + 1
    ng = len(groups)


    sc = torch.bincount(s, minlength=ns)
    gc = torch.bincount(g, minlength=ng)


    return {
        "subject_inverse": s.detach(),
        "subject_counts": sc.detach(),
        "group_inverse": g.detach(),
        "group_counts": gc.detach(),
        "valid_groups": (gc >= 2).detach(),
        "has_valid_groups": bool((gc >= 2).any())
    }

def get_group_cache(subject, force_bin, device):
    key = (id(subject), id(force_bin), device)


    signature = (
        tensor_signature(subject),
        tensor_signature(force_bin)
    )


    entry = _GROUP_CACHE.get(key)


    if entry is not None:
        if (
            entry["subject_ref"]() is subject
            and entry["force_ref"]() is force_bin
            and entry["signature"] == signature
        ):
            return entry["groups"]


    groups = build_group_cache(subject, force_bin, device)

    def cleanup(ref):
        current = _GROUP_CACHE.get(key)


        if current is not None and (
            current["subject_ref"] is ref
            or current["force_ref"] is ref
        ):
            _GROUP_CACHE.pop(key, None)


    _GROUP_CACHE[key] = {
        "subject_ref": weakref.ref(subject, cleanup),
        "force_ref": weakref.ref(force_bin, cleanup),
        "signature": signature,
        "groups": groups
    }


    return groups

def cached_group_mean(values, inverse, counts):
    values = values.reshape(-1)


    sums = values.new_zeros(counts.numel()).scatter_add(
        0, inverse, values
    )


    return sums / counts.clamp_min(1).to(values.dtype)




def cached_subject_mean(values, cache):
    means = cached_group_mean(
        values,
        cache["subject_inverse"],
        cache["subject_counts"]
    )


    return means.mean()

def cached_huber(pred, y, cache, beta=1.0):
    pred = pred.reshape(-1)
    y = y.reshape(-1)


    losses = smooth_l1_loss(
        pred, y, beta=beta, reduction="none"
    )


    return cached_subject_mean(losses, cache)




def cached_centered_mse(pred, y, cache):
    error = pred.reshape(-1) - y.reshape(-1)


    if not cache["has_valid_groups"]:
        return pred.sum() * 0.0


    inverse = cache["group_inverse"]
    counts = cache["group_counts"]

    means = cached_group_mean(error, inverse, counts)
    centered = error - means[inverse]


    squared_means = cached_group_mean(
        centered.square(), inverse, counts
    )


    return squared_means[cache["valid_groups"]].mean()

def compute_losses(model, raw, F, y, subject, force_bin, p):
    cache = get_group_cache(subject, force_bin, raw.device)


    outputs = model(raw, F)
    pred, phys, delta = unpack_outputs(outputs, y)


    main = cached_huber(
        pred, y, cache, beta=p["beta"]
    )


    physical = cached_huber(
        phys, y, cache, beta=p["beta"]
    )


    delta_loss = cached_subject_mean(
        delta.reshape(-1).square(), cache
    )


    flags = [(m, m.training) for m in model.modules()]
    model.eval()

    try:
        eval_outputs = model(raw, F)


        pred_eval, phys_eval, _ = unpack_outputs(
            eval_outputs, y
        )


        centered_phys = cached_centered_mse(
            phys_eval, y, cache
        )


        centered_final = cached_centered_mse(
            pred_eval, y, cache
        )


    finally:
        for module, flag in flags:
            module.training = flag

    return {
        "main": main,
        "physical": physical,
        "centered": centered_phys,
        "centered_phys": centered_phys,
        "centered_final": centered_final,
        "delta": delta_loss
    }
