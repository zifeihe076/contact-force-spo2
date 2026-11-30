# literature_losses.py
import math


import torch
from torch.nn.functional import relu


N_PROBES = 64
LOG_STEP = 0.01


ACRED_INDEX = 2
R_INDEX = 4

def probe_indices(n, device=None):
    if n <= 0:
        raise ValueError("Empty training batch.")


    k = min(N_PROBES, n)


    indices = torch.linspace(
        0, n - 1, steps=k,
        dtype=torch.float64, device=device
    ).round().long()


    if indices.unique().numel() != k:
        raise RuntimeError("Duplicate probe indices.")


    return indices

def select_probes(raw, F):
    if raw.ndim != 2 or raw.shape[1] != 5:
        raise ValueError("Expected raw physical features of shape (N, 5).")


    if F.shape != (len(raw), 1):
        raise ValueError("Expected force of shape (N, 1).")


    if not torch.isfinite(raw).all() or not torch.isfinite(F).all():
        raise ValueError("Nonfinite training inputs.")


    indices = probe_indices(len(raw), raw.device)


    return raw[indices], F[indices], indices

def perturb_log_R(raw, step):
    if not math.isfinite(step):
        raise ValueError("Nonfinite perturbation step.")


    scale = raw.new_ones(1, 5)
    factor = math.exp(step)


    scale[0, ACRED_INDEX] = factor
    scale[0, R_INDEX] = factor


    return raw * scale




def native_range(model):
    lo = float(model.cfg.spo2_min)
    hi = float(model.cfg.spo2_max)


    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        raise ValueError("Invalid native SpO2 bounds.")


    return hi - lo

def paired_slopes(model, raw, F):
    flags = [(module, module.training) for module in model.modules()]
    model.eval()


    try:
        plus = model(perturb_log_R(raw, LOG_STEP), F)
        minus = model(perturb_log_R(raw, -LOG_STEP), F)


        slopes = {}


        for key in ("y", "spo2_phys"):
            a = plus[key].reshape(-1)
            b = minus[key].reshape(-1)


            if a.numel() != len(raw) or b.numel() != len(raw):
                raise ValueError(f"Invalid output shape: {key}")


            slopes[key] = (a - b) / (2.0 * LOG_STEP)

            if not torch.isfinite(slopes[key]).all():
                raise ValueError(f"Nonfinite slope: {key}")


        return slopes


    finally:
        for module, flag in flags:
            module.training = flag

def positive_slope_penalty(slope, spo2_range):
    normalized = slope / spo2_range


    return relu(normalized).square().mean()




def literature_losses(model, raw, F):
    probe_raw, probe_F, indices = select_probes(raw, F)
    slopes = paired_slopes(model, probe_raw, probe_F)


    span = native_range(model)


    return {
        "mono_final": positive_slope_penalty(slopes["y"], span),
        "mono_phys": positive_slope_penalty(slopes["spo2_phys"], span),
        "slope_final": slopes["y"],
        "slope_phys": slopes["spo2_phys"],
        "probe_indices": indices,
        "n_probes": len(indices)
    }

@torch.no_grad()
def slope_diagnostics(slope, span, prefix):
    normalized = slope / span


    return {
        f"{prefix}_slope_mean": float(slope.mean()),
        f"{prefix}_slope_abs_mean": float(slope.abs().mean()),
        f"{prefix}_slope_min": float(slope.min()),
        f"{prefix}_slope_max": float(slope.max()),
        f"{prefix}_positive_fraction": float((slope > 0).float().mean()),
        f"{prefix}_positive_mean": float(relu(slope).mean()),
        f"{prefix}_normalized_slope_RMS": float(
            normalized.square().mean().sqrt()
        ),
        f"{prefix}_mono_loss": float(
            positive_slope_penalty(slope, span)
        )
    }

@torch.no_grad()
def literature_diagnostics(model, losses):
    span = native_range(model)


    return {
        "mono_n_probes": losses["n_probes"],
        "mono_log_step": LOG_STEP,
        "mono_native_range": span,
        **slope_diagnostics(losses["slope_final"], span, "final"),
        **slope_diagnostics(losses["slope_phys"], span, "phys")
    }

def literature_stage_loss(losses, stage):
    if stage == "physical":
        return losses["mono_phys"]


    if stage == "residual":
        return losses["mono_final"]


    if stage == "joint":
        return losses["mono_final"] + losses["mono_phys"]


    raise ValueError(f"Unknown training stage: {stage}")

# Integration notes and limitations:
# - Caller must supply outer/inner training rows exclusively.
# - Probe selection depends on the original training-row order.
# - Probes are deterministic, not necessarily subject-balanced.
# - Both physical and final penalties are returned separately.
# - Squared hinge is chosen to penalize larger violations more strongly.
# - No loss weight is imposed inside this module.
# - Existing requires_grad flags remain unchanged.
# - Native normalization buffers and model bounds remain unchanged.
# - No detach or no_grad is applied to the training penalty.
# - Diagnostics alone are detached from autograd.
# - Force-only models should produce zero optical sensitivity.
# - Final-output clamping can conceal monotonicity violations.
# - Zero slope is permitted; optical responsiveness is not guaranteed.
# - Local monotonicity does not establish global monotonicity,
#   physiological validity or causal force correction.
# - Code has not been execution-tested.
