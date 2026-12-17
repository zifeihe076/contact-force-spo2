# Chrome-authored conversion, applied after the native initialization.
from types import MethodType
import torch
from torch import nn
from torch.nn import functional as F

def convert(model):
    base = model.base
    cfg = base.cfg
    for name in ("r_correction_mlp", "alpha_raw", "beta"):
        if not hasattr(base, name):
            raise AttributeError(f"Missing physical component: {name}")
    lo, hi = float(cfg.spo2_min), float(cfg.spo2_max)
    if not lo < hi:
        raise ValueError("Invalid SpO2 bounds")
    if hasattr(base, "phys_mlp"):
        base.phys_mlp._forward_hooks.clear()
    for name in ("phys_mlp", "residual_fusion", "delta_head"):
        if hasattr(base, name):
            delattr(base, name)
    base.force_mlp = nn.Identity()
    def physics_forward(self, seg_wave, phys, contact_force, phys_raw, contact_force_raw):
        r_raw = phys_raw[:, 4].reshape(-1)
        force = contact_force_raw.reshape(-1)
        r_input = torch.stack((r_raw, force), dim=1)
        correction = self.r_correction_mlp(r_input).reshape(-1)
        r_corr = r_raw + correction
        alpha = F.softplus(self.alpha_raw) + 1e-6
        beta = self.beta
        spo2_phys = (lo + (hi - lo) * torch.sigmoid(-(alpha * r_corr + beta))).reshape(-1)
        return {"r_raw": r_raw, "r_corr": r_corr, "spo2_phys": spo2_phys,
                "delta": torch.zeros_like(spo2_phys), "y": spo2_phys}
    base.forward = MethodType(physics_forward, base)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != 339:
        raise ValueError(f"Expected 339 parameters, found {n_params}")
    return model
