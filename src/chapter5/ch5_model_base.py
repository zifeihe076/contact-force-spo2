# ch5_model.py
import torch
from torch import nn


from ch5_core import make_base


MODES = ("full", "no_force", "force_only")
EPS = 1e-8




class Ch5Model(nn.Module):
    def __init__(self, trainer, raw, F, seed=2026,
                 mode="full", norm_corr=True):
        super().__init__()


        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")


        self.mode = mode
        self.norm_corr = bool(norm_corr)
        self.cfg, self.base = make_base(trainer, seed)

        raw = torch.as_tensor(raw, dtype=torch.float32).detach()
        F = torch.as_tensor(F, dtype=torch.float32).detach().reshape(-1, 1)


        self._validate_inputs(raw, F)


        self.register_buffer("phys_mean", raw.mean(dim=0))
        self.register_buffer(
            "phys_std", raw.std(dim=0, unbiased=False).clamp_min(EPS)
        )
        self.register_buffer("force_mean", F.mean(dim=0))
        self.register_buffer(
            "force_std", F.std(dim=0, unbiased=False).clamp_min(EPS)
        )


        self._corr_handle = None


        if self.norm_corr:
            self._corr_handle = (
                self.base.r_correction_mlp.register_forward_pre_hook(
                    self._normalize_correction
                ))

    @staticmethod
    def _validate_inputs(raw, F):
        if raw.ndim != 2 or raw.shape[1] != 5:
            raise ValueError("Expected raw features of shape (N, 5).")


        if F.ndim != 2 or F.shape[1] != 1:
            raise ValueError("Expected force of shape (N, 1).")


        if len(raw) != len(F) or len(raw) == 0:
            raise ValueError("Invalid sample counts.")


        if not torch.isfinite(raw).all():
            raise ValueError("Nonfinite physical features.")


        if not torch.isfinite(F).all():
            raise ValueError("Nonfinite force values.")

    def _normalize_correction(self, module, inputs):
        # Assumes correction MLP receives raw [R, F].
        x = inputs[0]


        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError("Expected correction input [R, F].")


        R = (x[:, 0:1] - self.phys_mean[4]) / self.phys_std[4]
        F = (x[:, 1:2] - self.force_mean) / self.force_std


        normalized = torch.cat([R, F], dim=1)


        return (normalized, *inputs[1:])

    def prepare_inputs(self, raw, F):
        raw = torch.as_tensor(
            raw, dtype=self.phys_mean.dtype,
            device=self.phys_mean.device
        )


        F = torch.as_tensor(
            F, dtype=self.force_mean.dtype,
            device=self.force_mean.device
        ).reshape(-1, 1)


        self._validate_inputs(raw, F)


        if self.mode == "no_force":
            F = self.force_mean.expand_as(F)


        elif self.mode == "force_only":
            raw = self.phys_mean.expand_as(raw)


        return raw, F

    def forward(self, raw, F):
        phys_raw, contact_force_raw = self.prepare_inputs(raw, F)


        phys = (phys_raw - self.phys_mean) / self.phys_std


        contact_force = (
            contact_force_raw - self.force_mean
        ) / self.force_std


        seg_wave = phys.new_zeros((len(phys), 2, 8))


        return self.base(
            seg_wave,
            phys,
            contact_force,
            phys_raw,
            contact_force_raw
        )

# Input masking protocol:
#
# full:
#   All physical features and force retained.
#
# no_force:
#   F_raw = training mean F; normalized F = 0.
#
# force_only:
#   phys_raw = training mean physical features; normalized phys = 0.
#
# norm_corr=True:
#   Standardize R and F only at r_correction_mlp input.
#
# norm_corr=False:
#   Preserve original correction MLP inputs.
#
# Raw R used elsewhere in the physical model remains unnormalized.

# Assumptions and limitations:
# - Raw feature order: ACir, DCir, ACred, DCred, R.
# - Correction MLP receives exactly [raw R, raw F], in that order.
# - The correction input assumption requires trainer verification.
# - Normalization uses population SD with an EPS floor.
# - Constructor raw/F must contain outer/inner training rows only.
# - No output hooks, layer replacement or parameter freezing.
# - Mean masking preserves architecture and parameter count.
# - Masked branches can still produce learned constant outputs.
# - Original forward outputs are returned unchanged.
# - Code has not been execution-tested.
