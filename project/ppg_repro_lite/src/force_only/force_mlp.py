# force_mlp.py
import math


import torch
from torch import nn


EPS = 1e-8
DROPOUT = 0.2


# Verify WF bounds against the original WF trainer.
NATIVE_BOUNDS = {
    "cf": (90.0, 100.0),
    "wf": (85.0, 100.0)
}

class ForceMLP(nn.Module):
    def __init__(self, F_train, mean_y, dataset, width):
        super().__init__()


        if dataset not in NATIVE_BOUNDS:
            raise ValueError(f"Unknown dataset: {dataset}")


        if not isinstance(width, int) or width <= 0:
            raise ValueError("Invalid hidden width.")


        F = torch.as_tensor(
            F_train, dtype=torch.float32
        ).detach().reshape(-1, 1)


        if not F.numel() or not torch.isfinite(F).all():
            raise ValueError("Invalid training force.")


        if not math.isfinite(float(mean_y)):
            raise ValueError("Invalid training mean label.")

        self.dataset = dataset
        self.width = width
        self.spo2_min, self.spo2_max = NATIVE_BOUNDS[dataset]


        self.register_buffer(
            "force_mean", F.mean(dim=0).clone()
        )
        self.register_buffer(
            "force_std", F.std(dim=0, unbiased=False).clamp_min(EPS)
        )


        self.net = nn.Sequential(
            nn.Linear(1, width),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(width, 1)
        )


        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, float(mean_y))

    def forward(self, F):
        if F.ndim == 1:
            F = F.unsqueeze(-1)


        if F.ndim != 2 or F.shape[1] != 1:
            raise ValueError("Expected force shape (N, 1).")


        if not torch.isfinite(F).all():
            raise ValueError("Nonfinite force input.")


        F = F.to(self.force_mean)
        normalized = (F - self.force_mean) / self.force_std


        y_raw = self.net(normalized)


        return y_raw.clamp(self.spo2_min, self.spo2_max)

# Implementation notes:
# - Force-only architecture: 1 -> width -> 1.
# - Trainable parameter count: 3 * width + 1.
# - Force normalization uses training rows exclusively.
# - Population standard deviation with floor 1e-8.
# - Normalization buffers are saved in state_dict.
# - Initial predictions equal mean_y within native bounds.
# - Caller must calculate mean_y from training labels only.
# - Dropout is disabled automatically in eval mode.
# - Returns prediction tensor of shape (N, 1).
# - No PPG inputs, physical branch or residual branch.
# - CF bounds are confirmed; WF bounds (70, 100) are assumed
#   and must be verified against the native WF configuration.
# - Code has not been execution-tested.
