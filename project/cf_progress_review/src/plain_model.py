import torch
from torch import nn


class PlainMLP(nn.Module):
    def __init__(self, Xtrain, ytrain):
        super().__init__()

        Xtrain = torch.as_tensor(Xtrain, dtype=torch.float32).detach()
        ytrain = torch.as_tensor(ytrain, dtype=torch.float32).detach()

        if Xtrain.ndim != 2 or Xtrain.shape[1] != 6:
            raise ValueError("Expected Xtrain shape (N, 6).")

        if not len(Xtrain) or ytrain.numel() != len(Xtrain):
            raise ValueError("Invalid training data size.")

        if not torch.isfinite(Xtrain).all() or not torch.isfinite(ytrain).all():
            raise ValueError("Nonfinite training data.")

        self.register_buffer(
            "x_mean", Xtrain.mean(dim=0, keepdim=True)
        )
        self.register_buffer(
            "x_std",
            Xtrain.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-8)
        )

        self.net = nn.Sequential(
            nn.Linear(6, 112),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(112, 112),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(112, 1)
        )

        nn.init.zeros_(self.net[-1].weight)

        # Clamp probability to avoid infinite logits at native bounds.
        q = ((ytrain.mean() - 90.0) / 10.0).clamp(1e-6, 1 - 1e-6)
        nn.init.constant_(self.net[-1].bias, torch.logit(q).item())

    def forward(self, X):
        if X.ndim != 2 or X.shape[1] != 6:
            raise ValueError("Expected X shape (N, 6).")

        X = X.to(self.x_mean)
        X = (X - self.x_mean) / self.x_std

        return 90.0 + 10.0 * torch.sigmoid(self.net(X))

# Architecture: 6 -> 112 -> 112 -> 1.
# Trainable parameters: 13,553.
# Normalization: training-only population mean/std.
# Initialization: training-row label mean, not subject-balanced mean.
# Initial predictions approximate ytrain.mean() within native bounds.
# Output shape: (N, 1).
# Code has not been execution-tested.
