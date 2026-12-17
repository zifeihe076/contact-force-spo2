# recent_models.py
import torch
from torch import nn


class FCN(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (2, 8, 8, 16, 24, 32, 48, 1)
        layers = []

        for i, (cin, cout) in enumerate(zip(widths[:-1], widths[1:])):
            layers.append(nn.Conv1d(cin, cout, kernel_size=3, padding=0))
            if i < len(widths)-2:
                layers.append(nn.ReLU())
            if i < 2:
                layers.append(nn.MaxPool1d(kernel_size=2, stride=2))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (2, 150):
            raise ValueError("Expected input shape (N,2,150)")

        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        x = (x-mean)/std.clamp_min(1e-6)

        return self.net(x).mean(dim=-1).squeeze(1)

# Append to recent_models.py
import numpy as np
from scipy.fft import dct


class SepConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv1d(cin, cin, 3, padding=1, groups=cin),
            nn.Conv1d(cin, cout, 1),
            nn.ReLU())


class DCT(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [
            SepConv(2, 4),
            SepConv(4, 6),
            nn.Conv1d(6, 8, 3, padding=1),
            nn.ELU()]
        widths = (8, 8, 12, 16, 24, 1)
        kernels = (3, 7, 5, 3, 1)

        for i, k in enumerate(kernels):
            layers.append(nn.Conv1d(widths[i], widths[i+1], k))
            if i < len(kernels)-1:
                layers.append(nn.ELU())

        self.net = nn.Sequential(*layers)

        basis = dct(np.eye(150), type=2, norm="ortho", axis=0)
        self.register_buffer(
            "basis", torch.tensor(basis[3:100], dtype=torch.float32))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (2, 150):
            raise ValueError("Expected input shape (N,2,150)")

        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        x = (x-mean)/std.clamp_min(1e-6)

        z = x @ self.basis.to(dtype=x.dtype).T
        return self.net(z).mean(dim=-1).squeeze(1)
