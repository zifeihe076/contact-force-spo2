# recent_data.py
import numpy as np
from scipy.signal import resample_poly

N, T, FS, TARGET_FS = 1620, 1250, 250, 30


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        red = z["red_segments"].astype(np.float64)
        ir = z["ir_segments"].astype(np.float64)
        y = z["SpO2_mean"].reshape(-1)
        s = z["Sub"].reshape(-1)
        fs = float(z["fs"].item())
        ids = z["row_id"].reshape(-1) if "row_id" in z else np.arange(N)

    require(red.shape == ir.shape == (N, T), "Invalid segment shape")
    require(fs == FS, "Expected 250 Hz")
    require(len(y) == len(s) == len(ids) == N, "Metadata length mismatch")
    require(np.isfinite(s).all(), "Invalid subject IDs")
    require(len(np.unique(s)) == 9, "Expected 9 subjects")
    require(np.isfinite(y).all(), "Nonfinite labels")
    require(np.isfinite(ids).all(), "Invalid row IDs")
    require(len(np.unique(ids)) == N, "Duplicate row IDs")

    raw = np.stack([red, ir], axis=1)
    require(np.isfinite(raw).all(), "Nonfinite input signals")

    raw = resample_poly(raw, up=3, down=25, axis=-1, padtype="line")
    raw = raw.astype(np.float32)

    require(raw.shape == (N, 2, 150), "Invalid resampled shape")
    require(np.isfinite(raw).all(), "Nonfinite resampled signals")

    return raw, y, s, ids


# Channel order: red, IR.
# Resampling: 250 Hz × 3/25 = 30 Hz.
# Each 5-second window is resampled independently.
# Original row order, labels, subjects and IDs are preserved.
# No normalization, filtering beyond resampling, or row removal.
# Nonfinite signals cause rejection rather than imputation.
