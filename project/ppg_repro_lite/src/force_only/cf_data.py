# cf_data.py
import numpy as np


FEATURE_NAMES = ("ACir", "DCir", "ACred", "DCred", "R")
REQUIRED_KEYS = (
    "phys_feat_segments",
    "Sub",
    "contact_force_mean",
    "SpO2_mean"
)




def load_cf(path):
    with np.load(path, allow_pickle=False) as data:
        missing = set(REQUIRED_KEYS) - set(data.files)
        if missing:
            raise KeyError(f"Missing NPZ keys: {sorted(missing)}")


        raw = np.asarray(data["phys_feat_segments"], dtype=np.float64)
        force = np.asarray(data["contact_force_mean"], dtype=np.float64)
        y = np.asarray(data["SpO2_mean"], dtype=np.float64)
        subject = np.asarray(data["Sub"], dtype=np.float64)

    force = force.reshape(-1)
    y = y.reshape(-1)
    subject = subject.reshape(-1)


    if raw.ndim != 2 or raw.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"Expected raw shape (N, 5), got {raw.shape}")


    n = raw.shape[0]


    if n == 0:
        raise ValueError("Empty CF dataset.")


    if not len(force) == len(y) == len(subject) == n:
        raise ValueError("Inconsistent sample counts.")


    for name, arr in [
        ("raw", raw), ("force", force),
        ("y", y), ("subject", subject)
    ]:
        if not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite values in {name}.")

    if not np.equal(subject, np.floor(subject)).all():
        raise ValueError("Expected integer-valued subject IDs.")


    subject = subject.astype(np.int64)
    row_id = np.arange(n, dtype=np.int64)


    return raw, force, y, subject, row_id



# cf_data.py
# Add optical coordinate names.


EPS = 1e-8


OPTICAL_NAMES = (
    "logR",
    "logq_mean",
    "logDC_diff",
    "logDC_mean"
)




def optical_coords(raw):
    raw = np.asarray(raw, dtype=np.float64)


    if raw.ndim != 2 or raw.shape[1] != 5:
        raise ValueError(f"Expected shape (N, 5), got {raw.shape}")


    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite raw optical features.")

    ACir, DCir, ACred, DCred, R = raw.T


    qir = ACir / (np.abs(DCir) + EPS)
    qred = ACred / (np.abs(DCred) + EPS)


    logR = np.log(np.abs(R) + EPS)
    logqir = np.log(np.abs(qir) + EPS)
    logqred = np.log(np.abs(qred) + EPS)
    logDCir = np.log(np.abs(DCir) + EPS)
    logDCred = np.log(np.abs(DCred) + EPS)


    coords = np.column_stack([
        logR,
        (logqred + logqir) / 2,
        logDCred - logDCir,
        (logDCred + logDCir) / 2
    ])


    if not np.isfinite(coords).all():
        raise ValueError("Nonfinite optical coordinates.")


    return coords
