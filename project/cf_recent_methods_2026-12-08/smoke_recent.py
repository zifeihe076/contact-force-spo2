# smoke_recent.py
import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import recent_data as rd
import recent_features as rf
import recent_gpr as rg
import train_cf as tc


def require(condition, message):
    if not condition:
        raise ValueError(message)

def smoke_data(path):
    raw, y, s, ids = rd.load(path)
    require(raw.shape == (1620, 2, 150), "Invalid waveform shape")
    require(len(y) == len(s) == len(ids) == 1620, "Metadata mismatch")
    require(len(np.unique(s)) == 9, "Subject count mismatch")
    require(np.isfinite(raw).all(), "Nonfinite waveforms")

    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(y, z["SpO2_mean"].reshape(-1))
        np.testing.assert_array_equal(s, z["Sub"].reshape(-1))
        expected = z["row_id"].reshape(-1) if "row_id" in z else np.arange(1620)
        np.testing.assert_array_equal(ids, expected)

    X, names = rf.extract(raw)
    require(X.shape == (1620, 82), "Feature shape mismatch")
    require(len(set(names)) == 82, "Feature name mismatch")
    require(np.isfinite(X).all(), "Nonfinite features")

    print(f"PASS loading: {raw.shape}, 9 subjects")
    print(f"PASS features: {X.shape}")
    return names

def synthetic_data():
    rng = np.random.default_rng(2026)
    X = rng.normal(size=(48, 82))
    y = 95.+X[:, 0]-.5*X[:, 1]+rng.normal(0, .1, 48)
    mask = np.ones(48, dtype=bool)

    return dict(
        ids=np.arange(48),
        subject=np.repeat(np.arange(4), 12),
        y=y, X={rg.MODEL: X},
        common=mask.copy(),
        valid_acdc=mask.copy(),
        valid_lit=mask.copy())

def verify_gpr(estimator, data, tr, te, params):
    X = data["X"][rg.MODEL]
    scaler = estimator.named_steps["scaler"]
    selector = estimator.named_steps["selector"]
    gpr = estimator.named_steps["regressor"]
    k = 82 if params["k"] == "all" else params["k"]

    np.testing.assert_allclose(scaler.mean_, X[tr].mean(axis=0))
    require(selector.get_support().sum() == k, "Selection mismatch")
    require(gpr.X_train_.shape == (len(tr), k), "Training shape mismatch")
    require(gpr.n_restarts_optimizer == 0, "Unexpected optimizer restarts")

    np.testing.assert_allclose(
        gpr.kernel.k1.k2.length_scale, np.sqrt(k))

    require(np.isfinite(gpr.log_marginal_likelihood_value_),
            "Nonfinite marginal likelihood")

    raw = tc.predict_partition(estimator, data, rg.MODEL, te, raw=True)
    clipped = tc.predict_partition(estimator, data, rg.MODEL, te)
    require(np.isfinite(raw).all(), "Nonfinite predictions")
    np.testing.assert_array_equal(clipped, np.clip(raw, 90., 100.))

def smoke_gpr(names):
    rg.configure(tc)
    tc.FEATURE_NAMES[rg.MODEL] = list(names)
    data = synthetic_data()
    tr, te = np.arange(36), np.arange(36, 48)
    grid = tc.parameter_grid(rg.MODEL)

    require(len(grid) == 4, "Expected four candidates")

    for params in grid:
        estimator = tc.fit_partition(data, rg.MODEL, params, tr)
        verify_gpr(estimator, data, tr, te, params)

        gpr = estimator.named_steps["regressor"]
        print(f"PASS GPR {params}: {gpr.kernel_}", flush=True)

def smoke_poisoned_labels():
    data = synthetic_data()
    tr, te = np.arange(36), np.arange(36, 48)
    params = dict(k=11, kernel="RBF")

    a = tc.fit_partition(data, rg.MODEL, params, tr)
    poisoned = dict(data, y=data["y"].copy())
    poisoned["y"][te] = np.nan
    b = tc.fit_partition(poisoned, rg.MODEL, params, tr)

    np.testing.assert_array_equal(
        a.named_steps["selector"].get_support(),
        b.named_steps["selector"].get_support())

    X = data["X"][rg.MODEL][te]
    np.testing.assert_allclose(a.predict(X), b.predict(X), atol=1e-10, rtol=0.)
    print("PASS poisoned held-out labels")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=Path, required=True)
    args = parser.parse_args()

    with threadpool_limits(limits=1):
        names = smoke_data(args.npz)
        smoke_gpr(names)
        smoke_poisoned_labels()

    print("All recent GPR smoke checks passed.")


if __name__ == "__main__":
    main()
