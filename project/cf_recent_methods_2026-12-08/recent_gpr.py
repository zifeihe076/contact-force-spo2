# recent_gpr.py
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel, RBF, Matern, WhiteKernel)

MODEL = "GPR_2023"
GRID = [
    dict(k=k, kernel=kernel)
    for k in (11, "all")
    for kernel in ("RBF", "Matern")
]


def make_kernel(name, n_features):
    length = float(np.sqrt(n_features))

    if name == "RBF":
        base = RBF(length_scale=length)
    elif name == "Matern":
        base = Matern(length_scale=length, nu=1.5)
    else:
        raise ValueError(f"Unknown kernel: {name}")

    return ConstantKernel(1.) * base + WhiteKernel(1.)

def make_gpr(p, n_features):
    selected = n_features if p["k"] == "all" else int(p["k"])

    return Pipeline([
        ("scaler", StandardScaler()),
        ("selector", SelectKBest(score_func=f_regression, k=p["k"])),
        ("regressor", GaussianProcessRegressor(
            kernel=make_kernel(p["kernel"], selected),
            alpha=1e-8,
            normalize_y=True,
            optimizer="fmin_l_bfgs_b",
            n_restarts_optimizer=0,
            random_state=2026))
    ])

def fit_gpr(tc, data, idx, p):
    idx = np.asarray(idx, dtype=np.int64)
    tc.require(len(idx) > 0, "Empty training partition")
    tc.require(len(np.unique(idx)) == len(idx), "Duplicate training rows")
    tc.require(data["common"][idx].all(), "Invalid training rows")

    X = data["X"][MODEL][idx]
    y = data["y"][idx]

    tc.require(np.isfinite(X).all(), "Nonfinite training features")
    tc.require(np.isfinite(y).all(), "Nonfinite training labels")
    tc.require(p["k"] == "all" or p["k"] <= X.shape[1],
               "Insufficient features")

    estimator = make_gpr(p, X.shape[1])
    estimator.fit(X, y)

    verify_fit(tc, estimator, X, y, p)
    return estimator

def verify_fit(tc, estimator, X, y, p):
    scaler = estimator.named_steps["scaler"]
    selector = estimator.named_steps["selector"]
    gpr = estimator.named_steps["regressor"]

    np.testing.assert_allclose(scaler.mean_, X.mean(axis=0))
    np.testing.assert_allclose(scaler.var_, X.var(axis=0), atol=1e-10)

    scaled = scaler.transform(X)
    scores, _ = f_regression(scaled, y)
    np.testing.assert_allclose(selector.scores_, scores)

    expected = X.shape[1] if p["k"] == "all" else p["k"]
    tc.require(selector.get_support().sum() == expected,
               "Selected feature count mismatch")
    tc.require(len(gpr.X_train_) == len(y), "Training coverage mismatch")
    tc.require(np.isfinite(gpr.log_marginal_likelihood_value_),
               "Nonfinite marginal likelihood")

def configure(tc):
    original_grid = tc.parameter_grid
    original_fit = tc.fit_partition

    def parameter_grid(model):
        if model == MODEL:
            return [dict(p) for p in GRID]
        return original_grid(model)

    def fit_partition(data, model, params, train):
        if model == MODEL:
            return fit_gpr(tc, data, train, params)
        return original_fit(data, model, params, train)

    tc.MODELS = (MODEL,)
    tc.parameter_grid = parameter_grid
    tc.fit_partition = fit_partition
    return tc
