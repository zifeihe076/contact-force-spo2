# rbf_force_core.py
import numpy as np
from sklearn.cluster import KMeans
from scipy.optimize import minimize

KINDS = ("no_force", "force_mean", "force_dynamics", "staged")
N_CENTERS = 12
SEED = 2026
EPS = 1e-8
HUBER_DELTA = 0.01
CENTER_WEIGHT = 0.0
MAX_ITER = 1000
TOL = 1e-9
GRAD_TOL = 1e-8
LBFGS_MAX_ITER = 3000
LBFGS_MAX_FUN = 30000


def validate(raw, F):
    raw = np.asarray(raw, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 5:
        raise ValueError("Expected raw Nx5")
    if F.shape != (len(raw), 2):
        raise ValueError("Expected F Nx2: mean force and force SD")
    if not len(raw) or not np.isfinite(raw).all() or not np.isfinite(F).all():
        raise ValueError("Empty or nonfinite inputs")
    if np.any(raw[:, 4] <= 0):
        raise ValueError("Log-R requires strictly positive R")
    if np.any(F[:, 1] < 0):
        raise ValueError("Force SD must be nonnegative")
    return raw, F


def optical_features(raw):
    logs = np.log(np.maximum(np.abs(raw[:, :4]), EPS))
    return np.column_stack([logs, np.log(raw[:, 4])])


def subject_weights(subject):
    _, inv, counts = np.unique(
        subject, return_inverse=True, return_counts=True)
    w = 1.0/counts[inv]
    return w/w.sum()


def weighted_stats(x, w):
    mean = np.average(x, axis=0, weights=w)
    sd = np.sqrt(np.average((x-mean)**2, axis=0, weights=w))
    return mean, np.where(sd > EPS, sd, 1.0)


def squared_distances(x, centers):
    x, centers = np.asarray(x), np.asarray(centers)
    return np.sum((x[:, None, :]-centers[None, :, :])**2, axis=2)


def rbf(x, centers, width):
    return np.exp(-squared_distances(x, centers)/(2.*width**2))


def fit_centers(z, w):
    if len(np.unique(z, axis=0)) < N_CENTERS:
        raise ValueError("Fewer than 12 distinct training optical vectors")

    km = KMeans(
        n_clusters=N_CENTERS,
        random_state=SEED,
        n_init=1,
        max_iter=100,
        algorithm="lloyd"
    )
    km.fit(z, sample_weight=w)
    centers = km.cluster_centers_

    if len(np.unique(centers, axis=0)) != N_CENTERS:
        raise ValueError("Duplicate RBF centers")

    d = np.sqrt(squared_distances(centers, centers))
    distances = d[np.triu_indices(N_CENTERS, k=1)]
    positive = distances[distances > EPS]
    if not len(positive):
        raise ValueError("Degenerate RBF centers")

    return centers, float(np.median(positive))


def design(raw, F, model):
    z = (optical_features(raw)-model["optical_mean"])/model["optical_scale"]
    zf = (F-model["F_mean"])/model["F_scale"]
    phi = rbf(z, model["centers"], model["rbf_width"])
    Xo = np.column_stack([np.ones(len(raw)), z, phi])
    fm, fs = zf[:, 0], zf[:, 1]

    kind = model["kind"]
    if kind == "no_force":
        Xf = np.empty((len(raw), 0))
    elif kind == "force_mean":
        Xf = np.column_stack([fm, fm**2, fm[:, None]*phi])
    elif kind in ("force_dynamics", "staged"):
        Xf = np.column_stack([
            fm, fm**2, fm[:, None]*phi,
            fs, fs**2, fm*fs, fs[:, None]*phi
        ])
    else:
        raise ValueError(f"Unknown model kind: {kind}")

    return Xo, Xf


def huber_loss(e):
    a = np.abs(e)
    return np.where(a <= HUBER_DELTA, 0.5*e**2,
                    HUBER_DELTA*(a-0.5*HUBER_DELTA))


def huber_weights(e):
    return np.minimum(
        1.0, HUBER_DELTA/np.maximum(np.abs(e), EPS))


def huber_objective_gradient(b, X, target, w, lam, penalty):
    e = X@b-target
    psi = np.clip(e, -HUBER_DELTA, HUBER_DELTA)
    loss = float(np.sum(w*huber_loss(e))
                 + 0.5*lam*np.sum(penalty*b**2))
    grad = X.T@(w*psi)+lam*penalty*b
    if not np.isfinite(loss) or not np.isfinite(grad).all():
        raise RuntimeError("Nonfinite Huber objective or gradient")
    return loss, grad


def gradient_norm(grad):
    return float(np.max(np.abs(grad))) if grad.size else 0.


def robust_fit(X, target, w, lam, penalty):
    n = X.shape[1]
    penalty = np.asarray(penalty, dtype=np.float64)

    def objective(b):
        return huber_objective_gradient(b, X, target, w, lam, penalty)

    def finish(b, method, iterations, initial_loss, **extra):
        loss, grad = objective(b)
        norm = gradient_norm(grad)
        if norm > GRAD_TOL:
            raise RuntimeError(
                f"{method} optimality failed: gradient_inf={norm:.3e}, "
                f"tolerance={GRAD_TOL:.3e}")
        return b, dict(
            iterations=iterations, converged=True, solver=method,
            initial_objective=initial_loss, objective=loss,
            gradient_inf=norm, gradient_tolerance=GRAD_TOL,
            optimality_verified=True, **extra)

    if n == 0:
        b = np.empty(0)
        return finish(b, "empty", 0, objective(b)[0],
                      fallback_used=False)

    P = np.diag(np.sqrt(lam*penalty))

    def solve(weights):
        sw = np.sqrt(weights)
        A = np.vstack([sw[:, None]*X, P])
        rhs = np.concatenate([sw*target, np.zeros(n)])
        return np.linalg.lstsq(A, rhs, rcond=None)[0]

    coef = solve(w)
    initial_loss, grad = objective(coef)
    loss = initial_loss
    fallback_reason = "irls_iteration_cap"
    iteration = 0

    if gradient_norm(grad) <= GRAD_TOL:
        return finish(coef, "irls", 0, initial_loss,
                      fallback_used=False)

    for iteration in range(1, MAX_ITER+1):
        weights = w*huber_weights(X@coef-target)
        new = solve(weights)
        new_loss, new_grad = objective(new)

        if new_loss > loss+1e-12*max(1., abs(loss)):
            fallback_reason = "irls_objective_increase"
            break

        change = np.linalg.norm(new-coef)
        scale = 1.+np.linalg.norm(coef)
        coef, loss, grad = new, new_loss, new_grad

        if gradient_norm(grad) <= GRAD_TOL:
            return finish(coef, "irls", iteration, initial_loss,
                          fallback_used=False)

        if change <= TOL*scale:
            fallback_reason = "irls_stagnation"
            break

    # Continue optimizing exactly the same objective from the IRLS solution.
    fallback_loss = loss
    fallback_grad = gradient_norm(grad)

    result = minimize(
        objective, coef, method="L-BFGS-B", jac=True,
        options=dict(
            maxiter=LBFGS_MAX_ITER,
            maxfun=LBFGS_MAX_FUN,
            gtol=GRAD_TOL*0.1,
            ftol=0.0,
            maxls=50,
            maxcor=20))

    final_loss, final_grad = objective(result.x)
    final_norm = gradient_norm(final_grad)

    if final_loss > fallback_loss+1e-12*max(1., abs(fallback_loss)):
        raise RuntimeError("L-BFGS fallback increased objective")

    if final_norm > GRAD_TOL:
        raise RuntimeError(
            f"L-BFGS optimality failed: gradient_inf={final_norm:.3e}, "
            f"tolerance={GRAD_TOL:.3e}, status={result.status}, "
            f"message={result.message}")

    return finish(
        result.x, "irls_lbfgs", iteration+int(result.nit), initial_loss,
        fallback_used=True, fallback_reason=fallback_reason,
        irls_iterations=iteration, lbfgs_iterations=int(result.nit),
        lbfgs_function_evaluations=int(result.nfev),
        fallback_initial_objective=fallback_loss,
        fallback_initial_gradient_inf=fallback_grad,
        lbfgs_success=bool(result.success),
        lbfgs_status=int(result.status),
        lbfgs_message=str(result.message))


def fit(raw, F, y, subject, kind, lam, bounds=None):
    raw, F = validate(raw, F)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    subject = np.asarray(subject).reshape(-1)

    if len(y) != len(raw) or len(subject) != len(raw):
        raise ValueError("Training length mismatch")
    if not np.isfinite(y).all() or not np.isfinite(subject).all():
        raise ValueError("Invalid labels or subjects")
    if kind not in KINDS or not np.isfinite(lam) or lam < 0:
        raise ValueError("Invalid kind or lambda")
    if np.any(y >= 110.):
        raise ValueError("Reference labels must imply positive R")

    if bounds is not None:
        bounds = np.asarray(bounds, dtype=np.float64)
        if (bounds.shape != (2,) or not np.isfinite(bounds).all()
                or not bounds[0] < bounds[1] < 110.):
            raise ValueError("Expected bounds lo < hi < 110")
        bounds = bounds.tolist()

    w = subject_weights(subject)
    optical = optical_features(raw)
    om, os = weighted_stats(optical, w)
    fm, fs = weighted_stats(F, w)
    centers, width = fit_centers((optical-om)/os, w)

    model = dict(
        kind=kind, lam=float(lam), bounds=bounds,
        optical_mean=om, optical_scale=os,
        F_mean=fm, F_scale=fs,
        centers=centers, rbf_width=width,
        n_centers=N_CENTERS, center_seed=SEED,
        kmeans_n_init=1,
        kmeans_max_iter=100,
        optical_linear_features=5,
        optical_rbf_features=N_CENTERS,
        optical_basis="intercept_plus_standardized_linear_plus_RBF",
        n_train_rows=len(raw),
        n_train_subjects=len(np.unique(subject)),
        huber_delta=HUBER_DELTA, center_weight=CENTER_WEIGHT,
        intercept_penalized=False, correction_space="log_R",
        training_objective="equal_person_Huber_log_R_plus_ridge",
        gradient_tolerance=GRAD_TOL,
        optimality_norm="gradient_inf",
        irls_max_iter=MAX_ITER,
        lbfgs_max_iter=LBFGS_MAX_ITER,
        lbfgs_max_fun=LBFGS_MAX_FUN,
        solver_policy="irls_then_lbfgs_checked_gradient"
    )

    Xo, Xf = design(raw, F, model)
    target = np.log((110.-y)/25.)-np.log(raw[:, 4])
    no, nf = Xo.shape[1], Xf.shape[1]
    po, pf = np.r_[0., np.ones(no-1)], np.ones(nf)

    if kind == "staged":
        bo, ao = robust_fit(Xo, target, w, lam, po)
        bf, af = robust_fit(Xf, target-Xo@bo, w, lam, pf)
        audit = dict(optical=ao, force=af)
    else:
        coef, audit = robust_fit(
            np.column_stack([Xo, Xf]), target, w, lam, np.r_[po, pf])
        bo, bf = coef[:no], coef[no:]

    model.update(
        optical_coef=bo, force_coef=bf,
        n_optical_parameters=no, n_force_parameters=nf,
        n_parameters=no+nf, fit_audit=audit,
        fit_strategy="staged" if kind=="staged" else "joint")
    return model


def predict(model, raw, F):
    raw, F = validate(raw, F)
    Xo, Xf = design(raw, F, model)
    R = raw[:, 4].copy()
    log_R = np.log(R)

    od = Xo@np.asarray(model["optical_coef"])
    fd = Xf@np.asarray(model["force_coef"])
    log_Ro = log_R+od
    log_preclip = log_Ro+fd
    log_Rc = log_preclip.copy()

    if model.get("bounds") is not None:
        lo, hi = model["bounds"]
        log_Rc = np.clip(log_Rc, np.log((110.-hi)/25.),
                         np.log((110.-lo)/25.))

    with np.errstate(over="raise", invalid="raise", under="ignore"):
        Ro = np.exp(log_Ro)
        preclip = np.exp(log_preclip)
        Rc = np.exp(log_Rc)
        y = 110.-25.*Rc

    if not all(np.isfinite(v).all() and np.all(v > 0)
               for v in (Ro, preclip, Rc)):
        raise ValueError("Invalid exponential R correction")
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite predictions")

    return dict(
        r_raw=R, r_optical=Ro, r_corr_preclip=preclip, r_corr=Rc,
        log_r_raw=log_R, log_r_optical=log_Ro,
        log_r_corr_preclip=log_preclip, log_r_corr=log_Rc,
        optical_log_correction=od, force_log_correction=fd,
        optical_correction=Ro-R, force_correction=preclip-Ro,
        r_correction_preclip=preclip-R, r_correction=Rc-R,
        clip_adjustment_R=Rc-preclip,
        clipped=log_Rc != log_preclip,
        spo2_phys=y.copy(), delta=np.zeros_like(y), y=y)


def verify_anchor(model, raw, F):
    raw, F = validate(raw, F)
    anchor = np.broadcast_to(np.asarray(model["F_mean"]), F.shape).copy()
    p = predict(model, raw, anchor)

    np.testing.assert_array_equal(p["force_log_correction"], 0.)
    np.testing.assert_array_equal(p["force_correction"], 0.)
    np.testing.assert_array_equal(p["log_r_corr_preclip"], p["log_r_optical"])
    np.testing.assert_array_equal(p["r_corr_preclip"], p["r_optical"])

    expected = p["log_r_optical"]
    if model.get("bounds") is not None:
        lo, hi = model["bounds"]
        expected = np.clip(expected, np.log((110.-hi)/25.),
                           np.log((110.-lo)/25.))

    np.testing.assert_array_equal(p["log_r_corr"], expected)
    np.testing.assert_array_equal(p["r_corr"], np.exp(expected))
    np.testing.assert_array_equal(p["y"], 110.-25.*p["r_corr"])
    np.testing.assert_array_equal(p["delta"], 0.)

    if model["kind"] in ("no_force", "force_mean"):
        altered = F.copy()
        altered[:, 1] += 0.1
        if model["kind"] == "no_force":
            altered[:, 0] += 1.
        a, b = predict(model, raw, F), predict(model, raw, altered)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    return True


# Model definitions and regression coefficient counts:
# no_force:       18 optical +  0 force = 18
# force_mean:     18 optical + 14 force = 32
# force_dynamics: 18 optical + 29 force = 47
# staged:         18 optical + 29 force = 47
#
# force_mean uses mean force and its optical RBF interactions.
# force_dynamics adds SD, SD², mean*SD and SD-RBF interactions.
# Thus force_mean versus force_dynamics isolates added SD features.
# staged uses the same feature space as force_dynamics but freezes
# the no_force optical calibration before fitting force coefficients.
#
# Objective:
# sum_i w_i * Huber_delta(log_Rc_i - log_R_reference_i)
# + 0.5 * lambda * sum(penalized_coefficients²)
#
# Huber delta = 0.01 log-R units.
# No person-centered loss; CENTER_WEIGHT = 0.
# Equal-person training weights; unpenalized optical intercept.
# Twelve train-only weighted KMeans centers with fixed initialization.
# Parameter counts exclude centers and normalization statistics.
# All explicit force terms vanish at the joint training mean/SD anchor.
# force_mean is invariant to force SD; no_force ignores both force inputs.
# Optional clipping is applied in log-R space during prediction only.
# All force effects remain inside Rc; output residual is exactly zero.
# Nonpositive R and IRLS nonconvergence fail explicitly.
# JSON-compatible with runner.jsonable().
# Fixed mapping and force basis are modeling assumptions.
# Not execution-tested.

