# force_core.py
import numpy as np

KINDS = ("no_force", "additive", "interaction", "staged")
EPS = 1e-8
HUBER_DELTA = 0.02
CENTER_WEIGHT = 1.0
MAX_ITER = 300
TOL = 1e-9


def validate(raw, F):
    raw = np.asarray(raw, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64).reshape(-1)
    if raw.ndim != 2 or raw.shape != (len(F), 5):
        raise ValueError("Expected Nx5 optical features and N force values")
    if not len(F) or not np.isfinite(raw).all() or not np.isfinite(F).all():
        raise ValueError("Empty or nonfinite inputs")
    return raw, F


def optical_features(raw):
    # log|ACir|, log|DCir|, log|ACred|, log|DCred|, R
    logs = np.log(np.maximum(np.abs(raw[:, :4]), EPS))
    return np.column_stack([logs, raw[:, 4]])


def subject_weights(subject):
    _, inv, counts = np.unique(
        subject, return_inverse=True, return_counts=True)
    w = 1.0/counts[inv]
    return w/w.sum()


def weighted_stats(x, w):
    mean = np.average(x, axis=0, weights=w)
    sd = np.sqrt(np.average((x-mean)**2, axis=0, weights=w))
    return mean, np.where(sd > EPS, sd, 1.0)


def person_center(x, subject):
    x = np.asarray(x, dtype=np.float64)
    out = x.copy()
    for s in np.unique(subject):
        mask = subject == s
        out[mask] -= x[mask].mean(axis=0)
    return out


def design(raw, F, model):
    z = (optical_features(raw)-model["optical_mean"])/model["optical_scale"]
    zf = (F-model["F_mean"])/model["F_scale"]
    Xo = np.column_stack([np.ones(len(F)), z])

    kind = model["kind"]
    if kind == "no_force":
        Xf = np.empty((len(F), 0))
    elif kind == "additive":
        Xf = np.column_stack([zf, zf**2])
    elif kind in ("interaction", "staged"):
        Xf = np.column_stack([zf, zf**2, zf[:, None]*z])
    else:
        raise ValueError(f"Unknown kind: {kind}")
    return Xo, Xf


def huber_loss(e):
    a = np.abs(e)
    return np.where(a <= HUBER_DELTA, 0.5*e**2,
                    HUBER_DELTA*(a-0.5*HUBER_DELTA))


def huber_weights(e):
    return np.minimum(1.0, HUBER_DELTA/np.maximum(np.abs(e), EPS))


def robust_fit(X, target, subject, w, lam, penalty):
    n = X.shape[1]
    if n == 0:
        return np.empty(0), dict(iterations=0, converged=True)

    Xc = person_center(X, subject)
    tc = person_center(target, subject)
    penalty = np.asarray(penalty, dtype=np.float64)
    P = np.diag(np.sqrt(lam*penalty))

    def objective(b):
        e, ec = X@b-target, Xc@b-tc
        return float(
            np.sum(w*huber_loss(e))
            + CENTER_WEIGHT*np.sum(w*huber_loss(ec))
            + 0.5*lam*np.sum(penalty*b**2))

    def solve(w1, w2):
        a = np.sqrt(w1)
        c = np.sqrt(CENTER_WEIGHT*w2)
        A = np.vstack([a[:, None]*X, c[:, None]*Xc, P])
        b = np.concatenate([a*target, c*tc, np.zeros(n)])
        return np.linalg.lstsq(A, b, rcond=None)[0]

    coef = solve(w, w)
    loss = objective(coef)
    converged = False

    for iteration in range(1, MAX_ITER+1):
        w1 = w*huber_weights(X@coef-target)
        w2 = w*huber_weights(Xc@coef-tc)
        new = solve(w1, w2)
        new_loss = objective(new)

        if new_loss > loss+1e-10*max(1., abs(loss)):
            raise RuntimeError("IRLS objective increased")

        change = np.linalg.norm(new-coef)
        scale = 1.+np.linalg.norm(coef)
        coef, loss = new, new_loss
        if change <= TOL*scale:
            converged = True
            break

    if not converged:
        raise RuntimeError("Huber IRLS did not converge")
    return coef, dict(iterations=iteration, converged=True, objective=loss)


def fit(raw, F, y, subject, kind, lam, bounds=None):
    if bounds is not None:
        bounds = np.asarray(bounds, dtype=np.float64)
        if (bounds.shape != (2,) or not np.isfinite(bounds).all()
                or bounds[0] >= bounds[1]):
            raise ValueError("Expected finite bounds [lo, hi] with lo < hi")
        bounds = bounds.tolist()
    raw, F = validate(raw, F)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    subject = np.asarray(subject).reshape(-1)
    if len(y)!=len(F) or len(subject)!=len(F):
        raise ValueError("Training length mismatch")
    if not np.isfinite(y).all() or not np.isfinite(subject).all():
        raise ValueError("Invalid training labels or subjects")
    if kind not in KINDS or not np.isfinite(lam) or lam < 0:
        raise ValueError("Invalid model kind or lambda")

    w = subject_weights(subject)
    om, os = weighted_stats(optical_features(raw), w)
    fm, fs = weighted_stats(F, w)
    model = dict(kind=kind, lam=float(lam), optical_mean=om,
                 optical_scale=os, F_mean=float(fm), F_scale=float(fs),
                 n_train_rows=len(y), n_train_subjects=len(np.unique(subject)),
                 huber_delta=HUBER_DELTA, center_weight=CENTER_WEIGHT)

    Xo, Xf = design(raw, F, model)
    target = (110.-y)/25.-raw[:, 4]
    no, nf = Xo.shape[1], Xf.shape[1]
    po, pf = np.r_[0., np.ones(no-1)], np.ones(nf)

    if kind == "staged":
        bo, ao = robust_fit(Xo, target, subject, w, lam, po)
        bf, af = robust_fit(Xf, target-Xo@bo, subject, w, lam, pf)
        audit = dict(optical=ao, force=af)
    else:
        coef, audit = robust_fit(np.column_stack([Xo,Xf]), target,
                                 subject, w, lam, np.r_[po,pf])
        bo, bf = coef[:no], coef[no:]

    model.update(optical_coef=bo, force_coef=bf, n_parameters=no+nf,
                 n_optical_parameters=no, n_force_parameters=nf,
                 fit_strategy="staged" if kind=="staged" else "joint",
                 intercept_penalized=False, fit_audit=audit)
    model["bounds"] = bounds
    return model


def predict(model, raw, F):
    raw, F = validate(raw, F)
    Xo, Xf = design(raw, F, model)
    R = raw[:, 4].copy()
    od, fd = Xo@model["optical_coef"], Xf@model["force_coef"]
    Ro = R+od
    preclip = Ro+fd
    bounds = model.get("bounds")
    if bounds is None:
        Rc = preclip.copy()
    else:
        lo, hi = bounds
        Rc = np.clip(preclip, (110.-hi)/25., (110.-lo)/25.)
    y = 110.-25.*Rc
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite predictions")
    return dict(r_raw=R, r_optical=Ro, r_corr_preclip=preclip,
                r_corr=Rc, optical_correction=od, force_correction=fd,
                r_correction_preclip=od+fd, r_correction=Rc-R,
                clip_adjustment_R=Rc-preclip, clipped=Rc!=preclip,
                spo2_phys=y.copy(), delta=np.zeros_like(y), y=y)


def verify_anchor(model, raw, F):
    raw, F = validate(raw, F)
    p = predict(model, raw, np.full(len(F), model["F_mean"]))
    np.testing.assert_array_equal(p["force_correction"], 0.)
    np.testing.assert_array_equal(p["r_corr_preclip"], p["r_optical"])
    expected = p["r_optical"]
    if model.get("bounds") is not None:
        lo, hi = model["bounds"]
        expected = np.clip(expected, (110.-hi)/25., (110.-lo)/25.)
    np.testing.assert_array_equal(p["r_corr"], expected)
    np.testing.assert_array_equal(p["y"], 110.-25.*p["r_corr"])
    np.testing.assert_array_equal(p["delta"], 0.)
    if model["kind"] == "no_force":
        a, b = predict(model, raw, F), predict(model, raw, F+1.)
        for k in ("y", "r_corr", "r_corr_preclip", "force_correction"):
            np.testing.assert_array_equal(a[k], b[k])
    return True


# Objective: weighted Huber(e) + weighted Huber(person_center(e))
#            + 0.5*lambda*sum(penalized coefficients squared).
# Both Huber terms use delta=0.02 R units (0.5 SpO2 percentage points).
# Centered loss weight=1; centering uses training subjects only.
# Optical intercept is unpenalized; all other coefficients are penalized.
# Parameters: no_force=6, additive=8, interaction=13, staged=13.
# Staged optical fit equals no_force at the same lambda and training data.
# Force terms vanish at the equal-person weighted training mean force.
# No test-person centering, output residual, clipping or row screening.
# Magnitude flooring retains nonpositive optical features.
# Regularization does not impose hard correction bounds.
# IRLS fails explicitly on nonconvergence. Not execution-tested.

