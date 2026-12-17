# invariant_r.py
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

EPS = 1e-8
GRAD_TOL = 1e-7
SMOOTH_L1_DELTA = 0.5
KINDS = ("no_force","R_force","logR_force")


def require(ok,message):
    if not ok:
        raise ValueError(message)


def validate(raw,F):
    raw,F = np.asarray(raw,float),np.asarray(F,float)
    require(raw.ndim==2 and raw.shape[1]==5 and len(raw)>0,"Expected Nx5 raw")
    require(F.shape in ((len(raw),),(len(raw),1)),"Expected scalar force")
    require(np.isfinite(raw).all() and np.isfinite(F).all(),"Nonfinite inputs")
    require(np.all(raw[:,4]>0),"R must be positive")
    return raw,F.reshape(-1)


def subject_weights(subject):
    _,inv,counts = np.unique(subject,return_inverse=True,return_counts=True)
    w = 1./counts[inv]
    return w/w.sum()


def weighted_stats(x,w):
    mean = float(np.sum(w*x))
    sd = float(np.sqrt(np.sum(w*(x-mean)**2)))
    return mean,sd


def weighted_median(x,w):
    order = np.argsort(x,kind="stable")
    c = np.cumsum(w[order])/w.sum()
    return float(x[order[np.searchsorted(c,.5)]])


def group_indices(subject,group):
    lookup = {}
    for i,(s,g) in enumerate(zip(subject,group)):
        lookup.setdefault((s,g),[]).append(i)
    return [np.asarray(v,dtype=int) for v in lookup.values()]


def group_center(x,w,groups):
    x = np.asarray(x,float)
    result = np.empty_like(x)
    for idx in groups:
        result[idx] = x[idx]-np.average(x[idx],axis=0,weights=w[idx])
    return result


def force_design(F,mean,scale,kind):
    z = (F-mean)/scale
    if kind=="no_force":
        return np.empty((len(F),0))
    require(kind in KINDS,"Unknown model kind")
    return np.column_stack((z,z*z))


def fit_distortion(R,F,subject,group,kind,lam):
    # Label-free stage: y is deliberately absent from this interface.
    w = subject_weights(subject)
    groups = group_indices(subject,group)
    fm,fs = weighted_stats(F,w)
    scale = max(fs,EPS)

    X = force_design(F,fm,scale,kind)
    target = np.log(R) if kind=="logR_force" else R.copy()
    Xc = group_center(X,w,groups)
    tc = group_center(target,w,groups)
    n = X.shape[1]

    if n:
        A = np.vstack((np.sqrt(w)[:,None]*Xc,np.sqrt(lam)*np.eye(n)))
        b = np.concatenate((np.sqrt(w)*tc,np.zeros(n)))
        coef = np.linalg.lstsq(A,b,rcond=None)[0]
    else:
        coef = np.empty(0)

    residual = tc-Xc@coef
    before = float(np.sum(w*tc**2))
    after = float(np.sum(w*residual**2))
    gradient = -Xc.T@(w*residual)+lam*coef
    grad_inf = float(np.max(abs(gradient))) if n else 0.

    require(grad_inf<=GRAD_TOL*(1.+np.linalg.norm(coef)),"Ridge optimality")
    require(after<=before+1e-10,"Centered distortion increased")

    return dict(kind=kind,lam=float(lam),
        force_mean=fm,force_sd=fs,force_scale=scale,
        distortion_coef=coef.tolist(),
        correction_space="log_R" if kind=="logR_force" else "R",
        distortion_audit=dict(
            n_groups=len(groups),
            n_singleton_groups=sum(len(idx)==1 for idx in groups),
            centered_design_rank=int(np.linalg.matrix_rank(Xc)) if n else 0,
            n_distortion_parameters=n,
            centered_MSE_before=before,centered_MSE_after=after,
            gradient_inf=grad_inf,
            objective=.5*after+.5*lam*float(coef@coef),
            labels_used=False))


def correct_R(model,R,F):
    X = force_design(F,model["force_mean"],
                     model["force_scale"],model["kind"])
    coef = np.asarray(model["distortion_coef"],float)
    distortion = X@coef
    applied = model["strength"]*distortion

    if model["kind"]=="logR_force":
        Rc = np.exp(np.log(R)-applied)
        require(np.all(Rc>0),"Log-R correction underflow")
    else:
        Rc = R-applied

    Rc = np.where(applied==0.,R,Rc)
    require(np.isfinite(Rc).all(),"Nonfinite corrected R")
    return Rc,distortion,applied


def sigmoid_objective(theta,z,y,w,lo,hi):
    alpha,beta = theta
    q = expit(-(alpha*z+beta))
    pred = lo+(hi-lo)*q
    error = pred-y

    delta = SMOOTH_L1_DELTA
    ae = abs(error)
    loss = np.where(ae<delta,.5*error**2/delta,ae-.5*delta)
    psi = np.clip(error/delta,-1.,1.)
    common = -w*psi*(hi-lo)*q*(1.-q)
    gradient = np.array([np.sum(common*z),np.sum(common)])

    return float(np.sum(w*loss)),gradient


def projected_gradient(theta,gradient,limits):
    g = np.asarray(gradient,float).copy()
    for i,(lo,hi) in enumerate(limits):
        if theta[i]<=lo+EPS and g[i]>0:
            g[i] = 0.
        if theta[i]>=hi-EPS and g[i]<0:
            g[i] = 0.
    return float(np.max(abs(g)))


def fit_sigmoid(R,Rc,y,w,bounds):
    lo,hi = map(float,bounds)
    require(np.isfinite([lo,hi]).all() and lo<hi,"Invalid bounds")

    # Fixed calibration coordinates from ORIGINAL training R.
    rm,rs = weighted_stats(R,w)
    scale = max(rs,EPS)
    z = (Rc-rm)/scale

    median = weighted_median(y,w)
    median_z = weighted_median(z,w)
    q = np.clip((median-lo)/(hi-lo),1e-6,1.-1e-6)
    logit = np.log(q/(1.-q))

    limits = ((0.,50.),(-50.,50.))
    args = (z,y,w,lo,hi)
    candidates = []

    for alpha0 in (0.,.1,1.,5.):
        beta0 = np.clip(-logit-alpha0*median_z,-50.,50.)
        initial = np.array([alpha0,beta0])

        result = minimize(sigmoid_objective,initial,args=args,jac=True,
            method="L-BFGS-B",bounds=limits,
            options=dict(maxiter=3000,maxfun=30000,gtol=1e-9,ftol=1e-15))

        loss,gradient = sigmoid_objective(result.x,*args)
        pg = projected_gradient(result.x,gradient,limits)
        if np.isfinite(loss) and pg<=GRAD_TOL:
            candidates.append((loss,pg,result))

    require(bool(candidates),"Sigmoid optimization failed")
    loss,pg,result = min(candidates,key=lambda x:(x[0],x[1]))
    alpha,beta = map(float,result.x)

    return dict(R_mean=rm,R_sd=rs,R_scale=scale,
        alpha=alpha,beta=beta,bounds=[lo,hi],
        calibration_scaling="original_training_R",
        sigmoid_audit=dict(
            objective=loss,projected_gradient_inf=pg,
            optimality_verified=True,
            optimizer_success=bool(result.success),
            iterations=int(result.nit),
            n_verified_starts=len(candidates),
            training_median=median,
            alpha_bounds=[0.,50.],beta_bounds=[-50.,50.],
            n_labels_outside_bounds=int(np.sum((y<lo)|(y>hi))),
            smooth_l1_delta=SMOOTH_L1_DELTA))


def fit(raw,F,y,subject,group,kind,lam,strength,bounds):
    raw,F = validate(raw,F)
    y = np.asarray(y,float).reshape(-1)
    subject = np.asarray(subject).reshape(-1)
    group = np.asarray(group).reshape(-1)

    require(len(raw)==len(y)==len(subject)==len(group),"Length mismatch")
    require(np.isfinite(y).all(),"Nonfinite labels")
    require(kind in KINDS,"Unknown model kind")
    require(np.isfinite(lam) and lam>=0,"Invalid ridge penalty")
    require(np.isfinite(strength) and 0<=strength<=1,"Invalid strength")
    require(bounds is not None and len(bounds)==2,"Sigmoid bounds required")

    R = raw[:,4]
    w = subject_weights(subject)

    # Stage 1: learn distortion without labels.
    model = fit_distortion(R,F,subject,group,kind,lam)
    model["strength"] = float(strength)
    Rc,_,_ = correct_R(model,R,F)

    # Stage 2: freeze distortion and fit monotone calibration.
    model.update(fit_sigmoid(R,Rc,y,w,bounds))
    model.update(
        n_train_rows=len(y),
        n_train_subjects=len(np.unique(subject)),
        n_parameters=len(model["distortion_coef"])+2,
        n_calibration_parameters=2,
        fit_strategy="label_free_distortion_then_supervised_sigmoid",
        distortion_frozen=True,
        force_anchor="equal_person_training_mean",
        smooth_l1_delta=SMOOTH_L1_DELTA,
        output_residual=False)

    verify_anchor(model,raw,F)
    return model


def predict(model,raw,F):
    raw,F = validate(raw,F)
    R = raw[:,4]
    Rc,distortion,applied = correct_R(model,R,F)

    # Never recompute scaling from corrected or evaluation R.
    z = (Rc-model["R_mean"])/model["R_scale"]
    lo,hi = model["bounds"]
    y = lo+(hi-lo)*expit(-(model["alpha"]*z+model["beta"]))

    require(np.isfinite(y).all(),"Nonfinite prediction")
    require(np.all((y>=lo)&(y<=hi)),"Output bounds violated")
    require(model["alpha"]>=0,"Nonmonotone sigmoid")

    return dict(r_raw=R.copy(),r_corr=Rc,
        force_distortion=distortion,applied_distortion=applied,
        r_correction=Rc-R,spo2_phys=y.copy(),
        delta=np.zeros_like(y),y=y)


def verify_anchor(model,raw,F):
    raw,F = validate(raw,F)
    neutral = np.full_like(F,model["force_mean"])
    p = predict(model,raw,neutral)

    np.testing.assert_array_equal(p["force_distortion"],0.)
    np.testing.assert_array_equal(p["applied_distortion"],0.)
    np.testing.assert_array_equal(p["r_corr"],raw[:,4])
    np.testing.assert_array_equal(p["delta"],0.)
    np.testing.assert_array_equal(p["y"],p["spo2_phys"])

    if model["kind"]=="no_force" or model["strength"]==0:
        for force in (F,F+1.,F-1.):
            q = predict(model,raw,force)
            np.testing.assert_array_equal(q["r_corr"],p["r_corr"])
            np.testing.assert_array_equal(q["y"],p["y"])
    return True


# Model definitions:
#
# zF = (F - training_force_mean) / training_force_scale
# dF = b1*zF + b2*zF^2
#
# no_force:   Rc = R                         (2 parameters)
# R_force:    Rc = R - strength*dF           (4 parameters)
# logR_force: Rc = R*exp(-strength*dF)       (4 parameters)
#
# Calibration for ALL models:
# zRc = (Rc - original_training_R_mean) / original_training_R_scale
# SpO2 = lo + (hi-lo)*sigmoid(-(alpha*zRc+beta))
# alpha >= 0
#
# Both calibration mean and SD come from original training R.
# Force reference is the equal-person weighted training mean.
# Both quadratic force terms vanish exactly at the force reference.
# Stage 1 uses group-centered target AND group-centered design.
# Stage 2 uses equal-person SmoothL1 with delta=.5 percentage points.
# Singleton groups are retained.
# No test statistics, output residual or person-specific calibration.
# All model parameters and audits are JSON-serializable.
#
# Retained design choices and limitations:
# - Ridge distortion fitting and strength restricted to [0,1].
# - SD floors of EPS prevent division by zero.
# - Additive R correction may produce nonpositive Rc; no hidden clipping.
# - Sigmoid optimization verifies first-order stationarity, not global optimality.
# - Label-free distortion fitting does not establish causal identification.
# - Validation-based hyperparameter selection may still use labels.
# - Not execution-tested.
