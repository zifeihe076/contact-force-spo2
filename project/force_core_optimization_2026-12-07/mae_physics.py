# mae_physics.py
import numpy as np
import torch
import torch.nn.functional as TF

import branch_fit
import physics_only

N_PARAMETERS = 339
EPOCHS = {"wf": 150, "cf": 240}
WARMUP = 30
PATIENCE = 25
LR = 0.003
WD = 0.001
SMOOTH_L1_BETA = 1.0
EPS = 1e-6
GRAD_CLIP_NORM = 5.0


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cpu")


def subject_weights(subject):
    s = np.asarray(subject).reshape(-1)
    if not len(s) or not np.isfinite(s).all():
        raise ValueError("Invalid subjects")
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    w = 1./counts[inv]
    return w/w.sum()


def weighted_median(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    order = np.argsort(x, kind="stable")
    c = np.cumsum(w[order])/w.sum()
    return float(x[order[np.searchsorted(c, .5)]])


def prepare(data):
    raw,F,y,s = data
    raw,F,y = tensor(raw),tensor(F),tensor(y).reshape(-1)
    s = np.asarray(s).reshape(-1)
    if raw.shape != (len(y),5) or not len(y):
        raise ValueError("Expected nonempty Nx5 optical features")
    if F.numel()!=len(y) or len(s)!=len(y):
        raise ValueError("Training length mismatch")
    if not all(torch.isfinite(x).all() for x in (raw,F,y)):
        raise ValueError("Nonfinite data")
    return raw,F,y,s,tensor(subject_weights(s))


def initialize_model(*args, **kwargs):
    model = physics_only.convert(branch_fit.initialize_model(*args, **kwargs))
    model.cpu()
    verify_model(model)
    return model


def verify_model(model):
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n!=N_PARAMETERS:
        raise ValueError(f"Expected 339 trainable parameters, got {n}")
    if any(p.device.type!="cpu" for p in model.parameters()):
        raise ValueError("CPU-only model required")


def checked_forward(model, raw, F, forward):
    p = forward(model,raw,F)
    keys = ("y","r_corr","spo2_phys","delta")
    for k in keys:
        if p[k].numel()!=len(raw) or not torch.isfinite(p[k]).all():
            raise RuntimeError(f"Invalid forward output: {k}")
    torch.testing.assert_close(p["y"].reshape(-1),
                               p["spo2_phys"].reshape(-1),atol=0.,rtol=0.)
    torch.testing.assert_close(p["delta"],torch.zeros_like(p["delta"]),
                               atol=0.,rtol=0.)
    return p


def training_statistics(tr):
    raw,F,y,s,_ = tr
    w = subject_weights(s)
    R = raw[:,4].numpy().astype(float)
    f = F.numpy().reshape(-1).astype(float)
    rm = float(np.sum(w*R))
    rs = float(np.sqrt(np.sum(w*(R-rm)**2)))
    return dict(force_reference=float(np.sum(w*f)),
                R_mean=rm,R_sd=rs,R_scale=max(rs,EPS),
                training_median=weighted_median(y.numpy(),w))


@torch.no_grad()
def initialize_median(model, native, tr, forward, stats):
    raw,F,_,s,_ = tr
    model.eval()
    rc = checked_forward(model,raw,F,forward)["r_corr"]
    rm = weighted_median(rc.reshape(-1).cpu().numpy(),subject_weights(s))
    lo,hi = float(native.cfg.spo2_min),float(native.cfg.spo2_max)
    if not lo<hi:
        raise ValueError("Invalid sigmoid bounds")
    alpha = float((TF.softplus(native.alpha_raw)+1e-6).item())
    q = np.clip((stats["training_median"]-lo)/(hi-lo),EPS,1.-EPS)
    # Native mapping: lo+(hi-lo)*sigmoid(-(alpha*Rc+beta)).
    beta = float(-np.log(q/(1.-q))-alpha*rm)
    native.beta.fill_(beta)
    return dict(initial_alpha=alpha,initial_beta=beta,
                initial_median_Rc=rm,initial_target=float(lo+(hi-lo)*q))


def objective(model,tr,forward,stats,force_reg,smooth_l1_beta):
    raw,F,y,_,w = tr
    actual = checked_forward(model,raw,F,forward)
    pred = actual["y"].reshape(-1)
    data_loss = torch.sum(w*TF.smooth_l1_loss(
        pred,y,reduction="none",beta=smooth_l1_beta))

    reference = torch.full_like(F,stats["force_reference"])
    ref = checked_forward(model,raw,reference,forward)
    dr = actual["r_corr"].reshape(-1)-ref["r_corr"].reshape(-1)
    penalty = torch.sum(w*(dr/stats["R_scale"]).square())
    loss = data_loss+force_reg*penalty
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite training objective")
    return loss,dict(smooth_l1=float(data_loss.detach()),
                     force_penalty=float(penalty.detach()),
                     loss=float(loss.detach()))


def train_step(model,tr,optimizer,forward,stats,force_reg,smooth_l1_beta):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss,audit = objective(
        model,tr,forward,stats,force_reg,smooth_l1_beta)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),max_norm=GRAD_CLIP_NORM,
        norm_type=2.0,error_if_nonfinite=True)
    optimizer.step()
    audit.update(
        grad_norm_preclip=float(grad_norm.detach()),
        grad_clipped=float(grad_norm.item()>GRAD_CLIP_NORM))
    return audit


@torch.no_grad()
def evaluate(model,data,forward):
    model.eval()
    raw,F,y,_,w = data
    p = checked_forward(model,raw,F,forward)["y"].reshape(-1)
    return float(torch.sum(w*torch.abs(p-y)).item())


def snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def steps_per_epoch(epoch):
    return 1 if epoch<=WARMUP else 2


def step_budget(epochs):
    return min(epochs,WARMUP)+2*max(0,epochs-WARMUP)


def fit(train,val,dataset,force_reg,init_args,init_kwargs,
        forward,get_native,seed=2026,refit_epochs=None,
        smooth_l1_beta=SMOOTH_L1_BETA):
    dataset = dataset.lower()
    if dataset not in EPOCHS:
        raise ValueError("Expected cf or wf")
    if not np.isfinite(force_reg) or force_reg<0:
        raise ValueError("Invalid force_reg")
    refit = refit_epochs is not None
    limit = EPOCHS[dataset]
    if refit:
        if val is not None or int(refit_epochs)!=refit_epochs:
            raise ValueError("Refit requires integer epochs and no validation")
        if not 0<=refit_epochs<=limit:
            raise ValueError("Refit exceeds native epoch budget")
        limit = int(refit_epochs)
    elif val is None:
        raise ValueError("Inner fitting requires validation data")

    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = prepare(train)
    va = None if refit else prepare(val)
    if va is not None and np.intersect1d(tr[3],va[3]).size:
        raise ValueError("Training/validation subject leakage")
    if not np.isfinite(smooth_l1_beta) or smooth_l1_beta<=0:
        raise ValueError("SmoothL1 beta must be finite and positive")

    model = initialize_model(*init_args,**init_kwargs)
    native = get_native(model)
    stats = training_statistics(tr)
    init = initialize_median(model,native,tr,forward,stats)
    optimizer = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD)

    best_mae = None if refit else evaluate(model,va,forward)
    best_state = snapshot(model)
    best_epoch,best_step,steps,stale,epoch = 0,0,0,0,0
    history = [dict(epoch=0,optimizer_steps=0,
                    train_MAE=evaluate(model,tr,forward),val_MAE=best_mae)]

    for epoch in range(1,limit+1):
        audits = []
        for _ in range(steps_per_epoch(epoch)):
            audits.append(train_step(
                model,tr,optimizer,forward,stats,
                force_reg,smooth_l1_beta))
            steps += 1
        if steps!=step_budget(epoch) or steps>step_budget(limit):
            raise RuntimeError("Optimizer-step budget violation")

        train_mae = evaluate(model,tr,forward)
        val_mae = None if refit else evaluate(model,va,forward)
        history.append(dict(epoch=epoch,optimizer_steps=steps,
            train_MAE=train_mae,val_MAE=val_mae,
            **{k:float(np.mean([a[k] for a in audits])) for k in audits[0]}))

        if refit or val_mae<best_mae:
            best_mae,best_epoch,best_step = val_mae,epoch,steps
            best_state = snapshot(model)
            stale = 0
        elif epoch>WARMUP:
            stale += 1
        if not refit and epoch>WARMUP and stale>=PATIENCE:
            break

    model.load_state_dict(best_state,strict=True)
    model.eval()
    verify_model(model)
    if not refit:
        np.testing.assert_allclose(evaluate(model,va,forward),best_mae,
                                   atol=1e-6,rtol=0)
    audit = dict(dataset=dataset,seed=seed,architecture="physics_only",
        n_parameters=N_PARAMETERS,force_reg=float(force_reg),**stats,**init,
        optimizer="AdamW",lr=LR,weight_decay=WD,smooth_l1_beta=float(smooth_l1_beta),
        grad_clip_norm=GRAD_CLIP_NORM,grad_clip_norm_type=2.0,
        physical_mapping="lo+(hi-lo)*sigmoid(-(alpha*Rc+beta))",
        alpha_parameterization="softplus(alpha_raw)+1e-6",
        warmup_epochs=WARMUP,patience=PATIENCE,epoch_budget=limit,
        optimizer_step_budget=step_budget(limit),epochs_completed=epoch,
        optimizer_steps=steps,best_epoch=best_epoch,best_step=best_step,
        best_val_MAE=best_mae,early_stopped=not refit and stale>=PATIENCE,
        refit=refit,selection_metric="equal_person_validation_MAE",
        loss="equal_person_SmoothL1_plus_normalized_Rc_force_penalty",
        n_train_rows=len(tr[2]),n_train_subjects=len(np.unique(tr[3])),
        output_residual=False,best_state_restored=True,history=history)
    return model,audit


@torch.no_grad()
def predict(model,raw,F,forward,force_reference=None):
    model.eval()
    verify_model(model)
    raw,F = tensor(raw),tensor(F)
    if force_reference is not None:
        F = torch.full_like(F,float(force_reference))
    p = checked_forward(model,raw,F,forward)
    return {k:v.detach().cpu().numpy().reshape(-1).copy()
            for k,v in p.items() if isinstance(v,torch.Tensor)}


# WF: 150 epochs, at most 270 optimizer steps.
# CF: 240 epochs, at most 450 optimizer steps.
# Epochs 1..30: one full-batch update; later epochs: two updates.
# Patience counting starts after warmup; best-state selection starts at epoch 0.
# Both SmoothL1 and force penalty use equal-person training weights.
# Both actual/reference Rc branches retain gradients.
# Outer refit: val=None, refit_epochs selected from inner validation.
# init_args/init_kwargs must configure native train-only normalization.
# forward must be the differentiable native forward, not detached predict().
# Configurable SmoothL1 beta, global gradient clipping at 5.
# Physical mapping verified against the original conversion source.

