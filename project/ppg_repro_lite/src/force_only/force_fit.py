# force_fit.py
import math
from itertools import product


import numpy as np
import torch


from force_mlp import ForceMLP
from branch_losses import subject_balanced_huber
from force_common import set_seed, snapshot


GRAD_CLIP = 5.0

def grid(dataset):
    if dataset not in ("cf", "wf"):
        raise ValueError(f"Unknown dataset: {dataset}")


    return [
        {
            "dataset": dataset,
            "width": width,
            "wd": wd,
            "lr": 0.003,
            "beta": 1.0,
            "warm": 30,
            "patience": 25,
            "epochs": 240 if dataset == "cf" else 150
        }
        for width, wd in product(
            (8, 16), (0.001, 0.01)
        )
    ]

def prepare_data(F, y, subject):
    F = torch.as_tensor(F, dtype=torch.float32).reshape(-1, 1)
    y = torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1)
    subject = torch.as_tensor(subject).reshape(-1)


    if not len(F) or not len(F) == len(y) == len(subject):
        raise ValueError("Invalid input lengths.")


    for value in (F, y, subject):
        if not torch.isfinite(value).all():
            raise ValueError("Nonfinite inputs.")


    if not torch.equal(subject, subject.round()):
        raise ValueError("Subject IDs must be integers.")


    return F.cpu(), y.cpu(), subject.long().cpu()

def validate_indices(indices, n):
    x = np.asarray(indices).reshape(-1)


    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid split indices.")


    if not np.equal(x, x.astype(np.int64)).all():
        raise ValueError("Noninteger split indices.")


    x = x.astype(np.int64)


    if x.min() < 0 or x.max() >= n:
        raise ValueError("Split indices out of range.")


    if len(np.unique(x)) != len(x):
        raise ValueError("Duplicate split indices.")


    return x

def validate_splits(tr, va, subject, epochs):
    tr = validate_indices(tr, len(subject))


    if epochs is not None:
        if va is not None:
            raise ValueError("Fixed refit must not receive validation rows.")
        return tr, None


    if va is None:
        raise ValueError("Early stopping requires validation rows.")


    va = validate_indices(va, len(subject))


    if np.intersect1d(tr, va).size:
        raise ValueError("Training/validation row overlap.")


    if np.intersect1d(subject[tr], subject[va]).size:
        raise ValueError("Training/validation subject overlap.")


    return tr, va

def build_optimizer(model, p):
    weights, biases = [], []


    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue


        if name.endswith(".weight"):
            weights.append(param)
        else:
            biases.append(param)


    return torch.optim.AdamW(
        [
            {"params": weights, "weight_decay": p["wd"]},
            {"params": biases, "weight_decay": 0.0}
        ],
        lr=p["lr"]
    )

def initialize_model(F, y, subject, p, seed):
    set_seed(seed)


    # Equal-subject mean, consistent with balanced supervision.
    mean_y = torch.stack([
        y[subject == s].mean()
        for s in torch.unique(subject)
    ]).mean()


    return ForceMLP(
        F_train=F,
        mean_y=float(mean_y),
        dataset=p["dataset"],
        width=p["width"]
    ).cpu()

def train_step(model, optimizer, F, y, subject, p):
    model.train()
    optimizer.zero_grad(set_to_none=True)


    pred = model(F)
    loss = subject_balanced_huber(
        pred.reshape(-1), y.reshape(-1),
        subject, beta=p["beta"]
    )


    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss.")


    loss.backward()


    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), GRAD_CLIP,
        error_if_nonfinite=True
    )


    optimizer.step()

    return {
        "step_loss": float(loss.detach()),
        "grad_norm": float(norm),
        "n_optimizer_steps": 1
    }

@torch.no_grad()
def evaluate(model, F, y, subject, beta=1.0):
    model.eval()


    pred = model(F).reshape(-1)
    target = y.reshape(-1)


    if not torch.isfinite(pred).all():
        raise FloatingPointError("Nonfinite predictions.")


    error = pred.double() - target.double()


    mae, rmse, bias = [], [], []


    for s in torch.unique(subject):
        e = error[subject == s]


        mae.append(float(e.abs().mean()))
        rmse.append(float(e.square().mean().sqrt()))
        bias.append(float(e.mean()))

    loss = subject_balanced_huber(
        pred, target, subject, beta=beta
    )


    return {
        "loss": float(loss),
        "MAE": float(np.mean(mae)),
        "RMSE": float(np.mean(rmse)),
        "bias": float(np.mean(bias)),
        "n_subjects": len(mae)
    }

def resolve_epochs(p, epochs):
    if epochs is None:
        return int(p["epochs"])


    if isinstance(epochs, bool) or int(epochs) != epochs:
        raise ValueError("Epoch count must be an integer.")


    epochs = int(epochs)


    if not 1 <= epochs <= p["epochs"]:
        raise ValueError("Fixed epochs outside configured budget.")


    return epochs

def fit(F, y, subject, tr, va, p, seed, epochs=None):
    F, y, subject = prepare_data(F, y, subject)
    tr, va = validate_splits(tr, va, subject, epochs)


    fixed = epochs is not None
    budget = resolve_epochs(p, epochs)


    Ft, yt, st = F[tr], y[tr], subject[tr]


    model = initialize_model(Ft, yt, st, p, seed)
    optimizer = build_optimizer(model, p)


    history = []
    best_state = None
    best_epoch = None
    best_score = math.inf
    best_metrics = None
    stale = 0
    early_stopped = False
    cumulative_steps = 0

    for epoch in range(1, budget + 1):
        warmup = epoch <= p["warm"]
        n_steps = 1 if warmup else 2


        steps = [
            train_step(model, optimizer, Ft, yt, st, p)
            for _ in range(n_steps)
        ]


        cumulative_steps += n_steps
        train = evaluate(model, Ft, yt, st, p["beta"])


        row = {
            "epoch": epoch,
            "warmup": warmup,
            "loss": train["loss"],
            "train_MAE": train["MAE"],
            "train_RMSE": train["RMSE"],
            "train_bias": train["bias"],
            "n_optimizer_steps": n_steps,
            "cumulative_optimizer_steps": cumulative_steps,

            "step_loss": float(np.mean([s["step_loss"] for s in steps])),
            "grad_norm": max(s["grad_norm"] for s in steps),
            "step1_loss": steps[0]["step_loss"],
            "step1_grad_norm": steps[0]["grad_norm"],
            "step2_loss": steps[1]["step_loss"] if n_steps == 2 else None,
            "step2_grad_norm": steps[1]["grad_norm"] if n_steps == 2 else None
        }


        if fixed:
            history.append(row)
            continue


        val = evaluate(
            model, F[va], y[va], subject[va], p["beta"]
        )


        row.update({
            "val_loss": val["loss"],
            "val_MAE": val["MAE"],
            "val_RMSE": val["RMSE"],

            "val_bias": val["bias"]
        })


        history.append(row)


        if warmup:
            continue


        if val["RMSE"] < best_score:
            best_score = val["RMSE"]
            best_epoch = epoch
            best_state = snapshot(model)
            best_metrics = val.copy()
            stale = 0
        else:
            stale += 1


        if stale >= p["patience"]:
            early_stopped = epoch < budget
            break

    if fixed:
        best_epoch = len(history)
        best_state = snapshot(model)


    if best_state is None:
        raise RuntimeError("No eligible checkpoint after warmup.")


    model.load_state_dict(best_state, strict=True)
    model.eval()


    train = evaluate(model, Ft, yt, st, p["beta"])


    info = build_info(
        model, p, seed, fixed, tr, va, st, history,
        best_epoch, best_metrics, early_stopped, train
    )


    return model, info

def build_info(model, p, seed, fixed, tr, va, subject,
               history, best_epoch, best_metrics, early_stopped, train):
    epochs_run = len(history)
    warmup_epochs = min(epochs_run, p["warm"])
    joint_epochs = max(0, epochs_run - p["warm"])


    optimizer_steps = sum(r["n_optimizer_steps"] for r in history)
    expected_steps = warmup_epochs + 2 * joint_epochs


    if optimizer_steps != expected_steps:
        raise RuntimeError("Optimizer-step budget mismatch.")


    cumulative = 0
    for epoch, row in enumerate(history, start=1):
        expected = 1 if epoch <= p["warm"] else 2
        cumulative += expected


        if row["n_optimizer_steps"] != expected:
            raise RuntimeError("Incorrect epoch step count.")

        if row["cumulative_optimizer_steps"] != cumulative:
            raise RuntimeError("Incorrect cumulative step count.")


    selected_steps = history[best_epoch - 1]["cumulative_optimizer_steps"]


    info = {
        "training_method": "force_mlp",
        "dataset": p["dataset"],
        "mode": "force_only",
        "seed": int(seed),
        "params": dict(p),
        "fixed_epochs": fixed,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "optimizer_steps": optimizer_steps,
        "selected_optimizer_steps": selected_steps,
        "early_stopped": early_stopped,
        "warmup_epochs": p["warm"],
        "warmup_epochs_run": warmup_epochs,
        "joint_epochs_run": joint_epochs,

        "warmup_steps_per_epoch": 1,
        "joint_steps_per_epoch": 2,
        "supervised_optimizer_steps": optimizer_steps,
        "n_train": len(tr),
        "n_val": len(va) if va is not None else 0,
        "n_train_subjects": len(torch.unique(subject)),
        "n_parameters": sum(q.numel() for q in model.parameters()),
        "history": history
    }


    info.update({
        "force_mean": float(model.force_mean.item()),
        "force_std": float(model.force_std.item()),
        "spo2_min": model.spo2_min,
        "spo2_max": model.spo2_max,
        "train_loss": train["loss"],
        "train_MAE": train["MAE"],
        "train_RMSE": train["RMSE"],
        "train_bias": train["bias"],

        "val_loss": best_metrics["loss"] if best_metrics else None,
        "val_MAE": best_metrics["MAE"] if best_metrics else None,
        "val_RMSE": best_metrics["RMSE"] if best_metrics else None,
        "val_bias": best_metrics["bias"] if best_metrics else None
    })


    return info

# Only fit() and build_info() are replaced.
# Every optimizer update uses subject-balanced supervised Huber.
# Epochs 1-30: one update per epoch.
# Epochs 31+: two independent supervised updates per epoch.
# Each update performs its own forward/backward/clip/optimizer step.
# Validation RMSE selection starts at epoch 31.
# Patience remains 25 epochs, not 25 optimizer steps.
# Fixed refits retain the final checkpoint without validation.
# optimizer_steps counts all executed updates.
# selected_optimizer_steps counts updates through the restored epoch.
# Maximum optimizer steps: CF=450, WF=270.
# Matches full-model update counts, not objective or computational cost.
# Code has not been execution-tested.
