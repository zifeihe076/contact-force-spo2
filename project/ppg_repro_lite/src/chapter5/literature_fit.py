# literature_fit.py
from contextvars import ContextVar
from threading import RLock


import torch


import branch_fit as bf
from branch_fit import *


from literature_controller import MinResController
from literature_losses import literature_losses, literature_diagnostics
from literature_objectives import objectives
from literature_pcgrad import pcgrad_backward


_CONTEXT = ContextVar("literature_context", default=None)
_LOCK = RLock()


_ORIGINAL_STEP = bf.optimization_step
_ORIGINAL_EPOCH = bf.train_epoch

def validate_literature_config(p):
    for key in ("pcgrad", "minres"):
        if not isinstance(p[key], bool):
            raise ValueError(f"{key} must be boolean.")


    if p["schedule"] != "joint":
        raise ValueError("Literature training requires joint schedule.")


    if p["center"] != 0:
        raise ValueError("Centered loss must be disabled.")


    if p["ppg_gate"] != 1.0:
        raise ValueError("Expected full PPG gate.")

def prepare_context(raw, F, y, subject, tr, p):
    validate_literature_config(p)


    raw, F, y = bf.prepare_data(raw, F, y)
    tr = bf.validate_indices(tr, len(raw))
    subject = bf.prepare_subjects(subject, len(raw))


    controller = None


    if p["minres"]:
        controller = MinResController(
            y[tr], subject[tr], beta=p["beta"]
        )


    return {
        "controller": controller,
        "n_train": len(tr),
        "pcgrad": p["pcgrad"],
        "minres": p["minres"]
    }

def get_context():
    context = _CONTEXT.get()


    if context is None:
        raise RuntimeError("Missing literature training context.")


    return context

def residual_bound(model):
    # Adapt this field name if the native trainer uses another name.
    if not hasattr(model.cfg, "delta_max"):
        raise AttributeError("Native residual bound cfg.delta_max missing.")


    bound = float(model.cfg.delta_max)


    if not 0 < bound < float("inf"):
        raise ValueError("Invalid native residual bound.")


    return bound

def compute_objectives(model, batch, p):
    raw, F, y, subject, force_bin = batch
    context = get_context()


    if len(raw) != context["n_train"]:
        raise ValueError("Unexpected training batch size.")


    losses = bf.compute_losses(model, *batch, p)
    bound = None


    if p["minres"]:
        bound = residual_bound(model)
        losses.update(literature_losses(model, raw, F))


    A, B = objectives(
        losses, p,
        controller=context["controller"],
        bound=bound
    )


    return A, B, losses

def objective_diagnostics(model, A, B, losses, p):
    info = bf.loss_diagnostics(losses, A + B, p)
    controller = get_context()["controller"]


    info.update({
        "objective_A": float(A.detach()),
        "objective_B": float(B.detach()),
        "pcgrad_enabled": p["pcgrad"],
        "minres_enabled": p["minres"]
    })


    if controller is not None:
        info.update(literature_diagnostics(model, losses))
        info.update({
            "minres_scale": controller.scale,
            "minres_target": controller.target,
            "minres_dual_used": controller.dual,
            "minres_residual_bound": residual_bound(model)
        })


    return info

def joint_step(model, optimizer, batch, p):
    model.train()
    bf.set_trainable(model, "joint")


    optimizer.zero_grad(set_to_none=True)


    A, B, losses = compute_objectives(model, batch, p)
    total = A + B


    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite literature objective.")


    info = objective_diagnostics(model, A, B, losses, p)


    stats = pcgrad_backward(
        loss1=A,
        loss2=B,
        params=bf.physical_parameters(model),
        enabled=p["pcgrad"]
    )

    active = [q for q in model.parameters() if q.requires_grad]


    grad_norm = torch.nn.utils.clip_grad_norm_(
        active, bf.GRAD_CLIP, error_if_nonfinite=True
    )


    optimizer.step()


    info.update(stats)
    info.update({
        "grad_norm": float(grad_norm),
        "n_trainable_params": sum(q.numel() for q in active)
    })


    return info

def optimization_step(model, optimizer, batch, p, stage):
    if stage == "physical":
        info = _ORIGINAL_STEP(model, optimizer, batch, p, stage)


        info.update({
            "pcgrad_enabled": p["pcgrad"],
            "pcgrad_applied": False,
            "minres_enabled": p["minres"],
            "literature_objectives_active": False
        })


        return info


    if stage != "joint":
        raise ValueError(f"Unsupported literature stage: {stage}")


    info = joint_step(model, optimizer, batch, p)
    info["literature_objectives_active"] = True


    return info

@torch.no_grad()
def evaluate_training(model, batch, p):
    flags = [(m, m.training) for m in model.modules()]
    model.eval()


    try:
        A, B, losses = compute_objectives(model, batch, p)


        info = objective_diagnostics(model, A, B, losses, p)


        return info, losses["main"].detach()


    finally:
        for module, flag in flags:
            module.training = flag

def update_controller(main_loss, epoch):
    controller = get_context()["controller"]


    if controller is None:
        return {
            "minres_updated": False,
            "minres_n_updates": 0
        }


    info = controller.update(main_loss, int(epoch))
    info["minres_updated"] = True


    return info

def warmup_epoch(model, optimizer, batch, p, epoch):
    info = optimization_step(
        model, optimizer, batch, p, "physical"
    )


    if p["minres"]:
        evaluated = bf.evaluate_losses(model, batch, p)


        info.update(update_controller(
            evaluated["data_loss"], epoch
        ))
    else:
        info.update(update_controller(None, epoch))


    info.update({
        "warmup": True,
        "training_stage": "physical_warmup",
        "n_optimizer_steps": 1
    })


    return info

def joint_epoch(model, optimizer, batch, p, epoch):
    first = optimization_step(
        model, optimizer, batch, p, "joint"
    )


    second = optimization_step(
        model, optimizer, batch, p, "joint"
    )


    info, main_loss = evaluate_training(model, batch, p)


    info.update({
        "warmup": False,
        "training_stage": "joint",
        "n_optimizer_steps": 2,
        "step1_loss": first["loss"],
        "step2_loss": second["loss"],
        "step1_grad_norm": first["grad_norm"],
        "step2_grad_norm": second["grad_norm"],
        "grad_norm": max(first["grad_norm"], second["grad_norm"])
    })

    for prefix, step in (("step1", first), ("step2", second)):
        for key, value in step.items():
            if key.startswith(("pcgrad_", "task1_", "task2_")):
                info[f"{prefix}_{key}"] = value


            elif key in (
                "grad_dot", "grad_cosine", "projected_cosine",
                "original_sum_norm", "projected_sum_norm",
                "projection_change_norm", "both_unused_tensors",
                "objective_A", "objective_B", "minres_dual_used"
            ):
                info[f"{prefix}_{key}"] = value


    info["pcgrad_conflict_steps"] = sum(
        int(step["pcgrad_conflict"]) for step in (first, second)
    )

    info["pcgrad_applied_steps"] = sum(
        int(step["pcgrad_applied"]) for step in (first, second)
    )


    info.update(update_controller(main_loss, epoch))


    return info




def train_epoch(model, optimizer, batch, p, epoch):
    if epoch < p["warm"]:
        return warmup_epoch(model, optimizer, batch, p, epoch)


    return joint_epoch(model, optimizer, batch, p, epoch)

def install_wrappers():
    previous = {
        "optimization_step": bf.optimization_step,
        "train_epoch": bf.train_epoch
    }


    bf.optimization_step = optimization_step
    bf.train_epoch = train_epoch


    return previous




def restore_wrappers(previous):
    for name, function in previous.items():
        setattr(bf, name, function)

def selected_controller_state(controller, info):
    if controller is None:
        return None


    best_epoch = int(info["best_epoch"])
    history = info["history"]


    rows = [row for row in history if row["epoch"] == best_epoch]


    if len(rows) != 1:
        raise ValueError("Missing selected controller history.")


    row = rows[0]


    return {
        **controller.state_dict(),
        "dual": float(row["minres_dual_after"]),
        "last_epoch": int(row["minres_epoch"]),
        "n_updates": int(row["minres_n_updates"])
    }

def validate_fit_budget(info, p, controller):
    epochs = int(info["epochs_run"])


    expected = min(epochs, p["warm"])
    expected += 2 * max(0, epochs - p["warm"])


    if info["optimizer_steps"] != expected:
        raise RuntimeError("Unexpected optimizer-step budget.")


    if controller is not None:
        if controller.n_updates != epochs:
            raise RuntimeError("Expected one dual update per epoch.")


        if controller.last_epoch != epochs - 1:
            raise RuntimeError("Unexpected final controller epoch.")


    if len(info["history"]) != epochs:
        raise RuntimeError("Incomplete training history.")

def attach_fit_metadata(info, context, p):
    controller = context["controller"]


    validate_fit_budget(info, p, controller)


    info.update({
        "training_method": "literature",
        "pcgrad": p["pcgrad"],
        "minres": p["minres"],
        "controller_split": "train_only",
        "controller_update_frequency": "once_per_epoch",
        "controller_updates_during_warmup": True,
        "controller_n_updates": (
            controller.n_updates if controller is not None else 0
        ),
        "controller_final_state": (
            controller.state_dict() if controller is not None else None
        ),

        "controller_selected_state": selected_controller_state(
            controller, info
        ),
        "monotonicity_enabled": p["minres"],
        "monotonicity_n_probes": min(64, context["n_train"]),
        "monotonicity_log_step": 0.01,
        "shared_gradient_parameters": "r_correction_mlp,alpha_raw,beta",
        "joint_steps_per_epoch": 2,
        "warmup_steps_per_epoch": 1
    })


    return info

def fit_once(trainer, raw, F, y, subject, tr, va,
             p, seed, mode, epochs=None):
    with _LOCK:
        context = prepare_context(raw, F, y, subject, tr, p)


        token = _CONTEXT.set(context)
        previous = install_wrappers()


        try:
            model, info = bf.fit_once(
                trainer, raw, F, y, subject,
                tr, va, p, seed, mode, epochs=epochs
            )


            info = attach_fit_metadata(info, context, p)


        finally:
            restore_wrappers(previous)
            _CONTEXT.reset(token)


    return model, info

# Integration notes:
# - No edits to branch_fit.py or model architecture.
# - Original physical warmup objective is preserved.
# - Two joint optimizer steps per post-warmup epoch.
# - PCGrad projects the weighted A/B objectives directly.
# - Nonshared gradients use ordinary A+B backward propagation.
# - Gradient clipping occurs after projection.
# - Controller initialized independently for every training split.
# - Dual remains fixed during both joint optimizer steps.
# - Dual updated once per epoch, including warmup.
# - Monotonicity probes use training rows only.
# - Validation RMSE selection and early stopping remain unchanged.
# - Final and selected-epoch controller states are recorded separately.
# - Original patched functions are restored after exceptions.

# Assumptions and limitations:
# - cfg.delta_max is an assumed native residual-bound field name;
#   verify it against both original trainers before execution.
# - Assumes the existing branch_fit helper signatures are unchanged.
# - Assumes zero-based training epochs and one-based history epochs.
# - Warmup dual updates are intentional; MinRes objectives remain inactive.
# - Plain objectives fix delta weight=.1 and physical weight=1.
# - PCGrad-disabled steps still compute gradient diagnostics.
# - MinRes adds finite-difference forwards, increasing runtime.
# - Equal optimizer-step budgets do not imply equal computational costs.
# - Temporary patching is not safe alongside concurrent direct
#   branch_fit.fit_once() calls in the same process.
# - Checkpoint writers must explicitly save controller_selected_state
#   if controller state is needed for subsequent training.
# - Code has not been execution-tested.


def residual_bound(model):
    if not hasattr(model.cfg, "delta_spo2_max"):
        raise AttributeError("Native cfg.delta_spo2_max missing.")


    bound = float(model.cfg.delta_spo2_max)


    if not 0 < bound < float("inf"):
        raise ValueError("Invalid native residual bound.")


    return bound

def warmup_epoch(model, optimizer, batch, p, epoch):
    info = optimization_step(
        model, optimizer, batch, p, "physical"
    )


    controller = get_context()["controller"]


    info.update({
        "warmup": True,
        "training_stage": "physical_warmup",
        "n_optimizer_steps": 1,
        "minres_updated": False,
        "minres_n_updates": 0
    })


    if controller is not None:
        info.update(warmup_controller_diagnostics(controller))


    return info

def warmup_controller_diagnostics(controller):
    return {
        "minres_scale": controller.scale,
        "minres_target": controller.target,
        "minres_dual_before": controller.dual,
        "minres_dual_after": controller.dual,
        "minres_dual_increment": 0.0,
        "minres_dual_capped": False,
        "minres_epoch": controller.last_epoch,
        "minres_n_updates": controller.n_updates,
        "minres_updated": False
    }

def train_epoch(model, optimizer, batch, epoch, p):
    if epoch < p["warm"]:
        return warmup_epoch(model, optimizer, batch, p, epoch)


    return joint_epoch(model, optimizer, batch, p, epoch)

def selected_controller_state(controller, info):
    if controller is None:
        return None


    best_epoch = int(info["best_epoch"])
    history = info["history"]


    rows = [row for row in history if row["epoch"] == best_epoch]


    if len(rows) != 1:
        raise ValueError("Missing selected controller history.")


    row = rows[0]


    return {
        **controller.state_dict(),
        "dual": float(row["minres_dual_after"]),
        "last_epoch": int(row["minres_epoch"]),
        "n_updates": int(row["minres_n_updates"])
    }

def validate_fit_budget(info, p, controller):
    epochs = int(info["epochs_run"])
    warmup_epochs = min(epochs, p["warm"])
    joint_epochs = max(0, epochs - p["warm"])


    expected_steps = warmup_epochs + 2 * joint_epochs


    if info["optimizer_steps"] != expected_steps:
        raise RuntimeError("Unexpected optimizer-step budget.")


    if len(info["history"]) != epochs:
        raise RuntimeError("Incomplete training history.")


    if controller is not None:
        if controller.n_updates != joint_epochs:
            raise RuntimeError("Unexpected dual update count.")


        expected_last = epochs - 1 if joint_epochs else -1


        if controller.last_epoch != expected_last:
            raise RuntimeError("Unexpected final controller epoch.")

        updates = [
            row for row in info["history"]
            if row["minres_updated"]
        ]


        if len(updates) != joint_epochs:
            raise RuntimeError("Controller history count mismatch.")


        for i, row in enumerate(info["history"]):
            expected = max(0, i + 1 - p["warm"])


            if row["minres_n_updates"] != expected:
                raise RuntimeError("Incorrect cumulative dual count.")


            if bool(row["minres_updated"]) != (i >= p["warm"]):
                raise RuntimeError("Incorrect dual update stage.")


        if joint_epochs == 0 and controller.dual != 0.1:
            raise RuntimeError("Dual changed during warmup.")

def attach_fit_metadata(info, context, p):
    controller = context["controller"]
    validate_fit_budget(info, p, controller)


    epochs = int(info["epochs_run"])
    warmup_epochs = min(epochs, p["warm"])
    joint_epochs = max(0, epochs - p["warm"])


    info.update({
        "training_method": "literature",
        "pcgrad": p["pcgrad"],
        "minres": p["minres"],
        "controller_split": "train_only",
        "controller_update_frequency": "once_per_joint_epoch",
        "controller_updates_during_warmup": False,
        "controller_n_updates": (
            controller.n_updates if controller is not None else 0
        ),
        "controller_final_state": (
            controller.state_dict() if controller is not None else None
        ),

        "controller_selected_state": selected_controller_state(
            controller, info
        ),
        "warmup_epochs_run": warmup_epochs,
        "joint_epochs_run": joint_epochs,
        "warmup_only_fit": joint_epochs == 0,
        "monotonicity_enabled": p["minres"],
        "monotonicity_active": p["minres"] and joint_epochs > 0,
        "monotonicity_n_probes": (
            min(64, context["n_train"])
            if p["minres"] and joint_epochs > 0 else 0
        ),
        "monotonicity_log_step": 0.01,
        "shared_gradient_parameters": "r_correction_mlp,alpha_raw,beta",
        "joint_steps_per_epoch": 2,
        "warmup_steps_per_epoch": 1
    })


    return info

# Patch guarantees:
# - Uses cfg.delta_spo2_max.
# - Matches branch_fit.train_epoch argument order.
# - Original physical warmup optimization remains unchanged.
# - No controller updates or extra evaluation during warmup.
# - Dual remains 0.1 throughout warmup.
# - Two joint steps followed by exactly one dual update.
# - Warmup-only controller state: dual=.1, last_epoch=-1, updates=0.
# - Selected controller state follows the restored model epoch.
# - MinRes-disabled fits have no controller state.
# - Existing wrapper installation/restoration remains unchanged.
# - Assumes zero-based epoch arguments and one-based history epochs.
# - Warmup-only support assumes branch_fit permits fixed warmup-only fits.
# - Code has not been execution-tested.
