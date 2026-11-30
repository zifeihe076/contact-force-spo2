# literature_controller.py
import math


import torch


from branch_losses import subject_balanced_huber


EPS = 1e-4
TARGET_RATIO = 0.9
DUAL_INIT = 0.1
DUAL_LR = 0.1
DUAL_CAP = 10.0

@torch.no_grad()
def training_loss_scale(y, subject, beta=1.0):
    y = torch.as_tensor(y, dtype=torch.float32).reshape(-1)
    subject = torch.as_tensor(subject, device=y.device).reshape(-1)


    if not y.numel() or len(y) != len(subject):
        raise ValueError("Invalid training input lengths.")


    if not torch.isfinite(y).all() or not torch.isfinite(subject).all():
        raise ValueError("Nonfinite training inputs.")


    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("Invalid Huber beta.")


    if not torch.equal(subject, subject.round()):
        raise ValueError("Subject IDs must be integers.")


    subjects = torch.unique(subject)
    means = torch.stack([y[subject == s].mean() for s in subjects])

    mean_label = means.mean()
    constant_pred = mean_label.expand_as(y)


    loss = subject_balanced_huber(
        constant_pred, y, subject, beta=beta
    )


    return max(float(loss.item()), EPS)

class MinResController:
    def __init__(self, y_train, subject_train, beta=1.0):
        self.scale = training_loss_scale(
            y_train, subject_train, beta
        )


        self.target = TARGET_RATIO * self.scale
        self.dual = DUAL_INIT
        self.beta = float(beta)
        self.last_epoch = -1
        self.n_updates = 0


    def normalized_loss(self, loss):
        return loss / self.scale


    def violation(self, loss):
        return torch.relu(
            self.normalized_loss(loss) - TARGET_RATIO
        )

    def penalty(self, loss):
        return self.dual * self.normalized_loss(loss)


    def objective(self, residual_loss, supervised_loss):
        return residual_loss + self.penalty(supervised_loss)


    @torch.no_grad()
    def update(self, loss, epoch):
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Invalid epoch index.")


        if epoch <= self.last_epoch:
            raise ValueError("Duplicate or out-of-order dual update.")


        value = float(torch.as_tensor(loss).detach().item())


        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid training loss.")


        violation = max(0.0, value / self.scale - TARGET_RATIO)

        before = self.dual
        self.dual = min(DUAL_CAP, before + DUAL_LR * violation)


        self.last_epoch = epoch
        self.n_updates += 1


        return {
            "minres_scale": self.scale,
            "minres_target": self.target,
            "minres_train_loss": value,
            "minres_normalized_loss": value / self.scale,
            "minres_violation": violation,
            "minres_dual_before": before,
            "minres_dual_after": self.dual,
            "minres_dual_increment": self.dual - before,
            "minres_dual_capped": self.dual >= DUAL_CAP,
            "minres_epoch": epoch,
            "minres_n_updates": self.n_updates
        }

    def state_dict(self):
        return {
            "scale": self.scale,
            "target": self.target,
            "dual": self.dual,
            "beta": self.beta,
            "last_epoch": self.last_epoch,
            "n_updates": self.n_updates,
            "target_ratio": TARGET_RATIO,
            "dual_init": DUAL_INIT,
            "dual_lr": DUAL_LR,
            "dual_cap": DUAL_CAP
        }

# Scale: subject-balanced Huber with equal-subject mean prediction.
# Scale floor: 1e-4.
# Target: 0.9 * scale.
# Objective: residual_loss + dual * supervised_loss / scale.
# ReLU applies only to the dual update, not the objective.
# Dual initialization, update rule, cap and API are preserved.
# Duplicate and out-of-order epoch updates are rejected.
# No validation inputs or model parameter updates.
# Code has not been execution-tested.
