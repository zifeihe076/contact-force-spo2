# branch_losses.py
import torch
from torch.nn.functional import smooth_l1_loss


EPS = 1e-8
CF_STEP = 0.2
WF_N_BINS = 5




def validate_vectors(*vectors):
    n = vectors[0].numel()


    if n == 0 or any(x.numel() != n for x in vectors):
        raise ValueError("Empty or inconsistent input lengths.")


    if not all(torch.isfinite(x).all() for x in vectors):
        raise ValueError("Nonfinite inputs.")

# Fit force bins using training rows only.


def fit_force_bins(F_train, dataset):
    F = torch.as_tensor(F_train).detach().reshape(-1).double()
    validate_vectors(F)


    dataset = dataset.lower()


    if dataset == "cf":
        return {"dataset": "cf", "step": CF_STEP}


    if dataset == "wf":
        q = torch.arange(1, WF_N_BINS, device=F.device) / WF_N_BINS
        edges = torch.quantile(F, q.to(F.dtype))


        return {
            "dataset": "wf",
            "edges": torch.unique(edges).cpu()
        }


    raise ValueError(f"Unknown dataset: {dataset}")

def apply_force_bins(F, bins):
    F = torch.as_tensor(F).detach().reshape(-1).double()
    validate_vectors(F)


    if bins["dataset"] == "cf":
        return torch.round(F / bins["step"]).long()


    if bins["dataset"] == "wf":
        edges = bins["edges"].to(device=F.device, dtype=F.dtype)


        return torch.bucketize(
            F.contiguous(), edges.contiguous(), right=True
        ).long()


    raise ValueError("Unknown force bin specification.")

def subject_indices(subject, device):
    subject = torch.as_tensor(subject, device=device).reshape(-1)
    validate_vectors(subject)


    if not torch.equal(subject, subject.round()):
        raise ValueError("Expected integer subject IDs.")


    _, inverse = torch.unique(
        subject.long(), sorted=True, return_inverse=True
    )


    return inverse




def group_mean(values, inverse, n_groups):
    sums = values.new_zeros(n_groups).scatter_add(0, inverse, values)
    counts = torch.bincount(inverse, minlength=n_groups)


    return sums / counts.clamp_min(1).to(values.dtype), counts

# Equal subject weighting, regardless of segment counts.


def subject_balanced_huber(pred, y, subject, beta=1.0):
    pred = pred.reshape(-1)
    y = torch.as_tensor(y, device=pred.device, dtype=pred.dtype).reshape(-1)
    inverse = subject_indices(subject, pred.device)


    validate_vectors(pred, y, inverse)


    if not 0 < float(beta) < float("inf"):
        raise ValueError("Invalid Huber beta.")


    losses = smooth_l1_loss(
        pred, y, beta=beta, reduction="none"
    )


    n_subjects = int(inverse.max().item()) + 1
    means, _ = group_mean(losses, inverse, n_subjects)


    return means.mean()

# Joint subject-force group IDs.


def subject_force_indices(subject, force_bin, device):
    s = subject_indices(subject, device)
    f = torch.as_tensor(force_bin, device=device).reshape(-1)


    validate_vectors(s, f)


    if not torch.equal(f, f.round()):
        raise ValueError("Expected integer force-bin IDs.")


    pairs = torch.stack([s, f.long()], dim=1)


    groups, inverse = torch.unique(
        pairs, dim=0, sorted=True, return_inverse=True
    )


    return groups, inverse

# Center prediction errors within each subject-force group.


def centered_group_errors(pred, y, subject, force_bin):
    pred = pred.reshape(-1)
    y = torch.as_tensor(y, device=pred.device, dtype=pred.dtype).reshape(-1)


    groups, inverse = subject_force_indices(
        subject, force_bin, pred.device
    )


    validate_vectors(pred, y, inverse)


    error = pred - y
    means, counts = group_mean(error, inverse, len(groups))


    centered = error - means[inverse]
    valid = counts[inverse] >= 2


    return centered, valid, groups, inverse, counts

def centered_mse(pred, y, subject, force_bin):
    centered, valid, groups, inverse, counts = centered_group_errors(
        pred, y, subject, force_bin
    )


    if not valid.any():
        # Differentiable zero when all groups are singletons.
        return pred.sum() * 0.0


    squared = centered.square()


    means, _ = group_mean(squared, inverse, len(groups))


    # Equal weighting across eligible subject-force groups.
    return means[counts >= 2].mean()

# Optional support diagnostics.


def centered_support(subject, force_bin):
    groups, inverse = subject_force_indices(
        subject, force_bin, torch.device("cpu")
    )


    counts = torch.bincount(inverse, minlength=len(groups))
    eligible = counts >= 2


    return {
        "n_samples": len(inverse),
        "n_groups": len(groups),
        "n_valid_groups": int(eligible.sum()),
        "n_singleton_groups": int((counts == 1).sum()),
        "n_valid_samples": int(counts[eligible].sum()),
        "n_excluded_samples": int(counts[~eligible].sum())
    }

# Combined loss helper.


def branch_loss(pred, y, subject, force_bin, beta=1.0,
                center_weight=1.0):
    if not 0 <= float(center_weight) < float("inf"):
        raise ValueError("Invalid centered loss weight.")


    huber = subject_balanced_huber(pred, y, subject, beta)
    center = centered_mse(pred, y, subject, force_bin)


    total = huber + center_weight * center


    return total, {
        "loss": float(total.detach()),
        "huber_loss": float(huber.detach()),
        "centered_loss": float(center.detach()),
        "center_weight": float(center_weight),
        **centered_support(subject, force_bin)
    }

# Loss definitions:
#
# Subject-balanced Huber:
#   L_huber = mean_s(mean_i(SmoothL1(pred_i, y_i)))
#
# Within-group centered error:
#   e_i = pred_i - y_i
#   e_centered_i = e_i - mean_group(e)
#
# Centered MSE:
#   L_center = mean_g(mean_i(e_centered_i**2))
#
# Groups are defined by (subject, force_bin).
# Only groups containing at least two samples enter L_center.
# Singleton groups still contribute to L_huber.
#
# Combined loss:
#   L = L_huber + center_weight * L_center

# Integration notes:
# - Fit bins separately inside every inner/outer training split.
# - Never estimate WF quantiles using validation/test force values.
# - CF bins are integer indices round(F / 0.2).
# - WF uses pooled training-force quintiles (four internal edges).
# - Duplicate quantile edges are collapsed; fewer bins may result.
# - Out-of-range validation/test forces enter the extreme bins.
# - Huber uses PyTorch SmoothL1, consistent with ch5_fit.py.
# - Centered MSE uses equal eligible-group weighting, not row weighting.
# - Centering removes group-level offsets but preserves within-group
#   prediction errors.
# - Both losses remain differentiable with respect to predictions.
# - No model architecture changes.
# - Code has not been execution-tested.
