# literature_pcgrad.py
import torch


EPS = 1e-12




def shared_parameters(params):
    result, seen = [], set()


    for p in params:
        if p.requires_grad and id(p) not in seen:
            result.append(p)
            seen.add(id(p))


    if not result:
        raise ValueError("No trainable shared parameters.")


    return result

def task_gradients(loss, params):
    if loss.numel() != 1:
        raise ValueError("Expected a scalar task loss.")


    if not loss.requires_grad:
        return tuple(None for _ in params)


    return torch.autograd.grad(
        loss, params,
        retain_graph=True,
        create_graph=False,
        allow_unused=True
    )




def flatten_gradients(grads, params):
    return torch.cat([
        (torch.zeros_like(p) if g is None else g.detach())
        .reshape(-1).double()
        for g, p in zip(grads, params)
    ])

def symmetric_projection(g1, g2):
    if g1.shape != g2.shape:
        raise ValueError("Gradient shape mismatch.")


    if not torch.isfinite(g1).all() or not torch.isfinite(g2).all():
        raise ValueError("Nonfinite task gradients.")


    dot = torch.dot(g1, g2)
    norm1_sq = torch.dot(g1, g1)
    norm2_sq = torch.dot(g2, g2)


    conflict = bool(
        dot < 0 and norm1_sq > 0 and norm2_sq > 0
    )


    if conflict:
        p1 = g1 - (dot / norm2_sq) * g2
        p2 = g2 - (dot / norm1_sq) * g1
    else:
        p1, p2 = g1, g2


    return p1, p2, conflict

def gradient_cosine(g1, g2):
    denominator = g1.norm() * g2.norm()


    if denominator.item() == 0:
        return None


    return float(
        (torch.dot(g1, g2) / denominator).clamp(-1, 1)
    )




def projection_stats(g1, g2, p1, p2, conflict):
    original = g1 + g2
    projected = p1 + p2


    return {
        "pcgrad_conflict": conflict,
        "grad_dot": float(torch.dot(g1, g2)),
        "grad_cosine": gradient_cosine(g1, g2),
        "projected_cosine": gradient_cosine(p1, p2),

        "task1_grad_norm": float(g1.norm()),
        "task2_grad_norm": float(g2.norm()),
        "task1_projected_norm": float(p1.norm()),
        "task2_projected_norm": float(p2.norm()),
        "original_sum_norm": float(original.norm()),
        "projected_sum_norm": float(projected.norm()),
        "projection_change_norm": float((projected - original).norm()),
        "task1_zero_grad": bool(g1.norm() == 0),
        "task2_zero_grad": bool(g2.norm() == 0)
    }

def unflatten_gradients(vector, params, grads1, grads2):
    result = []
    offset = 0


    for p, a, b in zip(params, grads1, grads2):
        end = offset + p.numel()


        if a is None and b is None:
            result.append(None)
        else:
            grad = vector[offset:end].reshape_as(p)
            result.append(grad.to(device=p.device, dtype=p.dtype))


        offset = end


    if offset != vector.numel():
        raise ValueError("Gradient vector length mismatch.")


    return tuple(result)

def pcgrad(loss1, loss2, params, enabled=True):
    params = shared_parameters(params)


    grads1 = task_gradients(loss1, params)
    grads2 = task_gradients(loss2, params)


    g1 = flatten_gradients(grads1, params)
    g2 = flatten_gradients(grads2, params)


    p1, p2, conflict = symmetric_projection(g1, g2)


    if not enabled:
        p1, p2 = g1, g2


    merged = unflatten_gradients(
        p1 + p2, params, grads1, grads2
    )


    stats = projection_stats(g1, g2, p1, p2, conflict)

    stats.update({
        "pcgrad_enabled": bool(enabled),
        "pcgrad_applied": bool(enabled and conflict),
        "n_shared_tensors": len(params),
        "n_shared_parameters": sum(p.numel() for p in params),
        "task1_unused_tensors": sum(g is None for g in grads1),
        "task2_unused_tensors": sum(g is None for g in grads2),
        "both_unused_tensors": sum(
            a is None and b is None
            for a, b in zip(grads1, grads2)
        )
    })


    return params, merged, stats

@torch.no_grad()
def replace_task_gradients(params, projected, original):
    for p, new, old in zip(params, projected, original):
        if new is None:
            continue


        correction = new if old is None else new - old


        if p.grad is None:
            p.grad = correction.detach().clone()
        else:
            p.grad.add_(correction)

def pcgrad_backward(loss1, loss2, params, auxiliary=None, enabled=True):
    params, projected, stats = pcgrad(
        loss1, loss2, params, enabled=enabled
    )


    total = loss1 + loss2


    if auxiliary is not None:
        total = total + auxiliary


    if enabled and stats["pcgrad_applied"]:
        original = task_gradients(loss1 + loss2, params)
        total.backward()
        replace_task_gradients(params, projected, original)
    else:
        total.backward()


    return stats

# Integration notes and limitations:
# - Symmetric two-task PCGrad, without randomized projection order.
# - Both projections use the original task gradients.
# - Projected gradients are summed, not averaged.
# - autograd.grad retains the graph for subsequent backward().
# - Unused gradients are represented by zeros during projection.
# - Parameters unused by both tasks retain None task gradients.
# - Zero-norm gradients never trigger division.
# - Undefined cosine is returned as None.
# - Projection arithmetic uses float64 for numerical stability.
# - Returned gradients preserve original parameter shapes and dtypes.
# - Nonshared and auxiliary gradients remain unchanged.
# - Disabled PCGrad uses ordinary backward propagation.
# - Caller must clear gradients before pcgrad_backward().
# - Assumes dense gradients and shared parameters on one device.
# - Apply gradient clipping after PCGrad, before optimizer.step().
# - No higher-order differentiation through gradient projection.
# - Code has not been execution-tested.
