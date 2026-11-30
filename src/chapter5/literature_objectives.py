# literature_objectives.py
import math


import torch


DELTA_WEIGHT = 0.1
PHYS_WEIGHT = 0.1
MONO_WEIGHT = 0.1

def validate_minres(controller, bound):
    if controller is None:
        raise ValueError("MinRes requires a controller.")


    if not math.isfinite(controller.scale) or controller.scale <= 0:
        raise ValueError("Invalid MinRes loss scale.")


    if not math.isfinite(controller.dual) or controller.dual < 0:
        raise ValueError("Invalid MinRes dual weight.")


    if not math.isfinite(bound) or bound <= 0:
        raise ValueError("Invalid residual bound.")

def plain_objectives(losses):
    A = losses["main"] + DELTA_WEIGHT * losses["delta"]
    B = losses["physical"]


    return A, B




def minres_objectives(losses, controller, bound):
    bound = float(bound)
    validate_minres(controller, bound)


    scale = controller.scale
    dual = controller.dual


    A = dual * losses["main"] / scale
    A = A + losses["delta"] / bound**2


    B = PHYS_WEIGHT * losses["physical"] / scale
    B = B + MONO_WEIGHT * (
        losses["mono_phys"] + losses["mono_final"]
    )


    return A, B

def objectives(losses, p, controller=None, bound=None):
    if p["minres"]:
        if bound is None:
            raise ValueError("MinRes requires the native residual bound.")


        A, B = minres_objectives(losses, controller, bound)
    else:
        A, B = plain_objectives(losses)


    for name, loss in (("A", A), ("B", B)):
        if not torch.is_tensor(loss) or loss.ndim != 0:
            raise ValueError(f"Expected scalar tensor: {name}")


        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite objective: {name}")


    return A, B

# Integration notes:
# - losses["delta"] is the existing subject-balanced mean(delta**2).
# - Dividing it by bound**2 exactly implements
#   subjectmean((delta / bound)**2) for a fixed scalar bound.
# - bound must be the native residual magnitude bound.
# - bound is not necessarily the native SpO2 range.
# - Monotonicity losses are already normalized by native SpO2 range.
# - MinRes uses dual * main / scale directly, not a hinge penalty.
# - Controller target and dual updates remain external.
# - No centered loss, masking loss or ranking loss is added.
# - No additional forward passes or gradient detachment.
# - Returns exactly two scalar tensors: A, B.
# - PCGrad can operate directly on these two objectives.
# - Code has not been execution-tested.
