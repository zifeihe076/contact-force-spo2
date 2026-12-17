# r_only.py
import torch


def attach_route(model):
    """Disable force input to force_mlp without changing R correction."""
    def zero_force_input(module, inputs):
        if len(inputs) != 1 or not torch.is_tensor(inputs[0]):
            raise ValueError("Expected one tensor input to force_mlp")
        return (torch.zeros_like(inputs[0]),)

    return model.base.force_mlp.register_forward_pre_hook(zero_force_input)

# Returns a removable hook handle.
# Preserves input shape, dtype, device, parameters and normalization.
# R correction and all other branches remain untouched.
# force_mlp biases remain active; only its input is zeroed.
