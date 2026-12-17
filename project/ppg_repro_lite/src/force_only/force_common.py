# force_common.py
import random


import numpy as np
import torch




def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)




def snapshot(model):
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
# No model or trainer imports.
# Seeds Python, NumPy and PyTorch RNGs.
# Snapshot includes parameters and registered buffers.
# Snapshot tensors are detached, cloned and stored on CPU.
# No changes to the existing fit/build_info functions.
# Code has not been execution-tested.
