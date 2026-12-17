# ch5_model.py
import torch


from ch5_model_base import *
from ch5_model_base import Ch5Model as BaseCh5Model




class Ch5Model(BaseCh5Model):
    def __init__(self, trainer, raw, F, seed=2026,
                 mode="full", norm_corr=True):
        super().__init__(
            trainer, raw, F, seed=seed,
            mode=mode, norm_corr=norm_corr
        )


        self.register_buffer(
            "ppg_gate", torch.tensor(1.0, dtype=torch.float32)
        )

        self._ppg_handle = self.base.phys_mlp.register_forward_hook(
            self._gate_ppg
        )


    def _gate_ppg(self, module, inputs, output):
        return output * self.ppg_gate


    @torch.no_grad()
    def set_ppg_gate(self, value):
        value = float(value)


        if not 0.0 <= value <= 1.0:
            raise ValueError("ppg_gate must be finite and in [0, 1].")


        self.ppg_gate.fill_(value)

# Only validation changed.
# Accepts all finite values in [0, 1], including 0.1 and 0.25.
# Rejects NaN, +/-Inf and out-of-range values.
# All other behavior remains unchanged.
