# literature_grid.py
from itertools import product
from prior_grid import grid as prior_grid




def grid(dataset):
    if dataset not in ("cf", "wf"):
        raise ValueError(f"Unknown dataset: {dataset}")


    base = dict(prior_grid(dataset)[0])
    base.update({
        "schedule": "joint",
        "center": 0.0,
        "ppg_gate": 1.0,
        "warm": 30,
        "epochs": 240 if dataset == "cf" else 150,
        "patience": 25
    })

    return [
        {
            **base,
            "pcgrad": pcgrad,
            "minres": minres
        }
        for pcgrad, minres in product(
            (False, True), repeat=2
        )
    ]

# Shared configuration:
# - Joint training, centered loss disabled.
# - Full PPG gate (1.0).
# - Warmup: 30 epochs.
# - Epoch cap: CF=240, WF=150.
# - Patience: 25.
# - All other hyperparameters inherited from prior_grid.
# - Only pcgrad and minres method flags are added.
# - No additional loss weights or tuning dimensions.
# - Assumes prior_grid(dataset)[0] contains the intended defaults.
# - Code has not been execution-tested.
