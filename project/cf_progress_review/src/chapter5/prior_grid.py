# branch_grid.py
from itertools import product




def grid(dataset):
    dataset = dataset.lower()


    if dataset not in ("cf", "wf"):
        raise ValueError(f"Unknown dataset: {dataset}")


    common = {
        "dataset": dataset,
        "ppg_gate": 0.1,
        "lr": 0.003,
        "wd": 0.001,
        "phys": 1.0,
        "delta": 0.1,
        "warm": 30,
        "epochs": 180 if dataset == "cf" else 120,

        "patience": 20,
        "beta": 1.0,
        "norm_corr": True,
        "force_lr": 1.0,
        "force_wd": 0.001
    }


    return [
        {**common, "schedule": schedule, "center": center}
        for schedule, center in product(
            ("joint", "alternating"), (0.0, 1.0)
        )
    ]

# Grid index | Schedule    | Center
#     0      | joint       | 0.0
#     1      | joint       | 1.0
#     2      | alternating | 0.0
#     3      | alternating | 1.0
#
# Maximum optimizer steps per fit:
# CF: 30 + 2 * (180 - 30) = 330
# WF: 30 + 2 * (120 - 30) = 210
#
# Both schedules have identical maximum optimizer-step budgets.
# Actual step counts may differ due to early stopping.
# Compatible with the current branch_fit.py configuration API.
# Not execution-tested.
