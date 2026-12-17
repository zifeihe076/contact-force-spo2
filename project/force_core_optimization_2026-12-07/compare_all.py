# compare_all.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import compare_final as cf
import compare_rounds as cr

ROUND4_MODELS = ("no_force","R_force","logR_force")
ROUND4_SEEDS = (2026,)

_original_load_all = cf.load_all
_original_label = cf.label


def load_all(root,controls,inputs):
    d = _original_load_all(root,controls,inputs)
    path = root/"round4"/"test_predictions.csv"
    cr.verify_manifest(path,"round4",inputs)
    r = pd.read_csv(path,float_precision="round_trip")

    cols = ["dataset","model","seed","subject","row_id",
            "y_true","y_hat","neutral_y_hat"]
    cr.require(set(cols)<=set(r),"Missing round4 columns")
    cr.require(len(r)>0 and not r[cols].isna().any().any(),"Missing round4 values")
    cr.require(np.isfinite(r[["y_true","y_hat","neutral_y_hat"]]).all().all(),
               "Nonfinite round4 predictions")
    cr.require(not r.duplicated(["dataset","model","seed","row_id"]).any(),
               "Duplicate round4 rows")
    cr.require("split" in r and r.split.eq("test").all(),"Non-test round4 rows")
    cr.require(set(r.dataset)==set(d.dataset),"Round4 dataset coverage")

    r["source"] = "round4"
    r["model_id"] = "round4/"+r.model.astype(str)

    for dataset,g in r.groupby("dataset"):
        cr.require(set(g.model)==set(ROUND4_MODELS),"Round4 model coverage")
        keys = ["row_id","subject","y_true"]
        ref = d[d.dataset.eq(dataset)&d.model_id.eq("round1/no_force")]
        ref = ref[keys].sort_values("row_id").reset_index(drop=True)
        for model,h in g.groupby("model"):
            cr.require(set(h.seed)==set(ROUND4_SEEDS),"Round4 seed coverage")
            x = h[keys].sort_values("row_id").reset_index(drop=True)
            pd.testing.assert_frame_equal(
                x,ref,check_dtype=False,check_exact=True)
            if model=="no_force":
                np.testing.assert_array_equal(h.y_hat,h.neutral_y_hat)
            if "strength" in h:
                z = h[h.strength.eq(0.)]
                np.testing.assert_array_equal(z.y_hat,z.neutral_y_hat)

    # Register only after inherited loading and parity checks finish.
    cr.MODELS["round4"] = ROUND4_MODELS
    inputs["source/compare_all"] = cr.evidence(cr.Path(__file__).resolve())
    return pd.concat([d,r],ignore_index=True,sort=False)


def label(model_id):
    source,model = model_id.split("/",1)
    if source=="round4":
        return "R4: "+model.replace("_"," ")
    return _original_label(model_id)


def plot_compact_mae(m,out):
    d = m[m.condition.eq("natural")]
    datasets = sorted(d.dataset.unique())
    order = cr.model_order(d)
    height = max(4.5,.29*len(order)+1.2)

    fig,axes = plt.subplots(
        1,len(datasets),figsize=(4.3*len(datasets)+2.5,height),
        squeeze=False,sharey=True)

    y = np.arange(len(order))
    for i,dataset in enumerate(datasets):
        ax = axes[0,i]
        g = d[d.dataset.eq(dataset)].set_index("model_id")
        cr.require(set(g.index)==set(order),"MAE figure model coverage")
        g = g.loc[order]
        values = g.MAE.to_numpy(dtype=float)

        ax.barh(y,values,color=cr.COLORS["MAE"],height=.68)
        ax.set_yticks(y,[label(k) for k in order])
        ax.set_title(dataset.upper())
        ax.set_xlabel("Person-balanced MAE (pp)")
        ax.set_xlim(0,max(float(values.max())*1.23,.1))
        ax.grid(axis="x",alpha=.2)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y",labelleft=i==0,length=0)

        for j,value in enumerate(values):
            ax.text(value+.012*ax.get_xlim()[1],j,f"{value:.3f}",
                    va="center",fontsize=8)

        for j in range(1,len(order)):
            if order[j].split("/")[0]!=order[j-1].split("/")[0]:
                ax.axhline(j-.5,color=".65",lw=.6,ls="--")

        for spine in ("top","right"):
            ax.spines[spine].set_visible(False)

    axes[0,0].invert_yaxis()
    fig.suptitle("Held-out SpO2 MAE across all models",fontsize=12)
    fig.tight_layout()
    cr.save_fig(fig,out,"compact_MAE_comparison")


def main():
    original_models = dict(cr.MODELS)
    original_plot = cr.plot_overview
    original_write = cr.write_json
    original_cf_load = cf.load_all
    original_cf_label = cf.label

    def extended_plot(m,out):
        original_plot(m,out)
        plot_compact_mae(m,out)

    def extended_write(path,obj):
        if cr.Path(path).name=="summary.json":
            obj = dict(obj)
            obj.update(
                round4_included=True,
                round4_models=list(ROUND4_MODELS),
                round4_seeds=list(ROUND4_SEEDS),
                round_seeds_by_source={
                    "round1":[2026],
                    "round2":[2026],
                    "round3":list(cf.ROUND3_SEEDS),
                    "round4":list(ROUND4_SEEDS),
                    "control":list(cr.CONTROL_SEEDS)},
                n_figures=3,
                compact_MAE_figure=True,
                compact_MAE_condition="natural",
                round4_distortion_fit_label_free=True,
                round4_hyperparameter_selection_supervised=True,
                cross_round_single_factor_isolation=False,
                causal_effect_identified=False)
            obj.pop("round_seeds",None)
        original_write(path,obj)

    cf.load_all = load_all
    cf.label = label
    cr.plot_overview = extended_plot
    cr.write_json = extended_write

    try:
        cf.main()
    finally:
        cf.load_all = original_cf_load
        cf.label = original_cf_label
        cr.plot_overview = original_plot
        cr.write_json = original_write
        cr.MODELS.clear()
        cr.MODELS.update(original_models)


if __name__=="__main__":
    main()


# Usage:
# python compare_all.py --root force_study \
#     --controls bias_study --out all_comparison
#
# Required study directories:
#   force_study/round1/
#   force_study/round2/
#   force_study/round3/
#   force_study/round4/
#   bias_study/normalized/
#
# Inherited aggregation from compare_final:
#   Round1:   seed2026
#   Round2:   seed2026
#   Round3:   seeds2026/2027/2028
#   Round4:   seed2026
#   Controls: seeds2026/2027/2028
#
# Round4 automatically receives one-seed aggregation through
# compare_final.aggregate(); no aggregate override is necessary.
#
# All models retained:
#   Round1: 4 models
#   Round2: 4 models
#   Round3: 2 models
#   Round4: 3 models
#   Plus every archived control model.
#
# Reuses 10000 paired-person bootstrap draws per comparison.
# Includes all natural-model pairs and force-neutral comparisons.
# Positive gain = baseline error minus candidate error.
# Metrics averaged across seeds before equal-person aggregation.
#
# Figures (PNG and PDF):
#   overview_metrics
#   overview_force_neutral_gains
#   compact_MAE_comparison
#
# Compact MAE figure preserves model order and uses one MAE color.
# All figures are generated before the inherited output hash manifest.
# Original compare_final.py and compare_rounds.py remain unchanged.
# Temporary overrides are restored even when execution fails.
#
# Limitations:
# - Assumes the previously supplied compare_final/compare_rounds APIs.
# - Bootstrap intervals are not multiplicity-adjusted.
# - Unequal seed counts do not quantify equivalent training uncertainty.
# - Cross-round differences do not isolate individual design changes.
# - Label-free distortion does not establish causal identification.
# - Not execution-tested.
