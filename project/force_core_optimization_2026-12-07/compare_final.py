# compare_final.py
import numpy as np
import pandas as pd

import compare_rounds as cr

ROUND3_MODELS = ("full","no_force")
ROUND3_SEEDS = (2026,2027,2028)

# Preserve original functions before overriding.
_original_load_all = cr.load_all
_original_label = cr.label
_original_aggregate = cr.aggregate


def load_all(root,controls,inputs):
    d = _original_load_all(root,controls,inputs)

    path = root/"round3"/"test_predictions.csv"
    cr.verify_manifest(path,"round3",inputs)
    r = pd.read_csv(path,float_precision="round_trip")

    cols = ["dataset","model","seed","subject","row_id",
            "y_true","y_hat","neutral_y_hat"]
    cr.require(set(cols)<=set(r),"Missing round3 columns")
    cr.require(len(r)>0 and not r[cols].isna().any().any(),"Missing round3 values")
    cr.require(np.isfinite(r[["y_true","y_hat","neutral_y_hat"]]).all().all(),
               "Nonfinite round3 predictions")
    cr.require(not r.duplicated(["dataset","model","seed","row_id"]).any(),
               "Duplicate round3 rows")
    cr.require("split" in r and r.split.eq("test").all(),"Non-test round3 rows")
    cr.require(set(r.dataset)==set(d.dataset),"Round3 dataset coverage")

    r["source"] = "round3"
    r["model_id"] = "round3/"+r.model.astype(str)

    for dataset,g in r.groupby("dataset"):
        cr.require(set(g.model)==set(ROUND3_MODELS),"Round3 model coverage")
        keys = ["row_id","subject","y_true"]
        ref = d[d.dataset.eq(dataset)&d.model_id.eq("round1/no_force")]
        ref = ref[keys].sort_values("row_id").reset_index(drop=True)

        for model,h in g.groupby("model"):
            cr.require(set(h.seed)==set(ROUND3_SEEDS),"Round3 seed coverage")
            for seed,x in h.groupby("seed"):
                x = x[keys].sort_values("row_id").reset_index(drop=True)
                pd.testing.assert_frame_equal(
                    x,ref,check_dtype=False,check_exact=True)

            if model=="no_force":
                np.testing.assert_allclose(
                    h.y_hat,h.neutral_y_hat,atol=1e-5,rtol=0)

    return pd.concat([d,r],ignore_index=True,sort=False)


def aggregate(p):
    keys = cr.KEYS+["condition"]
    cr.require(p.groupby(keys).n_rows.nunique().eq(1).all(),
               "Seed row mismatch")
    cr.require(not p.duplicated(keys+["seed"]).any(),"Duplicate person metrics")

    a = p.groupby(keys,as_index=False).agg(
        **{k:(k,"mean") for k in cr.METRICS},
        n_rows=("n_rows","first"),
        n_seeds=("seed","nunique"))

    expected = np.where(a.source.isin(["control","round3"]),3,1)
    np.testing.assert_array_equal(a.n_seeds,expected)

    m = a.groupby(
        ["dataset","source","model","model_id","condition"],
        as_index=False).agg(
            **{k:(k,"mean") for k in cr.METRICS},
            n_subjects=("subject","nunique"),
            n_rows=("n_rows","sum"))

    m["sqrt_macro_MSE"] = np.sqrt(m.MSE)
    return a,m


def label(model_id):
    source,model = model_id.split("/",1)
    if source=="round3":
        return "R3: "+model.replace("_"," ")
    return _original_label(model_id)


def main():
    # Do not extend cr.MODELS before loading round1/round2:
    # the original loader checks coverage against that dictionary.
    original_models = dict(cr.MODELS)
    original_write_json = cr.write_json

    def extended_load_all(root,controls,inputs):
        inputs["source/compare_final"] = cr.evidence(
            cr.Path(__file__).resolve())
        inputs["source/compare_rounds"] = cr.evidence(
            cr.Path(cr.__file__).resolve())

        d = load_all(root,controls,inputs)

        # Extend the model registry only after original loading.
        # Both inherited overview figures now include round3.
        cr.MODELS["round3"] = ROUND3_MODELS
        return d

    def extended_write_json(path,obj):
        if cr.Path(path).name=="summary.json":
            obj = dict(obj)
            obj.update(
                round1_seeds=[2026],
                round2_seeds=[2026],
                round3_seeds=list(ROUND3_SEEDS),
                round_seeds_by_source={
                    "round1":[2026],
                    "round2":[2026],
                    "round3":list(ROUND3_SEEDS),
                    "control":list(cr.CONTROL_SEEDS)},
                round3_models=list(ROUND3_MODELS),
                round3_included=True,
                round3_seed_aggregation="person_metric_mean",
                unequal_seed_counts_across_sources=True)
            obj.pop("round_seeds",None)
        original_write_json(path,obj)

    cr.load_all = extended_load_all
    cr.aggregate = aggregate
    cr.label = label
    cr.write_json = extended_write_json

    try:
        cr.main()
    finally:
        # Restore original module state, including after exceptions.
        cr.load_all = _original_load_all
        cr.aggregate = _original_aggregate
        cr.label = _original_label
        cr.write_json = original_write_json
        cr.MODELS.clear()
        cr.MODELS.update(original_models)


if __name__=="__main__":
    main()


# Usage:
# python compare_final.py --root force_study \
#     --controls bias_study --out final_comparison
#
# Expected input directories:
# force_study/round1/test_predictions.csv
# force_study/round2/test_predictions.csv
# force_study/round3/test_predictions.csv
# bias_study/normalized/normalized_rows.csv
#
# Each input directory retains its summary.json and hashes.json.
#
# Reused unchanged from compare_rounds:
#   verify_manifest()
#   error_metrics()
#   person_metrics()
#   comparison_pairs()
#   bootstrap()
#   model_order()
#   plot_overview()
#   plot_neutral()
#   main() output and hash verification workflow
#
# Round3 and archived controls: three-seed person-metric averages.
# Round1 and round2: single deterministic seed.
# All natural-model pairs receive 10000 paired-person bootstrap draws.
# Force-neutral gains include both round3 models.
# Both overview figures include round3 and retain metric-based colors.
# Bootstrap intervals quantify person variability, not seed uncertainty.
# No prediction averaging, retraining or modification of compare_rounds.py.
# Assumes compare_rounds.py matches the previously supplied implementation.
# Not execution-tested.
