# audit_invariant.py
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import invariant_r as ir
import run_invariant as runner
import run_force_core as base
from audit_mae_routes import (
    recording_groups, shuffle_plan, error_metrics, verify_manifest, read
)
from extract_r import require, evidence, sha256, write_json

SEED = 2026
N_SHUFFLES = 10
ATOL = 1e-10
KINDS = ir.KINDS
STRENGTHS = (0.,0.5,1.)
ROUTES = ("natural","force_neutral","ppg_shuffle","force_shuffle")
METRICS = ["MAE","RMSE","MSE","bias","abs_bias","person_centered_RMSE"]


def restore(study,row,data,groups,split,h):
    path = (study/row.model_path).resolve()
    require(path.is_relative_to(study.resolve()),"Escaping checkpoint path")
    require(h["outputs"].get(row.model_path)==row.sha256,"Unregistered model")
    require(sha256(path)==row.sha256,"Model hash mismatch")
    ck = json.loads(path.read_text())
    for k in ("dataset","model","seed","Fold","test_subject","group_scope"):
        require(ck["metadata"][k]==getattr(row,k),f"Metadata mismatch: {k}")
    for k,digest in ck["input_hashes"].items():
        require(k in h["inputs"],f"Unknown checkpoint input: {k}")
        require(h["inputs"][k]["sha256"]==digest,f"Input mismatch: {k}")
    held,tr,te,_ = split
    require(held==row.test_subject,"Held-out subject mismatch")
    for role,idx in (("train",tr),("test",te)):
        np.testing.assert_array_equal(ck[role+"_row_ids"],data[4][idx])
        np.testing.assert_array_equal(ck[role+"_subjects"],np.unique(data[3][idx]))
        np.testing.assert_array_equal(ck[role+"_groups"],groups[idx])
    m = ck["model"]
    require(m["kind"]==row.model,"Model kind mismatch")
    require(m["lam"]==row.lam and m["strength"]==row.strength,"Parameter mismatch")
    require(m["n_parameters"]==runner.COUNTS[row.model],"Parameter count")
    require(m["distortion_audit"]["labels_used"] is False,"Label-free stage")
    require(m["distortion_frozen"],"Distortion not frozen")
    require(m["sigmoid_audit"]["optimality_verified"],"Calibration optimality")
    require(m["calibration_scaling"]=="original_training_R","Calibration scaling")
    require(m["alpha"]>=0 and np.isfinite(m["alpha"]),"Invalid sigmoid slope")
    w = ir.subject_weights(data[3][tr])
    rm,rs = ir.weighted_stats(data[0][tr,4],w)
    fm,fs = ir.weighted_stats(data[1][tr].reshape(-1),w)
    for k,v in (("R_mean",rm),("R_sd",rs),("force_mean",fm),("force_sd",fs),
                ("R_scale",max(rs,ir.EPS)),("force_scale",max(fs,ir.EPS))):
        np.testing.assert_allclose(m[k],v,atol=ATOL,rtol=0)
    require(m["n_train_rows"]==len(tr),"Training row count")
    require(m["n_train_subjects"]==len(np.unique(data[3][tr])),"Training persons")
    return m


def predict(m,raw,F):
    p = ir.predict(m,raw,F)
    require(all(len(v)==len(raw) and np.isfinite(v).all()
                for v in p.values()),"Invalid predictions")
    np.testing.assert_array_equal(p["r_raw"],raw[:,4])
    np.testing.assert_array_equal(p["delta"],0.)
    np.testing.assert_array_equal(p["y"],p["spo2_phys"])
    lo,hi = m["bounds"]
    z = (p["r_corr"]-m["R_mean"])/m["R_scale"]
    expected = lo+(hi-lo)*expit(-(m["alpha"]*z+m["beta"]))
    np.testing.assert_array_equal(p["y"],expected)
    require(np.all((p["y"]>=lo)&(p["y"]<=hi)),"Output bounds")
    if m["kind"]=="no_force" or m["strength"]==0:
        np.testing.assert_array_equal(p["r_corr"],raw[:,4])
    return p


def verify_replay(m,data,groups,te,saved):
    raw,F,y,s,ids = [x[te] for x in data]
    require(len(saved)==len(te) and saved.row_id.is_unique,"Saved row coverage")
    saved = saved.set_index("row_id").loc[ids]
    for k,v in (("subject",s),("y_true",y),("force",F.reshape(-1)),
                ("R",raw[:,4]),("group",groups[te])):
        np.testing.assert_array_equal(saved[k],v)
    np.testing.assert_allclose(saved.force_reference,m["force_mean"],atol=ATOL,rtol=0)
    natural = predict(m,raw,F)
    neutral = predict(m,raw,np.full(F.shape,m["force_mean"],dtype=float))
    for p,prefix in ((natural,""),(neutral,"neutral_")):
        for k,v in p.items():
            col = prefix+("y_hat" if k=="y" else k)
            require(col in saved,f"Missing saved prediction: {col}")
            np.testing.assert_allclose(saved[col],v,atol=ATOL,rtol=0)
    ir.verify_anchor(m,raw,F)
    return natural,neutral


def run_dataset(name,cfg,root,study,prov,selected,saved,inputs,h):
    path = base.register(inputs,f"{name}/npz",root/cfg["npz"])
    require(sha256(path)==h["inputs"][f"{name}/npz"]["sha256"],"NPZ mismatch")
    data = base.load_data(path)
    spec = cfg["splits"]
    path = base.register(inputs,f"{name}/splits",
                         root/(spec[str(SEED)] if isinstance(spec,dict) else spec))
    require(sha256(path)==h["inputs"][f"{name}/splits"]["sha256"],"Split mismatch")
    folds = base.folds(base.load_splits(path,data),data)
    groups,scope = recording_groups(name,data,prov)
    models = selected[selected.dataset.eq(name)]
    require(not models.duplicated(["model","Fold"]).any(),"Duplicate models")
    require(set(models.Fold)==set(folds),"Fold coverage")
    records,replays,permutations,group_audit,parameters = [],[],[],[],[]
    for fold,split in folds.items():
        held,tr,te,inner = split
        require(not np.intersect1d(groups[tr],groups[te]).size,"Outer group leakage")
        for _,it,iv in inner:
            require(not np.intersect1d(groups[it],groups[iv]).size,"Inner group leakage")
        raw,F,y,s,ids = [x[te] for x in data]
        require(np.all(s==held),"Subject mismatch")
        g = groups[te]
        plans,pa = shuffle_plan(name,fold,g,ids)
        require(len(plans)==2*N_SHUFFLES,"Permutation coverage")
        permutations.extend(pa)
        for group in np.unique(g):
            group_audit.append(dict(dataset=name,Fold=fold,subject=held,
                group=group,group_scope=scope,n_rows=int((g==group).sum())))
        subset = models[models.Fold.eq(fold)]
        require(set(subset.model)==set(KINDS),"Model coverage")
        for row in subset.itertuples():
            m = restore(study,row,data,groups,split,h)
            require(m["bounds"]==cfg.get("bounds",[90.,100.]),"Bounds mismatch")
            old = saved[saved.dataset.eq(name)&saved.model.eq(row.model)&saved.Fold.eq(fold)]
            natural,neutral = verify_replay(m,data,groups,te,old)
            ident = dict(dataset=name,model=row.model,seed=SEED,Fold=fold,
                         subject=held,group_scope=scope)
            inactive = row.model=="no_force" or m["strength"]==0.
            parameters.append(dict(ident,lam=m["lam"],strength=m["strength"],
                alpha=m["alpha"],beta=m["beta"],zero_slope=m["alpha"]==0.,
                near_zero_slope=m["alpha"]<=1e-8,force_inactive=inactive,
                R_sd=m["R_sd"],force_sd=m["force_sd"],
                centered_MSE_before=m["distortion_audit"]["centered_MSE_before"],
                centered_MSE_after=m["distortion_audit"]["centered_MSE_after"]))
            routes = [("natural",0,None),("force_neutral",0,None)]
            routes += [(r,k,p) for (r,k),p in plans.items()]
            for route,repeat,perm in routes:
                if perm is not None:
                    np.testing.assert_array_equal(g[perm],g)
                if route=="natural": p = natural
                elif route=="force_neutral": p = neutral
                elif route=="ppg_shuffle": p = predict(m,raw[perm],F)
                else: p = predict(m,raw,F[perm])
                if inactive and route in ("force_neutral","force_shuffle"):
                    for k in ("y","r_corr"):
                        np.testing.assert_array_equal(p[k],natural[k])
                if m["alpha"]==0.:
                    np.testing.assert_array_equal(p["y"],np.full(len(y),natural["y"][0]))
                records.append(dict(ident,route=route,repeat=repeat,n_rows=len(y),
                    moved_fraction=float(np.mean(perm!=np.arange(len(y)))) if perm is not None else 0.,
                    **error_metrics(y,p["y"])))
            require(sha256(study/row.model_path)==row.sha256,"Checkpoint changed")
            replays.append(dict(ident,n_rows=len(y),n_groups=len(np.unique(g)),
                json_replay_verified=True,anchor_verified=True,
                grouping_verified=True,physical_mapping_verified=True,
                original_R_scaling_verified=True))
        print(f"PASS {name}/fold_{fold:03d}",flush=True)
    p = pd.DataFrame(records)
    count = len(KINDS)*(2+2*N_SHUFFLES)
    require(len(p)==len(folds)*count,"Metric coverage")
    require(p.n_rows.sum()==len(data[4])*count,"Row coverage")
    return p,*map(pd.DataFrame,(replays,permutations,group_audit,parameters))


def aggregate(p):
    keys = ["dataset","model","subject","route","group_scope"]
    cols = METRICS+["moved_fraction"]
    require(not p.duplicated(keys+["repeat"]).any(),"Duplicate metrics")
    require(p.groupby(keys).n_rows.nunique().eq(1).all(),"Row count mismatch")
    a = p.groupby(keys,as_index=False).agg(
        **{k:(k,"mean") for k in cols},n_rows=("n_rows","first"),
        n_repeats=("repeat","nunique"))
    np.testing.assert_array_equal(a.n_repeats,
        np.where(a.route.str.endswith("shuffle"),N_SHUFFLES,1))
    m = a.groupby(["dataset","model","route"],as_index=False).agg(
        **{k:(k,"mean") for k in cols},n_subjects=("subject","nunique"))
    keys = ["dataset","model","subject"]
    ref = a[a.route.eq("natural")][keys+METRICS]
    g = a[a.route.ne("natural")].merge(ref,on=keys,suffixes=("","_natural"),
                                      validate="many_to_one")
    require(len(g)==3*len(ref),"Paired route coverage")
    cols = ["MAE","RMSE","abs_bias","person_centered_RMSE"]
    for k in cols: g[k+"_gain"] = g[k]-g[k+"_natural"]
    gm = g.groupby(["dataset","model","route"],as_index=False).agg(
        **{k+"_gain":(k+"_gain","mean") for k in cols},
        n_subjects=("subject","nunique"))
    return a,m,g,gm


def parameter_summary(p):
    keys = ["dataset","model"]
    require(not p.duplicated(keys+["subject"]).any(),"Duplicate person parameters")
    require(p.strength.isin(STRENGTHS).all(),"Unexpected strength")
    counts = p.groupby(keys+["strength"]).size().rename("n_selected")
    index = pd.MultiIndex.from_tuples(
        [(d,m,s) for d,m in p[keys].drop_duplicates().itertuples(index=False,name=None)
         for s in STRENGTHS],names=keys+["strength"])
    counts = counts.reindex(index,fill_value=0).reset_index()
    counts["n_subjects"] = counts.groupby(keys).n_selected.transform("sum")
    counts["selection_fraction"] = counts.n_selected/counts.n_subjects
    slopes = p.groupby(keys,as_index=False).agg(
        n_subjects=("subject","nunique"),n_zero_slopes=("zero_slope","sum"),
        n_near_zero_slopes=("near_zero_slope","sum"),
        n_force_inactive=("force_inactive","sum"),
        alpha_mean=("alpha","mean"),alpha_median=("alpha","median"),
        alpha_min=("alpha","min"),alpha_max=("alpha","max"))
    slopes["zero_slope_fraction"] = slopes.n_zero_slopes/slopes.n_subjects
    slopes["near_zero_slope_fraction"] = slopes.n_near_zero_slopes/slopes.n_subjects
    return counts,slopes


def main():
    parser = argparse.ArgumentParser()
    for k in ("study","config","prov","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    a = parser.parse_args()
    require(not a.out.exists(),"Output must be fresh")
    inputs = {}
    h = verify_manifest(a.study,inputs)
    cfg = base.register(inputs,"config",a.config)
    prov = base.register(inputs,"provenance",a.prov)
    for k in ("config","provenance"):
        require(inputs[k]["sha256"]==h["inputs"][k]["sha256"],f"Input mismatch: {k}")
    import audit_mae_routes as helpers
    for k,path in (("invariant_r",ir.__file__),("split_helpers",base.__file__),
                   ("invariant_runner",runner.__file__),("audit_helpers",helpers.__file__),
                   ("audit",__file__)):
        p = base.register(inputs,"source/"+k,path)
        key = "source/runner" if k=="invariant_runner" else "source/"+k
        if key in h["inputs"]:
            require(sha256(p)==h["inputs"][key]["sha256"],f"Source mismatch: {k}")
    specs = json.loads(cfg.read_text())["datasets"]
    selected,saved = [read(a.study/f"{k}.csv") for k in ("selected_params","test_predictions")]
    require(set(specs)==set(selected.dataset)==set(saved.dataset),"Dataset coverage")
    require(set(selected.seed)==set(saved.seed)=={SEED},"Seed coverage")
    require(saved.split.eq("test").all(),"Non-test rows")
    require(not saved.duplicated(["dataset","model","row_id"]).any(),"Duplicate rows")
    with threadpool_limits(limits=1):
        results = [run_dataset(n,c,cfg.parent,a.study,prov,selected,saved,inputs,h)
                   for n,c in sorted(specs.items())]
    p,u,q,b,z = [pd.concat(x,ignore_index=True) for x in zip(*results)]
    require(len(u)==len(selected) and u.n_rows.sum()==len(saved),"Replay coverage")
    x,m,g,gm = aggregate(p)
    strengths,slopes = parameter_summary(z)
    tables = dict(person_repeat_metrics=p,person_metrics=x,macro_metrics=m,
        paired_person_route_gains=g,macro_route_gains=gm,replay_audit=u,
        permutation_audit=q,grouping_audit=b,person_parameters=z,
        strength_counts=strengths,sigmoid_slope_summary=slopes)
    a.out.mkdir(parents=True)
    for k,t in tables.items():
        t.to_csv(a.out/f"{k}.csv",index=False,float_format="%.17g")
    for k,e in inputs.items():
        require(sha256(e["path"])==e["sha256"],f"Changed input: {k}")
    write_json(a.out/"summary.json",dict(status="pass",round="round4",
        seed=SEED,models=list(KINDS),routes=list(ROUTES),
        n_models_replayed=len(u),n_refits=0,n_rows_dropped=0,
        n_zero_slopes=int(z.zero_slope.sum()),
        n_near_zero_slopes=int(z.near_zero_slope.sum()),
        zero_slope_definition="alpha_equals_zero",near_zero_threshold=1e-8,
        strength_counts_once_per_person=True,
        shuffle_seed=SEED,n_shuffles_per_route=N_SHUFFLES,
        shared_permutations_across_models=True,
        ppg_shuffle="joint_five_feature_vector_including_R",
        force_shuffle="scalar_contact_force",
        cf_scope="person_group_only",wf_scope="recording_file",
        singleton_groups_retained=True,fixed_points_allowed=True,
        saved_predictions_verified=True,input_hashes_verified=True,
        shuffled_rows_saved=False,aggregation="repeat_mean_then_equal_person_mean",
        gain_definition="perturbed_minus_natural_error",
        diagnostic_only=True,causal_effect_identified=False,
        table_counts={k:len(v) for k,v in tables.items()}))
    write_json(a.out/"hashes.json",dict(inputs=inputs,outputs={
        f.name:sha256(f) for f in sorted(a.out.iterdir()) if f.is_file()}))
    for name,t in (("Strength choices",strengths),("Sigmoid slopes",slopes),
                   ("Route gains",gm)):
        print(f"\n{name}\n{t.round(6).to_string(index=False)}")


if __name__=="__main__":
    main()

# Usage:
# python audit_invariant.py --study force_study/round4 \
#   --config config_invariant.json --prov wf_provenance.csv \
#   --out invariant_audit
#
# Expected coverage for CF=9 and WF=27 subjects:
#   108 JSON checkpoint replays.
#   720 shared permutation plans.
#   2376 person-repeat metric records.
#   432 repeat-averaged person-route records.
#   108 person parameter records.
#   18 strength-count records, including zero-frequency choices.
#   6 sigmoid slope summary records.
#   24 macro route metric records.
#
# Reuses grouping, permutation generation, error metrics and manifest
# verification from audit_mae_routes.py.
# Identical permutations are shared across Round4 models.
# Uses the same permutation seed scheme as the earlier route audits.
# No-force and zero-strength models must be force-invariant.
# Exactly zero alpha must produce constant predictions under every route.
# Near-zero slopes are reported separately using alpha <= 1e-8.
# Strength frequencies count each held-out person once.
# Positive route gain indicates deterioration after perturbation.
# All rows retained; only metrics and compact audits are saved.
# No retraining, recalibration or shuffled prediction CSVs.
# Assumes previously supplied Round4 JSON and manifest schemas.
# Shuffling is diagnostic and does not establish causal effects.
# Not execution-tested.
