# audit_rbf_routes.py
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import rbf_force_core as fc
import run_rbf_force as runner
import run_force_core as base
from extract_r import require, evidence, sha256, write_json

SEED = 2026
N_SHUFFLES = 10
ATOL = 1e-10
ROUTES = ("natural","force_neutral","ppg_shuffle","force_shuffle")
METRICS = ["MAE","RMSE","MSE","bias","abs_bias","person_centered_RMSE"]


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def verify_manifest(root,inputs):
    path = root/"hashes.json"
    inputs["study/manifest"] = evidence(path)
    h = json.loads(path.read_text())
    required = {"test_predictions.csv","selected_params.csv","summary.json"}
    require(required<=set(h["outputs"]),"Missing registered outputs")
    for name,digest in h["outputs"].items():
        p = (root/name).resolve()
        require(p.is_relative_to(root.resolve()),"Escaping output path")
        require(sha256(p)==digest,f"Changed output: {name}")
        inputs["study/output/"+name] = evidence(p)
    for name,ev in h["inputs"].items():
        require(sha256(ev["path"])==ev["sha256"],f"Changed input: {name}")
        inputs["study/input/"+name] = evidence(Path(ev["path"]))
    require(json.loads((root/"summary.json").read_text())["status"]=="pass","Study failed")
    return h


def recording_groups(name,data,prov):
    _,_,_,s,ids = data
    if name.lower()=="cf":
        return np.array([f"person_{x}" for x in s]),"person_group_only"
    require(name.lower()=="wf","Unknown dataset")
    p = read(prov)
    require({"row_id","data_file"}<=set(p),"Missing provenance columns")
    require(not p[["row_id","data_file"]].isna().any().any(),"Missing provenance")
    require(p.row_id.is_unique,"Duplicate provenance IDs")
    require(p.data_file.astype(str).str.strip().ne("").all(),"Empty recording name")
    np.testing.assert_array_equal(np.sort(p.row_id),np.sort(ids))
    p = p.set_index("row_id").loc[ids]
    if "subject" in p: np.testing.assert_array_equal(p.subject,s)
    groups = np.array([f"{a}::{b}" for a,b in zip(s,p.data_file)])
    return groups,"recording_file"


def shuffle_plan(name,fold,groups,ids):
    plans,audit = {},[]
    code = {"cf":1,"wf":2}[name.lower()]
    for route,rc in (("ppg_shuffle",1),("force_shuffle",2)):
        for repeat in range(1,N_SHUFFLES+1):
            rng = np.random.default_rng(np.random.SeedSequence([SEED,code,fold,rc,repeat]))
            perm = np.arange(len(groups))
            for g in np.unique(groups):
                idx = np.flatnonzero(groups==g)
                perm[idx] = rng.permutation(idx)
            np.testing.assert_array_equal(np.sort(perm),np.arange(len(groups)))
            np.testing.assert_array_equal(groups[perm],groups)
            perm.setflags(write=False)
            digest = hashlib.sha256(np.asarray(ids[perm],dtype="<i8").tobytes()).hexdigest()
            plans[route,repeat] = perm
            audit.append(dict(dataset=name,Fold=fold,route=route,repeat=repeat,
                permutation_sha256=digest,n_rows=len(perm),
                moved_fraction=float(np.mean(perm!=np.arange(len(perm)))),
                within_group_verified=True))
    return plans,audit


def load_model(study,row,data,split,manifest):
    path = (study/row.model_path).resolve()
    require(path.is_relative_to(study.resolve()),"Escaping model path")
    require(manifest["outputs"].get(row.model_path)==row.sha256,"Unregistered model")
    require(sha256(path)==row.sha256,"Model hash mismatch")
    saved = json.loads(path.read_text())
    m,meta = saved["model"],saved["metadata"]
    for k in ("dataset","model","seed","Fold","test_subject"):
        require(meta[k]==getattr(row,k),f"Metadata mismatch: {k}")
    require(m["kind"]==row.model and m["lam"]==row.lam,"Model mismatch")
    runner.verify_optimality(m)
    held,tr,te,_ = split
    require(held==row.test_subject,"Held-out subject mismatch")
    for role,idx in (("train",tr),("test",te)):
        np.testing.assert_array_equal(saved[role+"_row_ids"],data[4][idx])
        np.testing.assert_array_equal(saved[role+"_subjects"],np.unique(data[3][idx]))
    return m


def verify_replay(m,data,te,saved):
    require(len(saved)==len(te) and saved.row_id.is_unique,"Saved row coverage")
    saved = saved.set_index("row_id").loc[data[4][te]]
    for k,v in (("subject",data[3][te]),("y_true",data[2][te]),
                ("force",data[1][te,0]),("force_sd",data[1][te,1])):
        np.testing.assert_array_equal(saved[k],v)
    for neutral,prefix in ((False,""),(True,"neutral_")):
        p = runner.predict(m,data,te,neutral)
        for k,v in p.items():
            col = prefix+("y_hat" if k=="y" else k)
            require(col in saved,f"Missing prediction: {col}")
            if np.asarray(v).dtype==bool: np.testing.assert_array_equal(v,saved[col])
            else: np.testing.assert_allclose(v,saved[col],atol=ATOL,rtol=0)
    fc.verify_anchor(m,data[0][te],data[1][te])


def route_predict(m,raw,F,route,perm=None):
    x,f = raw,F
    if route=="force_neutral": f = np.broadcast_to(m["F_mean"],F.shape).copy()
    elif route=="ppg_shuffle": x = raw[perm]
    elif route=="force_shuffle": f = F[perm]
    elif route!="natural": raise ValueError(route)
    p = fc.predict(m,x,f)
    require(all(len(v)==len(raw) and np.isfinite(v).all() for v in p.values()),"Invalid output")
    np.testing.assert_array_equal(p["r_raw"],x[:,4])
    np.testing.assert_array_equal(p["delta"],0.)
    np.testing.assert_array_equal(p["r_corr"],np.exp(p["log_r_corr"]))
    np.testing.assert_array_equal(p["y"],110.-25.*p["r_corr"])
    if route=="force_neutral": np.testing.assert_array_equal(p["force_log_correction"],0.)
    if m.get("bounds") is not None:
        lo,hi = m["bounds"]
        require(np.all((p["y"]>=lo-ATOL)&(p["y"]<=hi+ATOL)),"Bounds")
    return p["y"]


def metrics(y,p):
    e = np.asarray(p,float)-np.asarray(y,float)
    b,mse = float(e.mean()),float(np.mean(e**2))
    c = float(np.sqrt(np.mean((e-b)**2)))
    np.testing.assert_allclose(mse,b*b+c*c,atol=ATOL,rtol=ATOL)
    return dict(MAE=float(abs(e).mean()),RMSE=np.sqrt(mse),MSE=mse,
                bias=b,abs_bias=abs(b),person_centered_RMSE=c)


def run_dataset(name,cfg,root,study,prov,selected,saved,inputs,manifest):
    path = base.register(inputs,f"{name}/npz",root/cfg["npz"])
    require(sha256(path)==manifest["inputs"][f"{name}/npz"]["sha256"],"NPZ mismatch")
    data,sd = runner.load_data(path)
    spec = cfg["splits"]
    path = base.register(inputs,f"{name}/splits",root/(spec[str(SEED)] if isinstance(spec,dict) else spec))
    require(sha256(path)==manifest["inputs"][f"{name}/splits"]["sha256"],"Split mismatch")
    folds = base.folds(base.load_splits(path,data),data)
    groups,scope = recording_groups(name,data,prov)
    models = selected[selected.dataset.eq(name)]
    require(not models.duplicated(["model","Fold"]).any(),"Duplicate models")
    require(set(models.Fold)==set(folds),"Fold coverage")
    records,replays,permutations,group_audit = [],[],[],[]
    for fold,split in folds.items():
        held,tr,te,_ = split
        raw,F,y,s,ids = [x[te] for x in data]
        g = groups[te]
        require(np.all(s==held),"Subject mismatch")
        plans,pa = shuffle_plan(name,fold,g,ids)
        permutations.extend(pa)
        for group in np.unique(g):
            group_audit.append(dict(dataset=name,Fold=fold,subject=held,
                group=group,group_scope=scope,n_rows=int((g==group).sum())))
        subset = models[models.Fold.eq(fold)]
        require(set(subset.model)==set(fc.KINDS),"Model coverage")
        for row in subset.itertuples():
            m = load_model(study,row,data,split,manifest)
            require(m.get("bounds")==cfg.get("bounds"),"Bounds mismatch")
            old = saved[saved.dataset.eq(name)&saved.model.eq(row.model)&saved.Fold.eq(fold)]
            verify_replay(m,data,te,old)
            ident = dict(dataset=name,model=row.model,Fold=fold,subject=held,group_scope=scope)
            natural = route_predict(m,raw,F,"natural")
            for route,repeat,perm in [("natural",0,None),("force_neutral",0,None)]+[
                    (r,k,p) for (r,k),p in plans.items()]:
                pred = natural if route=="natural" else route_predict(m,raw,F,route,perm)
                if row.model=="no_force" and route in ("force_neutral","force_shuffle"):
                    np.testing.assert_array_equal(pred,natural)
                records.append(dict(ident,route=route,repeat=repeat,n_rows=len(y),
                    moved_fraction=float(np.mean(perm!=np.arange(len(y)))) if perm is not None else 0.,
                    **metrics(y,pred)))
            replays.append(dict(ident,n_rows=len(y),n_groups=len(np.unique(g)),
                json_replay_verified=True,anchor_verified=True,grouping_verified=True,**sd))
        print(f"PASS {name}/fold_{fold:03d}",flush=True)
    p = pd.DataFrame(records)
    require(len(p)==len(folds)*len(fc.KINDS)*22,"Metric coverage")
    require(p.n_rows.sum()==len(data[4])*len(fc.KINDS)*22,"Row coverage")
    return p,*map(pd.DataFrame,(replays,permutations,group_audit))


def aggregate(p):
    keys = ["dataset","model","subject","route","group_scope"]
    require(not p.duplicated(keys+["repeat"]).any(),"Duplicate metrics")
    require(p.groupby(keys).n_rows.nunique().eq(1).all(),"Repeat row mismatch")
    a = p.groupby(keys,as_index=False).agg(**{k:(k,"mean") for k in METRICS+["moved_fraction"]},
        n_rows=("n_rows","first"),n_repeats=("repeat","nunique"))
    np.testing.assert_array_equal(a.n_repeats,np.where(a.route.str.endswith("shuffle"),10,1))
    m = a.groupby(["dataset","model","route"],as_index=False).agg(
        **{k:(k,"mean") for k in METRICS},n_subjects=("subject","nunique"))
    keys = ["dataset","model","subject"]
    ref = a[a.route.eq("natural")][keys+METRICS]
    g = a[a.route.ne("natural")].merge(ref,on=keys,suffixes=("","_natural"),validate="many_to_one")
    require(len(g)==3*len(ref),"Paired route coverage")
    cols = ["MAE","RMSE","abs_bias","person_centered_RMSE"]
    for k in cols: g[k+"_gain"] = g[k]-g[k+"_natural"]
    gm = g.groupby(["dataset","model","route"],as_index=False)[[k+"_gain" for k in cols]].mean()
    return a,m,g,gm


def main():
    parser = argparse.ArgumentParser()
    for k in ("study","config","prov","out"): parser.add_argument("--"+k,required=True,type=Path)
    a = parser.parse_args()
    require(not a.out.exists(),"Output must be fresh")
    inputs = {}
    h = verify_manifest(a.study,inputs)
    config = base.register(inputs,"config",a.config)
    prov = base.register(inputs,"provenance",a.prov)
    for k,path in (("core",fc.__file__),("runner",runner.__file__),("base",base.__file__),("audit",__file__)):
        base.register(inputs,"source/"+k,path)
    specs = json.loads(config.read_text())["datasets"]
    selected,saved = [read(a.study/f"{k}.csv") for k in ("selected_params","test_predictions")]
    require(set(specs)==set(selected.dataset)==set(saved.dataset),"Dataset coverage")
    require(set(selected.seed)==set(saved.seed)=={SEED},"Seed mismatch")
    require(saved.split.eq("test").all(),"Non-test rows")
    require(not saved.duplicated(["dataset","model","row_id"]).any(),"Duplicate saved rows")
    with threadpool_limits(limits=1):
        results = [run_dataset(n,c,config.parent,a.study,prov,selected,saved,inputs,h)
                   for n,c in sorted(specs.items())]
    p,u,q,b = [pd.concat(x,ignore_index=True) for x in zip(*results)]
    require(len(u)==len(selected),"Replay coverage")
    require(u.n_rows.sum()==len(saved),"Saved prediction coverage")
    x,m,g,gm = aggregate(p)
    tables = dict(person_repeat_metrics=p,person_metrics=x,macro_metrics=m,
        paired_person_route_gains=g,macro_route_gains=gm,replay_audit=u,
        permutation_audit=q,grouping_audit=b)
    a.out.mkdir(parents=True)
    for k,t in tables.items(): t.to_csv(a.out/f"{k}.csv",index=False,float_format="%.17g")
    for k,e in inputs.items(): require(sha256(e["path"])==e["sha256"],f"Changed input: {k}")
    write_json(a.out/"summary.json",dict(status="pass",n_models_replayed=len(u),
        n_refits=0,n_rows_dropped=0,shuffle_seed=SEED,n_shuffles_per_route=N_SHUFFLES,
        shared_permutations_across_models=True,paired_mean_SD=True,
        ppg_shuffle="joint_optical_vector_including_R",cf_scope="person_group_only",
        wf_scope="recording_file",singleton_groups_retained=True,fixed_points_allowed=True,
        saved_predictions_verified=True,input_hashes_verified=True,grouping_verified=True,
        shuffled_rows_saved=False,aggregation="repeat_mean_then_equal_person_mean",
        gain_definition="perturbed_minus_natural_error",diagnostic_only=True,
        causal_effect_identified=False,table_counts={k:len(v) for k,v in tables.items()}))
    write_json(a.out/"hashes.json",dict(inputs=inputs,outputs={
        f.name:sha256(f) for f in sorted(a.out.iterdir()) if f.is_file()}))
    print(gm.round(6).to_string(index=False))


if __name__=="__main__":
    main()
# Uses latest runner interfaces and WF row_id/data_file provenance.
# Permutations are generated once per fold and reused across models.
# All rows retained; only metrics and compact audits are saved.
# Permutation hashes encode source row IDs in target-row order.
# Positive gain means perturbation worsened performance.
# Shuffles are diagnostic, not causal; chronology is not preserved.
# Not execution-tested.

