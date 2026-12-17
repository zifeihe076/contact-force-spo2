# run_invariant.py
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import invariant_r as ir
import run_force_core as base
from extract_r import require, evidence, sha256, write_json

SEED = 2026
LAMBDAS = (0.01,0.1)
STRENGTHS = (0.,0.5,1.)
GRID = tuple(product(LAMBDAS,STRENGTHS))
KINDS = ir.KINDS
COUNTS = {"no_force":2,"R_force":4,"logR_force":4}
ATOL = 1e-10
METRICS = ["MAE","RMSE","MSE","bias","abs_bias","person_centered_RMSE"]


def recording_groups(name,data,prov):
    _,_,_,s,ids = data
    if name=="cf":
        return np.array([f"person_{x}" for x in s]),"person_group_only"
    require(name=="wf","Unknown dataset")
    p = pd.read_csv(prov,float_precision="round_trip")
    require({"row_id","data_file"}<=set(p),"Missing provenance columns")
    require(p.row_id.is_unique,"Duplicate provenance IDs")
    require(not p[["row_id","data_file"]].isna().any().any(),"Missing provenance")
    require(p.data_file.astype(str).str.strip().ne("").all(),"Empty recording name")
    np.testing.assert_array_equal(np.sort(p.row_id),np.sort(ids))
    p = p.set_index("row_id").loc[ids]
    if "subject" in p:
        np.testing.assert_array_equal(p.subject,s)
    return np.array([f"{a}::{b}" for a,b in zip(s,p.data_file)]),"recording_file"


def fit(data,groups,idx,kind,lam,strength,bounds):
    raw,F,y,s,_ = data
    m = ir.fit(raw[idx],F[idx],y[idx],s[idx],groups[idx],
               kind,lam,strength,bounds)
    require(m["n_parameters"]==COUNTS[kind],"Parameter count")
    require(m["n_train_rows"]==len(idx),"Training row count")
    require(m["n_train_subjects"]==len(np.unique(s[idx])),"Training person count")
    require(m["distortion_audit"]["labels_used"] is False,"Label-free stage")
    require(m["distortion_frozen"],"Distortion must remain frozen")
    require(m["sigmoid_audit"]["optimality_verified"],"Calibration optimality")
    require(m["calibration_scaling"]=="original_training_R","Calibration scale")
    w = ir.subject_weights(s[idx])
    rm,rs = ir.weighted_stats(raw[idx,4],w)
    fm,fs = ir.weighted_stats(F[idx].reshape(-1),w)
    for k,v in (("R_mean",rm),("R_sd",rs),("force_mean",fm),("force_sd",fs)):
        np.testing.assert_allclose(m[k],v,atol=ATOL,rtol=0)
    ir.verify_anchor(m,raw[idx],F[idx])
    return m


def predict(m,data,idx,neutral=False):
    raw,F,_,_,_ = data
    f = F[idx]
    if neutral:
        f = np.full(f.shape,m["force_mean"],dtype=float)
    p = ir.predict(m,raw[idx],f)
    require(all(len(v)==len(idx) and np.isfinite(v).all()
                for v in p.values()),"Invalid predictions")
    np.testing.assert_array_equal(p["r_raw"],raw[idx,4])
    np.testing.assert_array_equal(p["delta"],0.)
    np.testing.assert_array_equal(p["y"],p["spo2_phys"])
    np.testing.assert_allclose(p["r_correction"],p["r_corr"]-p["r_raw"],
                               atol=ATOL,rtol=0)
    lo,hi = m["bounds"]
    require(np.all((p["y"]>=lo)&(p["y"]<=hi)),"Output bounds")
    if neutral or m["kind"]=="no_force" or m["strength"]==0:
        np.testing.assert_array_equal(p["r_corr"],p["r_raw"])
        np.testing.assert_array_equal(p["applied_distortion"],0.)
    if neutral:
        np.testing.assert_array_equal(p["force_distortion"],0.)
    return p


def tune(data,groups,inner,kind,ident,bounds):
    scores,details = [],[]
    # no_force has no effective distortion hyperparameters.
    grid = ((LAMBDAS[0],0.),) if kind=="no_force" else GRID
    for gi,(lam,strength) in enumerate(grid):
        values = []
        for k,it,iv in inner:
            m = fit(data,groups,it,kind,lam,strength,bounds)
            p = predict(m,data,iv)
            v = base.person_mae(data,iv,p)
            values.append(v)
            details.extend(dict(ident,grid_index=gi,lam=lam,strength=strength,
                inner_fold=k,subject=int(s),MAE=float(e),
                n_train_rows=len(it),n_val_rows=len(iv))
                for s,e in v.items())
        v = pd.concat(values)
        require(v.index.is_unique and np.isfinite(v).all(),"Validation coverage")
        scores.append(dict(ident,grid_index=gi,lam=lam,strength=strength,
            val_MAE=float(v.mean()),n_val_subjects=len(v)))
    # Prefer weaker correction, then stronger ridge when MAE ties.
    best = min(scores,key=lambda x:(x["val_MAE"],x["strength"],-x["lam"]))
    return best,scores,details


def prediction_rows(m,data,groups,idx,ident,split):
    raw,F,y,s,ids = data
    p,q = predict(m,data,idx),predict(m,data,idx,True)
    r = pd.DataFrame(dict(**ident,split=split,row_id=ids[idx],subject=s[idx],
        group=groups[idx],y_true=y[idx],force=F[idx].reshape(-1),R=raw[idx,4],
        y_hat=p["y"],neutral_y_hat=q["y"],force_reference=m["force_mean"],
        lam=m["lam"],strength=m["strength"]))
    for k,v in p.items():
        if k!="y": r[k] = v
    for k,v in q.items():
        if k!="y": r["neutral_"+k] = v
    r["error"] = r.y_hat-r.y_true
    r["neutral_error"] = r.neutral_y_hat-r.y_true
    r["force_effect_R"] = r.r_corr-r.neutral_r_corr
    r["force_effect_SpO2"] = r.y_hat-r.neutral_y_hat
    if m["kind"]=="no_force" or m["strength"]==0:
        np.testing.assert_array_equal(r.force_effect_R,0.)
        np.testing.assert_array_equal(r.force_effect_SpO2,0.)
    return r


def error_metrics(e):
    e = np.asarray(e,dtype=float)
    b,mse = float(e.mean()),float(np.mean(e**2))
    c = float(np.sqrt(np.mean((e-b)**2)))
    np.testing.assert_allclose(mse,b*b+c*c,atol=ATOL,rtol=ATOL)
    return dict(MAE=float(abs(e).mean()),RMSE=np.sqrt(mse),MSE=mse,
                bias=b,abs_bias=abs(b),person_centered_RMSE=c)


def person_metrics(rows):
    keys = ["dataset","model","seed","Fold","test_subject",
            "subject","split","lam","strength","group_scope"]
    records = []
    for ident,g in rows.groupby(keys,sort=True):
        for condition,col in (("natural","y_hat"),("neutral","neutral_y_hat")):
            records.append(dict(zip(keys,ident),condition=condition,
                n_rows=len(g),**error_metrics(g[col]-g.y_true)))
    return pd.DataFrame(records)


def save_replay(out,m,data,groups,tr,te,ident,hashes):
    path = out/"models"/ident["dataset"]/ident["model"]/f"fold_{ident['Fold']:03d}.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    payload = dict(metadata=ident,model=m,input_hashes=hashes,
        train_row_ids=data[4][tr].tolist(),test_row_ids=data[4][te].tolist(),
        train_subjects=np.unique(data[3][tr]).tolist(),
        test_subjects=np.unique(data[3][te]).tolist(),
        train_groups=groups[tr].tolist(),test_groups=groups[te].tolist())
    payload = base.jsonable(payload)
    write_json(path,payload)
    digest = sha256(path)
    saved = json.loads(path.read_text())
    require(saved==payload,"JSON round-trip mismatch")
    restored = saved["model"]
    for role,idx in (("train",tr),("test",te)):
        np.testing.assert_array_equal(saved[role+"_row_ids"],data[4][idx])
        np.testing.assert_array_equal(saved[role+"_subjects"],np.unique(data[3][idx]))
        np.testing.assert_array_equal(saved[role+"_groups"],groups[idx])
        for neutral in (False,True):
            p,q = [predict(x,data,idx,neutral) for x in (m,restored)]
            require(set(p)==set(q),"Replay output keys")
            for k in p:
                np.testing.assert_array_equal(p[k],q[k])
        ir.verify_anchor(restored,data[0][idx],data[1][idx])
    require(sha256(path)==digest,"Checkpoint changed")
    return restored,str(path.relative_to(out)),digest


def run_dataset(name,cfg,root,prov,out,inputs):
    path = base.register(inputs,f"{name}/npz",root/cfg["npz"])
    data = base.load_data(path)
    spec = cfg["splits"]
    path = base.register(inputs,f"{name}/splits",
                         root/(spec[str(SEED)] if isinstance(spec,dict) else spec))
    folds = base.folds(base.load_splits(path,data),data)
    groups,scope = recording_groups(name,data,prov)
    bounds = cfg.get("bounds",[90.,100.])
    require(len(bounds)==2 and bounds[0]<bounds[1],"Invalid bounds")
    hashes = {k:v["sha256"] for k,v in inputs.items()
              if k.startswith("source/") or k in
              ("config","provenance",f"{name}/npz",f"{name}/splits")}
    tests,training,scores,details,selected,audits = [],[],[],[],[],[]
    for fold,(held,tr,te,inner) in folds.items():
        require(not np.intersect1d(groups[tr],groups[te]).size,"Outer group leakage")
        for _,it,iv in inner:
            require(not np.intersect1d(groups[it],groups[iv]).size,"Inner group leakage")
        for kind in KINDS:
            ident = dict(dataset=name,model=kind,seed=SEED,Fold=fold,
                         test_subject=held,group_scope=scope)
            best,t,v = tune(data,groups,inner,kind,ident,bounds)
            scores.extend(t)
            details.extend(v)
            m = fit(data,groups,tr,kind,best["lam"],best["strength"],bounds)
            m,path,digest = save_replay(out,m,data,groups,tr,te,ident,hashes)
            tests.append(prediction_rows(m,data,groups,te,ident,"test"))
            training.append(person_metrics(
                prediction_rows(m,data,groups,tr,ident,"train")))
            selected.append(dict(best,model_path=path,sha256=digest,
                n_parameters=m["n_parameters"],n_train_groups=m["distortion_audit"]["n_groups"]))
            audits.append(dict(ident,n_train=len(tr),n_test=len(te),
                n_train_groups=len(np.unique(groups[tr])),
                n_test_groups=len(np.unique(groups[te])),
                outer_disjoint=True,inner_disjoint=True,group_disjoint=True,
                label_free_distortion=True,distortion_frozen=True,
                original_R_scaling_verified=True,anchor_verified=True,
                json_replay_verified=True,neutral_replay_verified=True,
                **m["distortion_audit"],
                sigmoid_gradient_inf=m["sigmoid_audit"]["projected_gradient_inf"],
                sigmoid_optimality_verified=True))
        print(f"PASS {name}/fold_{fold:03d}",flush=True)
    r,tr = pd.concat(tests,ignore_index=True),pd.concat(training,ignore_index=True)
    n,k,j = len(data[4]),len(folds),len(KINDS)
    n_grid = 1+(j-1)*len(GRID)
    require(len(r)==n*j and len(selected)==k*j,"Outer coverage")
    require(len(scores)==k*n_grid,"Tuning coverage")
    require(len(details)==len(scores)*(k-1),"Inner person coverage")
    require(len(tr)==2*k*(k-1)*j,"Training summary coverage")
    require(tr.n_rows.sum()==2*n*(k-1)*j,"Training row coverage")
    require(not r.duplicated(["model","row_id"]).any(),"Duplicate predictions")
    order = np.argsort(data[4])
    for _,g in r.groupby("model"):
        g = g.sort_values("row_id")
        for col,x in (("row_id",data[4]),("subject",data[3]),("y_true",data[2]),
                      ("force",data[1].reshape(-1)),("R",data[0][:,4]),("group",groups)):
            np.testing.assert_array_equal(g[col],x[order])
    return r,tr,*map(pd.DataFrame,(scores,details,selected,audits))


def macro(p,keys):
    return p.groupby(keys,as_index=False).agg(
        **{k:(k,"mean") for k in METRICS},
        n_subjects=("subject","nunique"),n_rows=("n_rows","sum"))


def main():
    parser = argparse.ArgumentParser()
    for k in ("config","prov","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    a = parser.parse_args()
    require(not a.out.exists(),"Output must be fresh")
    inputs = {}
    cfg = base.register(inputs,"config",a.config)
    prov = base.register(inputs,"provenance",a.prov)
    for k,path in (("invariant_r",ir.__file__),("split_helpers",base.__file__),
                   ("runner",__file__)):
        base.register(inputs,"source/"+k,path)
    specs = json.loads(cfg.read_text())["datasets"]
    require(bool(specs) and set(specs)<={"cf","wf"},"Dataset configuration")
    a.out.mkdir(parents=True)
    with threadpool_limits(limits=1):
        results = [run_dataset(n,c,cfg.parent,prov,a.out,inputs)
                   for n,c in sorted(specs.items())]
    r,tr,t,v,s,u = [pd.concat(x,ignore_index=True) for x in zip(*results)]
    p = person_metrics(r)
    m = macro(p,["dataset","model","condition"])
    tm = macro(tr,["dataset","model","Fold","test_subject","condition"])
    tables = dict(test_predictions=r,training_person_metrics=tr,
        training_fold_metrics=tm,tuning_results=t,tuning_inner_person_metrics=v,
        selected_params=s,split_audit=u,subject_metrics=p,macro_metrics=m)
    for k,table in tables.items():
        table.to_csv(a.out/f"{k}.csv",index=False,float_format="%.17g")
    saved = pd.read_csv(a.out/"test_predictions.csv",float_precision="round_trip")
    for k in ("row_id","subject","y_true","y_hat","neutral_y_hat","r_corr"):
        np.testing.assert_array_equal(saved[k],r[k])
    require(len(s)==len(u),"Replay coverage")
    for row in s.itertuples():
        require(sha256(a.out/row.model_path)==row.sha256,"Checkpoint hash mismatch")
    for k,ev in inputs.items():
        require(sha256(ev["path"])==ev["sha256"],f"Changed input: {k}")
    write_json(a.out/"summary.json",dict(status="pass",
        models=list(KINDS),parameter_counts=COUNTS,split_seed=SEED,
        seeds=[SEED],lambdas=list(LAMBDAS),strengths=list(STRENGTHS),
        no_force_grid_size=1,force_grid_size=len(GRID),
        n_inner_fits=len(t)*3,n_refits=len(s),n_models_replayed=len(u),
        cf_group_scope="person_group_only",wf_group_scope="recording_file",
        group_centered_distortion=True,distortion_labels_used=False,
        supervised_hyperparameter_selection=True,distortion_frozen=True,
        calibration_scaling="original_training_R",smooth_l1_delta=.5,
        monotone_sigmoid=True,force_anchor="equal_person_training_mean",
        dataset_bounds={n:c.get("bounds",[90.,100.]) for n,c in specs.items()},
        selection_metric="equal_person_validation_MAE",
        tie_break="smaller_strength_then_larger_lambda",
        split_checks_passed=True,train_test_neutral_replay_verified=True,
        full_training_rows_saved=False,training_metrics_in_sample=True,
        output_residual=False,n_rows_dropped=0,
        neutral_predictions_diagnostic_only=True,causal_effect_identified=False,
        table_counts={k:len(v) for k,v in tables.items()}))
    write_json(a.out/"hashes.json",dict(inputs=inputs,outputs={
        str(f.relative_to(a.out)):sha256(f)
        for f in sorted(a.out.rglob("*")) if f.is_file()}))
    print(m.round(6).to_string(index=False))


if __name__=="__main__":
    main()

# Usage:
# python run_invariant.py --config config_invariant.json \
#     --prov wf_provenance.csv --out force_study/round4
#
# Configuration:
# {"datasets": {
#   "cf": {"npz": "...", "splits": "...", "bounds": [90,100]},
#   "wf": {"npz": "...", "splits": "...", "bounds": [90,100]}
# }}
#
# CF=9 and WF=27 subjects:
#   36 * (1+6+6)     = 468 hyperparameter candidates
#   468 * 3          = 1404 inner fits
#   36 * 3           = 108 outer refits and JSON replays
#
# no_force evaluated once because lambda/strength cannot affect it.
# Both force models evaluate all six combinations, including strength=0.
# Default sigmoid bounds are [90,100]; override per dataset if needed.
# Ties favor smaller correction strength, then stronger ridge.
# Saved seed-2026 LOSO and three inner folds are reused without resampling.
# All normalization and distortion estimation use training rows only.
# Validation labels select hyperparameters, not distortion coefficients.
# Natural and force-neutral predictions are replayed on train/test rows.
# Full test predictions and person-balanced training summaries are saved.
# All source, input and output hashes are recorded.
# Group-centered distortion is observational, not causally identified.
# Assumes existing saved-fold helper interfaces.
# Not execution-tested.
