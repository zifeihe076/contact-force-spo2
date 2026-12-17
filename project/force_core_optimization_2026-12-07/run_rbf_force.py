# run_rbf_force.py
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import rbf_force_core as fc
import run_force_core as base
from extract_r import require, evidence, sha256, write_json

SEED = base.SEED
LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3)
KINDS = fc.KINDS
COUNTS = dict(no_force=18, force_mean=32, force_dynamics=47, staged=47)
ATOL = 1e-10
METRICS = ["MAE","MSE","RMSE","bias","abs_bias","person_centered_RMSE"]


def load_data(path):
    raw,mean,y,s,ids = base.load_data(path)
    with np.load(path,allow_pickle=False) as z:
        available = "contact_force_sd" in z
        sd = (z["contact_force_sd"].reshape(-1).astype(float)
              if available else np.zeros(len(mean)))
    require(len(sd)==len(mean),"SD length mismatch")
    F = np.column_stack([mean,sd])
    fc.validate(raw,F)
    audit = dict(force_sd_available=available,force_sd_zero_filled=not available,
                 n_zero_sd=int((sd==0).sum()),n_positive_sd=int((sd>0).sum()))
    return (raw,F,y,s,ids),audit


def verify_optimality(model):
    audit = model["fit_audit"]
    stages = audit.values() if model["kind"]=="staged" else [audit]
    for a in stages:
        require(a["converged"],"Solver did not converge")
        require(a["optimality_verified"],"Missing optimality verification")
        require(np.isfinite(a["gradient_inf"]),"Nonfinite gradient norm")
        require(a["gradient_inf"]<=fc.GRAD_TOL,"Optimality tolerance failed")


def fit(data,idx,kind,lam,bounds):
    raw,F,y,s,_ = data
    m = fc.fit(raw[idx],F[idx],y[idx],s[idx],kind,lam,bounds=bounds)
    require(m["n_train_rows"]==len(idx),"Training row coverage")
    require(m["n_train_subjects"]==len(np.unique(s[idx])),"Training person coverage")
    require(m["n_parameters"]==COUNTS[kind],"Parameter count")
    require(m["n_centers"]==12 and m["center_weight"]==0.,"Architecture")
    require(m["huber_delta"]==0.01,"Huber threshold")
    require(m["kmeans_n_init"]==1 and m["kmeans_max_iter"]==100,"KMeans settings")
    fc.verify_anchor(m,raw[idx],F[idx])
    verify_optimality(m)
    return m


def predict(m,data,idx,neutral=False):
    raw,F,_,_,_ = data
    f = F[idx]
    if neutral:
        f = np.broadcast_to(m["F_mean"],f.shape).copy()
    p = fc.predict(m,raw[idx],f)
    require(all(len(v)==len(idx) and np.isfinite(v).all()
                for v in p.values()),"Invalid predictions")
    np.testing.assert_array_equal(p["delta"],0.)
    np.testing.assert_array_equal(p["r_corr"],np.exp(p["log_r_corr"]))
    np.testing.assert_array_equal(p["y"],110.-25.*p["r_corr"])
    np.testing.assert_array_equal(
        p["log_r_corr_preclip"],p["log_r_optical"]+p["force_log_correction"])
    if m.get("bounds") is not None:
        lo,hi = m["bounds"]
        require(np.all((p["y"]>=lo-ATOL)&(p["y"]<=hi+ATOL)),"Bounds")
    if neutral:
        np.testing.assert_array_equal(p["force_log_correction"],0.)
        np.testing.assert_array_equal(p["force_correction"],0.)
        np.testing.assert_array_equal(p["r_corr_preclip"],p["r_optical"])
    return p


def tune(data,inner,kind,ident,bounds):
    scores,details = [],[]
    for lam in LAMBDAS:
        values = []
        for k,it,iv in inner:
            m = fit(data,it,kind,lam,bounds)
            v = base.person_mae(data,iv,predict(m,data,iv))
            values.append(v)
            details.extend(dict(ident,lam=lam,inner_fold=k,subject=int(s),
                MAE=float(e),n_train_rows=len(it),n_val_rows=len(iv))
                for s,e in v.items())
        v = pd.concat(values)
        require(v.index.is_unique and np.isfinite(v).all(),"Validation coverage")
        scores.append(dict(ident,lam=lam,val_MAE=float(v.mean()),
                           n_val_subjects=len(v)))
    return min(scores,key=lambda r:(r["val_MAE"],-r["lam"])),scores,details


def prediction_rows(m,data,idx,ident,split,lam):
    raw,F,y,s,ids = data
    p,q = [predict(m,data,idx,n) for n in (False,True)]
    r = pd.DataFrame(dict(**ident,split=split,lam=lam,row_id=ids[idx],
        subject=s[idx],y_true=y[idx],force=F[idx,0],force_sd=F[idx,1],
        neutral_force=m["F_mean"][0],neutral_force_sd=m["F_mean"][1],
        R=p["r_raw"],y_hat=p["y"],neutral_y_hat=q["y"]))
    for k in p:
        if k!="y":
            r[k],r["neutral_"+k] = p[k],q[k]
    r["error"],r["neutral_error"] = r.y_hat-r.y_true,r.neutral_y_hat-r.y_true
    r["y_hat_preclip"] = 110.-25.*r.r_corr_preclip
    r["neutral_y_hat_preclip"] = 110.-25.*r.neutral_r_corr_preclip
    r["force_effect_log_R"] = r.log_r_corr_preclip-r.neutral_log_r_corr_preclip
    r["force_effect_R_preclip"] = r.r_corr_preclip-r.neutral_r_corr_preclip
    r["force_effect_R"] = r.r_corr-r.neutral_r_corr
    r["force_effect_SpO2"] = r.y_hat-r.neutral_y_hat
    for a,b in (("force_effect_log_R","force_log_correction"),
                ("force_effect_R_preclip","force_correction")):
        np.testing.assert_allclose(r[a],r[b],atol=ATOL,rtol=0)
    np.testing.assert_allclose(r.force_effect_SpO2,-25*r.force_effect_R,atol=ATOL,rtol=0)
    require(np.all(abs(r.force_effect_R)<=abs(r.force_effect_R_preclip)+ATOL),
            "Clipping amplified force effect")
    if m["kind"]=="no_force":
        np.testing.assert_array_equal(r.y_hat,r.neutral_y_hat)
    return r


def person_metrics(rows):
    keys = ["dataset","model","seed","Fold","test_subject","split","subject","lam"]
    records = []
    for ident,g in rows.groupby(keys,sort=True):
        for condition,col in (("natural","y_hat"),("neutral","neutral_y_hat")):
            e = g[col].to_numpy(float)-g.y_true.to_numpy(float)
            b,mse = float(e.mean()),float(np.mean(e**2))
            records.append(dict(zip(keys,ident),condition=condition,n_rows=len(g),
                MAE=float(abs(e).mean()),MSE=mse,RMSE=np.sqrt(mse),bias=b,
                abs_bias=abs(b),person_centered_RMSE=np.sqrt(np.mean((e-b)**2))))
    return pd.DataFrame(records)


def save_replay(out,m,data,tr,te,ident):
    path = out/"models"/ident["dataset"]/ident["model"]/f"fold_{ident['Fold']:03d}.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    write_json(path,base.jsonable(dict(metadata=ident,model=m,
        train_row_ids=data[4][tr],test_row_ids=data[4][te],
        train_subjects=np.unique(data[3][tr]),test_subjects=np.unique(data[3][te]))))
    saved = json.loads(path.read_text())
    restored = saved["model"]
    require(saved["metadata"]==ident,"Model metadata mismatch")
    lookup = pd.Series(np.arange(len(data[4])),index=data[4])
    for role,idx in (("train",tr),("test",te)):
        replay_idx = lookup.loc[saved[role+"_row_ids"]].to_numpy(int)
        np.testing.assert_array_equal(replay_idx,idx)
        np.testing.assert_array_equal(saved[role+"_subjects"],np.unique(data[3][idx]))
        for neutral in (False,True):
            a,b = [predict(x,data,replay_idx,neutral) for x in (m,restored)]
            require(set(a)==set(b),"Replay keys")
            for k in a:
                np.testing.assert_array_equal(a[k],b[k],err_msg=f"{role}/{k}")
        fc.verify_anchor(restored,data[0][idx],data[1][idx])
    return str(path.relative_to(out)),sha256(path),restored


def run_dataset(name,cfg,root,out,inputs):
    path = base.register(inputs,f"{name}/npz",root/cfg["npz"])
    data,sd_audit = load_data(path)
    spec = cfg["splits"]
    path = spec[str(SEED)] if isinstance(spec,dict) else spec
    path = base.register(inputs,f"{name}/splits",root/path)
    folds = base.folds(base.load_splits(path,data),data)
    tests,training,scores,details,selected,audits = [],[],[],[],[],[]
    for fold,(held,tr,te,inner) in folds.items():
        for kind in KINDS:
            ident = dict(dataset=name,model=kind,seed=SEED,Fold=fold,test_subject=held)
            best,t,v = tune(data,inner,kind,ident,cfg.get("bounds"))
            m = fit(data,tr,kind,best["lam"],cfg.get("bounds"))
            path,digest,m = save_replay(out,m,data,tr,te,ident)
            tests.append(prediction_rows(m,data,te,ident,"test",best["lam"]))
            train = prediction_rows(m,data,tr,ident,"train",best["lam"])
            training.append(person_metrics(train))
            del train
            scores.extend(t)
            details.extend(v)
            selected.append(dict(best,model_path=path,sha256=digest,
                n_parameters=m["n_parameters"],n_centers=m["n_centers"],**sd_audit))
            audits.append(dict(ident,n_train=len(tr),n_test=len(te),
                outer_disjoint=True,inner_disjoint=True,inner_coverage=True,
                anchor_verified=True,zero_delta_verified=True,train_only_fit=True,
                train_replay_verified=True,test_replay_verified=True,
                neutral_replay_verified=True,n_train_positive_sd=int((data[1][tr,1]>0).sum())))
        print(f"PASS {name}/fold_{fold:03d}",flush=True)
    r,a = pd.concat(tests,ignore_index=True),pd.concat(training,ignore_index=True)
    n,k = len(data[4]),len(folds)
    require(len(selected)==k*len(KINDS),"Refit coverage")
    require(len(scores)==len(selected)*len(LAMBDAS),"Tuning coverage")
    require(len(details)==len(scores)*(k-1),"Inner coverage")
    require(len(r)==n*len(KINDS),"Test coverage")
    require(len(a)==2*k*(k-1)*len(KINDS),"Training person coverage")
    require(a.n_rows.sum()==2*n*(k-1)*len(KINDS),"Training row coverage")
    require(not r.duplicated(["model","row_id"]).any(),"Duplicate test rows")
    require(not a.duplicated(["model","Fold","subject","condition"]).any(),"Duplicate summaries")
    require(a.subject.ne(a.test_subject).all(),"Training person leakage")
    order = np.argsort(data[4])
    for _,g in r.groupby("model"):
        g = g.sort_values("row_id")
        for col,x in (("row_id",data[4]),("subject",data[3]),("y_true",data[2]),
                      ("force",data[1][:,0]),("force_sd",data[1][:,1])):
            np.testing.assert_array_equal(g[col],x[order])
    return r,a,*map(pd.DataFrame,(scores,details,selected,audits))


def macro(p,keys):
    return p.groupby(keys,as_index=False).agg(
        **{k:(k,"mean") for k in METRICS},n_subjects=("subject","nunique"))


def main():
    parser = argparse.ArgumentParser()
    for k in ("config","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    a = parser.parse_args()
    require(not a.out.exists(),"Output directory must be fresh")
    inputs = {}
    cfg = base.register(inputs,"config",a.config)
    for name,path in (("core",fc.__file__),("split_helpers",base.__file__),("runner",__file__)):
        base.register(inputs,f"source/{name}",path)
    specs = json.loads(cfg.read_text())["datasets"]
    require(bool(specs),"Empty datasets")
    a.out.mkdir(parents=True)
    with threadpool_limits(limits=1):
        results = [run_dataset(n,c,cfg.parent,a.out,inputs) for n,c in sorted(specs.items())]
    r,tr,t,v,s,u = [pd.concat(x,ignore_index=True) for x in zip(*results)]
    p = person_metrics(r)
    m = macro(p,["dataset","model","condition"])
    tm = macro(tr,["dataset","model","Fold","condition"])
    tables = dict(test_predictions=r,training_person_metrics=tr,training_fold_metrics=tm,
        tuning_results=t,tuning_inner_person_metrics=v,selected_params=s,split_audit=u,
        subject_metrics=p,macro_metrics=m)
    for name,table in tables.items():
        table.to_csv(a.out/f"{name}.csv",index=False,float_format="%.17g")
    saved = pd.read_csv(a.out/"test_predictions.csv",float_precision="round_trip")
    for k in ("row_id","y_true","y_hat","neutral_y_hat","force_sd","r_corr"):
        np.testing.assert_array_equal(saved[k],r[k])
    for row in s.itertuples():
        require(sha256(a.out/row.model_path)==row.sha256,"Changed model JSON")
    for k,e in inputs.items():
        require(sha256(e["path"])==e["sha256"],f"Changed input: {k}")
    write_json(a.out/"summary.json",dict(status="pass",split_seed=SEED,
        deterministic=True,n_repeated_seed_fits=0,lambdas=list(LAMBDAS),models=list(KINDS),
        n_refits=len(s),n_inner_fits=len(t)*3,n_models_replayed=len(s),n_centers=12,
        kmeans_n_init=1,kmeans_max_iter=100,thread_limit=1,huber_delta_log_R=.01,
        center_weight=0.,validation="equal_person_MAE",lambda_tie_break="larger_lambda",
        dataset_bounds={n:c.get("bounds") for n,c in specs.items()},
        missing_SD_policy="zero_fill_missing_array",output_residual=False,
        full_training_rows_saved=False,training_metrics_in_sample=True,
        train_test_neutral_replay_verified=True,split_checks_passed=True,
        neutral_predictions_diagnostic_only=True,person_centered_RMSE_diagnostic_only=True,
        table_counts={k:len(v) for k,v in tables.items()},
        solver_policy="irls_then_lbfgs_checked_gradient",
        gradient_tolerance=fc.GRAD_TOL,
        optimality_norm="gradient_inf",
        irls_max_iter=fc.MAX_ITER,
        lbfgs_max_iter=fc.LBFGS_MAX_ITER,
        all_training_solves_optimality_verified=True))
    write_json(a.out/"hashes.json",dict(inputs=inputs,outputs={
        str(f.relative_to(a.out)):sha256(f) for f in sorted(a.out.rglob("*")) if f.is_file()}))
    print(m.round(6).to_string(index=False))


if __name__=="__main__":
    main()

# Training predictions are summarized per fold/person, then discarded.
# Every JSON is reloaded and replayed on train/test, natural/neutral inputs.
# Saved metrics and test rows are generated from the restored model.
# Replay uses exact equality with identical batches; no refitting.
# Missing SD is zero-filled and flagged, not evidence of force dynamics.
# Requires latest RBF core metadata patches and saved seed-2026 splits.
# CF+WF: 144 outer refits, 1728 inner fits, 144 model replays.
# Not execution-tested.

