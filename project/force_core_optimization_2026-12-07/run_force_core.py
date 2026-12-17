# run_force_core.py
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import force_core as fc
from extract_r import require, evidence, sha256, write_json

SEED = 2026
LAMBDAS = (0., 1e-5, 1e-4, 1e-3)
SPLIT_COLS = ["Fold", "test_subject", "inner_fold", "role", "row_id", "subject"]


def register(inputs, key, path):
    path = Path(path).resolve()
    require(path.is_file(), f"Missing input: {path}")
    inputs[key] = evidence(path)
    return path


def load_data(path):
    with np.load(path, allow_pickle=False) as z:
        raw = z["phys_feat_segments"].astype(np.float32).astype(float)
        F = z["contact_force_mean"].reshape(-1).astype(np.float32).astype(float)
        y = z["SpO2_mean"].reshape(-1).astype(np.float32).astype(float)
        s = z["Sub"].reshape(-1)
        ids = z["row_id"].reshape(-1) if "row_id" in z else np.arange(len(y))
    require(raw.shape == (len(y), 5), "Feature shape")
    require(len(F) == len(y) == len(s) == len(ids) > 0, "Data length")
    require(all(np.isfinite(x).all() for x in (raw,F,y,s,ids)), "Nonfinite data")
    require(all(np.equal(x,np.floor(x)).all() for x in (s,ids)), "Invalid IDs")
    require(len(np.unique(ids)) == len(ids), "Duplicate IDs")
    return raw,F,y,s.astype(int),ids.astype(int)


def load_splits(path, data):
    d = pd.read_csv(path, float_precision="round_trip")
    require(set(SPLIT_COLS+["seed"]) <= set(d), "Missing split columns")
    require(d.seed.eq(SEED).all(), "Split seed mismatch")
    d = d[SPLIT_COLS].copy()
    require(not d.isna().any().any(), "Missing split values")
    for k in set(SPLIT_COLS)-{"role"}:
        require(np.isfinite(d[k]).all() and d[k].mod(1).eq(0).all(), f"Invalid {k}")
        d[k] = d[k].astype(int)
    require(not d.duplicated().any(), "Duplicate splits")
    require(set(d.role)=={"outer_train","outer_test","inner_train","inner_val"},
            "Invalid roles")
    outer = d.role.str.startswith("outer")
    require(d.loc[outer,"inner_fold"].eq(0).all(), "Outer index")
    require(d.loc[~outer,"inner_fold"].between(1,3).all(), "Inner index")
    lookup = pd.Series(np.arange(len(data[4])),index=data[4])
    require(d.row_id.isin(lookup.index).all(), "Unknown row IDs")
    d["pos"] = lookup.loc[d.row_id].to_numpy()
    np.testing.assert_array_equal(d.subject,data[3][d.pos])
    return d


def partition(g, role, k=0):
    x = g.loc[g.role.eq(role)&g.inner_fold.eq(k),"pos"].to_numpy(int)
    require(len(x)>0 and len(np.unique(x))==len(x), "Invalid partition")
    return np.sort(x)


def check_split(tr,te,universe,s):
    require(not np.intersect1d(tr,te).size, "Row leakage")
    require(not np.intersect1d(s[tr],s[te]).size, "Subject leakage")
    np.testing.assert_array_equal(np.sort(np.r_[tr,te]),np.sort(universe))


def folds(d,data):
    s = data[3]
    result = {}
    for fold,g in d.groupby("Fold",sort=True):
        require(g.test_subject.nunique()==1, "Ambiguous test subject")
        held = int(g.test_subject.iloc[0])
        tr,te = partition(g,"outer_train"),partition(g,"outer_test")
        check_split(tr,te,np.arange(len(s)),s)
        np.testing.assert_array_equal(te,np.flatnonzero(s==held))
        inner = []
        for k in (1,2,3):
            it,iv = partition(g,"inner_train",k),partition(g,"inner_val",k)
            check_split(it,iv,tr,s)
            inner.append((k,it,iv))
        np.testing.assert_array_equal(np.sort(np.concatenate([v for _,_,v in inner])),tr)
        result[int(fold)] = held,tr,te,inner
    np.testing.assert_array_equal(sorted(v[0] for v in result.values()),np.unique(s))
    return result


def fit(data,idx,kind,lam,bounds=None):
    raw,F,y,s,_ = data
    model = fc.fit(raw[idx],F[idx],y[idx],s[idx],kind,lam,bounds=bounds)
    require(model["n_train_rows"]==len(idx), "Training coverage")
    fc.verify_anchor(model,raw[idx],F[idx])
    return model


def predict(model,data,idx,neutral=False):
    raw,F,_,_,_ = data
    force = np.full(len(idx),model["F_mean"]) if neutral else F[idx]
    p = fc.predict(model,raw[idx],force)
    require(all(len(v)==len(idx) and np.isfinite(v).all() for v in p.values()),
            "Invalid predictions")
    expected = p["r_corr_preclip"]
    np.testing.assert_array_equal(
        expected,p["r_optical"]+p["force_correction"])
    if model.get("bounds") is not None:
        lo,hi = model["bounds"]
        expected = np.clip(expected,(110.-hi)/25.,(110.-lo)/25.)
        require(np.all((p["y"]>=lo-1e-10)&(p["y"]<=hi+1e-10)),
                "Prediction outside bounds")
    np.testing.assert_array_equal(p["r_corr"],expected)
    np.testing.assert_array_equal(p["y"],110.-25.*p["r_corr"])
    np.testing.assert_array_equal(p["delta"],0.)
    if neutral:
        np.testing.assert_array_equal(p["force_correction"],0.)
        np.testing.assert_array_equal(p["r_corr_preclip"],p["r_optical"])
    return p


def person_mae(data,idx,p):
    e = np.abs(p["y"]-data[2][idx])
    return pd.Series(e).groupby(data[3][idx]).mean()


def tune(data,inner,kind,identity,bounds=None):
    scores,details = [],[]
    for lam in LAMBDAS:
        values = []
        for k,it,iv in inner:
            model = fit(data,it,kind,lam,bounds)
            v = person_mae(data,iv,predict(model,data,iv))
            values.append(v)
            details.extend(dict(identity,lam=lam,inner_fold=k,subject=int(s),
                                MAE=float(e),n_train_rows=len(it),n_val_rows=len(iv))
                           for s,e in v.items())
        v = pd.concat(values)
        require(v.index.is_unique, "Repeated validation person")
        scores.append(dict(identity,lam=lam,val_MAE=float(v.mean()),
                           n_val_subjects=len(v)))
    best = min(scores,key=lambda r:(r["val_MAE"],-r["lam"]))
    return best,scores,details


def jsonable(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:jsonable(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [jsonable(v) for v in x]
    return x


def prediction_rows(model,data,idx,identity,split,lam):
    raw,F,y,s,ids = data
    p = predict(model,data,idx)
    q = predict(model,data,idx,neutral=True)
    r = pd.DataFrame(dict(**identity,split=split,lam=lam,
        row_id=ids[idx],subject=s[idx],y_true=y[idx],force=F[idx],
        neutral_force=model["F_mean"],R=p["r_raw"],r_optical=p["r_optical"],
        r_corr=p["r_corr"],y_hat=p["y"],delta=p["delta"],
        optical_correction=p["optical_correction"],force_correction=p["force_correction"],
        neutral_r_corr=q["r_corr"],neutral_y_hat=q["y"],
        neutral_force_correction=q["force_correction"]))
    for k in ("r_corr_preclip","r_correction_preclip","r_correction",
              "clip_adjustment_R","clipped"):
        r[k] = p[k]
        r["neutral_"+k] = q[k]
    r["y_hat_preclip"] = 110.-25.*r.r_corr_preclip
    r["neutral_y_hat_preclip"] = 110.-25.*r.neutral_r_corr_preclip
    r["force_effect_R_preclip"] = (
        r.r_corr_preclip-r.neutral_r_corr_preclip)
    r["force_effect_SpO2_preclip"] = -25.*r.force_effect_R_preclip
    r["error"],r["neutral_error"] = r.y_hat-r.y_true,r.neutral_y_hat-r.y_true
    r["force_effect_R"] = r.r_corr-r.neutral_r_corr
    r["force_effect_SpO2"] = r.y_hat-r.neutral_y_hat
    np.testing.assert_allclose(
        r.force_effect_R_preclip,r.force_correction,atol=1e-10,rtol=0)
    np.testing.assert_allclose(
        r.force_effect_R,r.force_effect_R_preclip+
        r.clip_adjustment_R-r.neutral_clip_adjustment_R,atol=1e-10,rtol=0)
    np.testing.assert_allclose(r.force_effect_SpO2,-25*r.force_effect_R,atol=1e-10,rtol=0)
    require(np.all(np.abs(r.force_effect_R)<=
                   np.abs(r.force_effect_R_preclip)+1e-10),
            "Clipping amplified force effect")
    if model["kind"]=="no_force":
        for k in ("y_hat","r_corr","r_corr_preclip"):
            np.testing.assert_array_equal(r[k],r["neutral_"+k])
    return r


def run_dataset(name,cfg,base,out,inputs):
    data = load_data(register(inputs,f"{name}/npz",base/cfg["npz"]))
    spec = cfg["splits"]
    path = spec[str(SEED)] if isinstance(spec,dict) else spec
    d = load_splits(register(inputs,f"{name}/splits",base/path),data)
    fs = folds(d,data)
    rows,scores,details,selected,audits = [],[],[],[],[]
    bounds = cfg.get("bounds")
    for fold,(held,tr,te,inner) in fs.items():
        for kind in fc.KINDS:
            ident = dict(dataset=name,model=kind,seed=SEED,Fold=fold,test_subject=held)
            best,sc,dt = tune(data,inner,kind,ident,bounds)
            lam = best["lam"]
            model = fit(data,tr,kind,lam,bounds)
            path = out/"models"/name/kind/f"fold_{fold:03d}.json"
            path.parent.mkdir(parents=True,exist_ok=True)
            write_json(path,jsonable(dict(metadata=ident,model=model,
                train_row_ids=data[4][tr],test_row_ids=data[4][te],
                train_subjects=np.unique(data[3][tr]),test_subject=held)))
            rows.extend(prediction_rows(model,data,idx,ident,role,lam)
                        for role,idx in (("train",tr),("test",te)))
            scores.extend(sc)
            details.extend(dt)
            selected.append(dict(best,model_path=str(path.relative_to(out)),
                                 sha256=sha256(path),n_parameters=model["n_parameters"],
                                 bounds_enabled=bounds is not None,
                                 bounds_lo=bounds[0] if bounds is not None else None,
                                 bounds_hi=bounds[1] if bounds is not None else None))
            audits.append(dict(ident,n_train=len(tr),n_test=len(te),
                outer_disjoint=True,inner_disjoint=True,inner_coverage=True,
                anchor_verified=True,zero_delta_verified=True,train_only_fit=True))
    r = pd.concat(rows,ignore_index=True)
    keys = ["model","Fold","split","row_id"]
    require(not r.duplicated(keys).any(), "Duplicate prediction rows")
    for kind,g in r.groupby("model"):
        test = g[g.split.eq("test")].sort_values("row_id")
        order = np.argsort(data[4])
        for k,x in (("row_id",data[4]),("subject",data[3]),("y_true",data[2])):
            np.testing.assert_array_equal(test[k],x[order])
        require(len(g[g.split.eq("train")])==len(data[4])*(len(fs)-1),"Train coverage")
    require(len(selected)==len(fs)*len(fc.KINDS),"Refit coverage")
    require(len(scores)==len(selected)*len(LAMBDAS),"Tuning coverage")
    return r,*map(pd.DataFrame,(scores,details,selected,audits))


def main():
    parser = argparse.ArgumentParser()
    for k in ("config","out"): parser.add_argument("--"+k,required=True,type=Path)
    a = parser.parse_args()
    require(not a.out.exists(),"Output must be fresh")
    inputs = {}
    cfg = register(inputs,"config",a.config)
    register(inputs,"force_core",fc.__file__)
    register(inputs,"runner",__file__)
    specs = json.loads(cfg.read_text())["datasets"]
    require(bool(specs),"Empty datasets")
    a.out.mkdir(parents=True)
    results = [run_dataset(n,c,cfg.parent,a.out,inputs) for n,c in sorted(specs.items())]
    r,t,v,s,u = [pd.concat(x,ignore_index=True) for x in zip(*results)]
    test = r[r.split.eq("test")].copy()
    test["abs_error"],test["sq_error"] = test.error.abs(),test.error**2
    p = test.groupby(["dataset","model","subject"],as_index=False).agg(
        MAE=("abs_error","mean"),MSE=("sq_error","mean"),bias=("error","mean"))
    p["RMSE"],p["abs_bias"] = np.sqrt(p.MSE),p.bias.abs()
    m = p.groupby(["dataset","model"],as_index=False)[["MAE","MSE","RMSE","bias","abs_bias"]].mean()
    tables = dict(predictions=r,train_predictions=r[r.split.eq("train")],
        test_predictions=test,tuning_results=t,tuning_inner_person_metrics=v,
        selected_params=s,split_audit=u,subject_metrics=p,macro_metrics=m)
    for name,table in tables.items():
        table.to_csv(a.out/f"{name}.csv",index=False,float_format="%.17g")
    for row in s.itertuples():
        require(sha256(a.out/row.model_path)==row.sha256,"Model hash mismatch")
    for k,e in inputs.items():
        require(sha256(e["path"])==e["sha256"],f"Changed input: {k}")
    write_json(a.out/"summary.json",dict(status="pass",deterministic=True,
        split_seed=SEED,n_repeated_seed_fits=0,lambdas=list(LAMBDAS),
        n_refits=len(s),n_inner_fits=len(t)*3,validation="equal_person_MAE",
        neutral_force="training_weighted_mean",neutral_optical_features_unchanged=True,
        neutral_predictions_diagnostic_only=True,output_residual=False,
        split_checks_passed=True,table_counts={k:len(v) for k,v in tables.items()},
        dataset_bounds={n:c.get("bounds") for n,c in specs.items()},
        clipping_space="Rc",
        clipping_enabled=any(c.get("bounds") is not None for c in specs.values()),
        preclip_predictions_retained=True,
        preclip_force_terms_retained=True,
        force_effect_preclip_and_postclip_reported=True,
        bounds_used_during_validation=True,
        training_objective_clipped=False))
    write_json(a.out/"hashes.json",dict(inputs=inputs,outputs={
        str(f.relative_to(a.out)):sha256(f) for f in sorted(a.out.rglob("*")) if f.is_file()}))
    print(m.round(6).to_string(index=False))


if __name__=="__main__":
    main()

# Uses saved seed-2026 splits only; no repeated deterministic fits.
# Config splits accepts a CSV path or the previous seed-to-path mapping.
# CF+WF: 144 outer refits, 576 lambda candidates, 1728 inner fits.
# Neutral predictions replace explicit force with the training mean,
# retaining optical features; this is not a causal intervention.
# Train predictions are in-sample diagnostics; macro metrics use test only.
# Stronger lambda wins exact ties. No clipping or screening.
# Assumes latest force_core.py interface. Not execution-tested.

