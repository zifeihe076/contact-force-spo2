# run_mae_physics.py
import argparse
import importlib.util
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

SEEDS = (2026,2027,2028)
MODES = ("full","no_force")
BETAS = (0.1,0.5)
FORCE_REGS = (0.,0.1)
GRID = tuple(product(BETAS,FORCE_REGS))
ATOL = 1e-5
METRICS = ["MAE","RMSE","MSE","bias","abs_bias","person_centered_RMSE"]


def load_core(path):
    spec = importlib.util.spec_from_file_location("mae_native_core",path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Invalid core module")
    core = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = core
    spec.loader.exec_module(core)
    return core


def forward(model,raw,F):
    return model(raw,F)


def get_native(model):
    return model.base


def model_args(core,data,idx,cfg,mode,seed):
    return core.initialize_args(data,idx,cfg,mode,seed)


def fit_model(core,data,tr,va,cfg,name,mode,seed,beta,reg,epochs=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    args,kwargs = model_args(core,data,tr,cfg,mode,seed)
    train = tuple(x[tr] for x in data[:4])
    val = None if va is None else tuple(x[va] for x in data[:4])
    m,a = mp.fit(train,val,name,reg,args,kwargs,forward,get_native,
                 seed=seed,refit_epochs=epochs,smooth_l1_beta=beta)
    require(a["n_parameters"]==339,"Parameter count")
    require(a["n_train_rows"]==len(tr),"Training coverage")
    require(a["epochs_completed"]<=mp.EPOCHS[name],"Epoch budget")
    require(a["optimizer_steps"]==mp.step_budget(a["epochs_completed"]),"Step count")
    require(a["optimizer_steps"]<=mp.step_budget(mp.EPOCHS[name]),"Step budget")
    if epochs is not None:
        require(a["epochs_completed"]==epochs,"Refit epoch mismatch")
    return m,a


def predict(m,data,idx,mode,reference=None):
    raw,F,_,_,_ = data
    p = mp.predict(m,raw[idx],F[idx],forward,reference)
    for k in ("y","r_corr","spo2_phys","delta"):
        require(k in p and len(p[k])==len(idx),"Prediction shape")
        require(np.isfinite(p[k]).all(),"Nonfinite prediction")
    np.testing.assert_array_equal(p["delta"],0.)
    np.testing.assert_array_equal(p["y"],p["spo2_phys"])
    b = m.base
    alpha = float((torch.nn.functional.softplus(b.alpha_raw)+1e-6).item())
    beta = float(b.beta.item())
    lo,hi = float(b.cfg.spo2_min),float(b.cfg.spo2_max)
    rc = torch.as_tensor(p["r_corr"],dtype=torch.float32)
    expected = lo+(hi-lo)*torch.sigmoid(-(alpha*rc+beta))
    np.testing.assert_allclose(p["y"],expected.numpy(),atol=ATOL,rtol=0)
    if mode=="no_force":
        q = mp.predict(m,raw[idx],F[idx]+1.,forward)
        for k in ("y","r_corr"):
            np.testing.assert_allclose(p[k],q[k],atol=ATOL,rtol=0)
    return p


def tune(core,data,inner,cfg,name,mode,fold,held):
    scores,details = [],[]
    ident = dict(dataset=name,model=mode,Fold=fold,test_subject=held,seed=2026)
    for gi,(beta,reg) in enumerate(GRID):
        values,epochs = [],[]
        for k,it,iv in inner:
            m,a = fit_model(core,data,it,iv,cfg,name,mode,2026,beta,reg)
            v = base.person_mae(data,iv,predict(m,data,iv,mode))
            values.append(v)
            epochs.append(a["best_epoch"])
            details.extend(dict(ident,grid_index=gi,smooth_l1_beta=beta,
                force_reg=reg,inner_fold=k,subject=int(s),MAE=float(e),
                best_epoch=a["best_epoch"],best_step=a["best_step"],
                epochs_completed=a["epochs_completed"],optimizer_steps=a["optimizer_steps"])
                for s,e in v.items())
        v = pd.concat(values)
        require(v.index.is_unique and np.isfinite(v).all(),"Validation coverage")
        scores.append(dict(ident,grid_index=gi,smooth_l1_beta=beta,force_reg=reg,
            val_MAE=float(v.mean()),n_val_subjects=len(v),refit_epochs=int(np.median(epochs))))
    return min(scores,key=lambda x:(x["val_MAE"],x["grid_index"])),scores,details


def prediction_rows(m,data,idx,ident,a,split):
    raw,F,y,s,ids = data
    mode = ident["model"]
    p = predict(m,data,idx,mode)
    q = predict(m,data,idx,mode,a["force_reference"])
    r = pd.DataFrame(dict(**ident,split=split,row_id=ids[idx],subject=s[idx],
        y_true=y[idx],force=F[idx].reshape(-1),R=raw[idx,4],
        y_hat=p["y"],r_corr=p["r_corr"],spo2_phys=p["spo2_phys"],delta=p["delta"],
        neutral_y_hat=q["y"],neutral_r_corr=q["r_corr"],
        force_reference=a["force_reference"],smooth_l1_beta=a["smooth_l1_beta"],
        force_reg=a["force_reg"]))
    r["error"],r["neutral_error"] = r.y_hat-r.y_true,r.neutral_y_hat-r.y_true
    r["force_effect_R"] = r.r_corr-r.neutral_r_corr
    r["force_effect_SpO2"] = r.y_hat-r.neutral_y_hat
    if mode=="no_force":
        for k in ("force_effect_R","force_effect_SpO2"):
            np.testing.assert_allclose(r[k],0.,atol=ATOL,rtol=0)
    return r


def error_metrics(e):
    e = np.asarray(e,dtype=float)
    b,mse = float(e.mean()),float(np.mean(e**2))
    return dict(MAE=float(abs(e).mean()),MSE=mse,RMSE=np.sqrt(mse),
                bias=b,abs_bias=abs(b),person_centered_RMSE=np.sqrt(np.mean((e-b)**2)))


def person_metrics(rows):
    keys = ["dataset","model","seed","Fold","test_subject","subject","split"]
    records = []
    for ident,g in rows.groupby(keys,sort=True):
        for condition,col in (("natural","y_hat"),("neutral","neutral_y_hat")):
            records.append(dict(zip(keys,ident),condition=condition,
                n_rows=len(g),**error_metrics(g[col]-g.y_true)))
    return pd.DataFrame(records)


def save_replay(core,m,data,tr,te,cfg,ident,a,out,hashes):
    path = out/"models"/ident["dataset"]/ident["model"]/f"seed_{ident['seed']}"/f"fold_{ident['Fold']:03d}.pt"
    path.parent.mkdir(parents=True,exist_ok=True)
    state = {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    payload = dict(metadata=ident,state_dict=state,audit=base.jsonable(a),
        train_row_ids=data[4][tr].tolist(),test_row_ids=data[4][te].tolist(),
        train_subjects=np.unique(data[3][tr]).tolist(),
        test_subjects=np.unique(data[3][te]).tolist(),input_hashes=hashes)
    torch.save(payload,path)
    digest = sha256(path)
    saved = torch.load(path,map_location="cpu",weights_only=True)
    require(saved["metadata"]==ident and saved["input_hashes"]==hashes,"Checkpoint metadata")
    require(saved["audit"]==payload["audit"],"Checkpoint audit mismatch")
    torch.manual_seed(ident["seed"])
    np.random.seed(ident["seed"])
    args,kwargs = model_args(core,data,tr,cfg,ident["model"],ident["seed"])
    restored = mp.initialize_model(*args,**kwargs)
    restored.load_state_dict(saved["state_dict"],strict=True)
    restored.eval()
    require(set(restored.state_dict())==set(state),"State keys")
    for k,v in restored.state_dict().items():
        torch.testing.assert_close(v,state[k],atol=0.,rtol=0.)
    for role,idx in (("train",tr),("test",te)):
        np.testing.assert_array_equal(saved[role+"_row_ids"],data[4][idx])
        np.testing.assert_array_equal(saved[role+"_subjects"],np.unique(data[3][idx]))
        for reference in (None,a["force_reference"]):
            p,q = [predict(x,data,idx,ident["model"],reference) for x in (m,restored)]
            require(set(p)==set(q),"Replay keys")
            for k in p: np.testing.assert_allclose(p[k],q[k],atol=ATOL,rtol=0)
    require(sha256(path)==digest,"Checkpoint changed")
    return restored,str(path.relative_to(out)),digest


def run_dataset(core,name,cfg,root,out,inputs):
    path = base.register(inputs,f"{name}/npz",root/cfg["npz"])
    data = base.load_data(path)
    spec = cfg["splits"]
    path = base.register(inputs,f"{name}/splits",root/(spec["2026"] if isinstance(spec,dict) else spec))
    folds = base.folds(base.load_splits(path,data),data)
    hashes = {k:v["sha256"] for k,v in inputs.items()
              if k.startswith("source/") or k in ("core","config",f"{name}/npz",f"{name}/splits")}
    tests,training,scores,details,selected,audits = [],[],[],[],[],[]
    for fold,(held,tr,te,inner) in folds.items():
        for mode in MODES:
            best,t,v = tune(core,data,inner,cfg,name,mode,fold,held)
            scores.extend(t)
            details.extend(v)
            for seed in SEEDS:
                ident = dict(dataset=name,model=mode,seed=seed,Fold=fold,test_subject=held)
                m,a = fit_model(core,data,tr,None,cfg,name,mode,seed,
                    best["smooth_l1_beta"],best["force_reg"],best["refit_epochs"])
                m,path,digest = save_replay(core,m,data,tr,te,cfg,ident,a,out,hashes)
                tests.append(prediction_rows(m,data,te,ident,a,"test"))
                training.append(person_metrics(prediction_rows(m,data,tr,ident,a,"train")))
                selected.append(dict(best,**dict(seed=seed,tuning_seed=2026,retuned=False,
                    model_path=path,sha256=digest,n_parameters=339,optimizer_steps=a["optimizer_steps"])))
                audits.append(dict(ident,n_train=len(tr),n_test=len(te),split_verified=True,
                    state_replay_verified=True,neutral_replay_verified=True,
                    physical_mapping_verified=True,zero_delta_verified=True))
        print(f"PASS {name}/fold_{fold:03d}",flush=True)
    r,tr = pd.concat(tests,ignore_index=True),pd.concat(training,ignore_index=True)
    n,k,j,z = len(data[4]),len(folds),len(MODES),len(SEEDS)
    require(len(r)==n*j*z and len(selected)==k*j*z,"Outer coverage")
    require(len(scores)==k*j*len(GRID) and len(details)==len(scores)*(k-1),"Tuning coverage")
    require(len(tr)==2*k*(k-1)*j*z and tr.n_rows.sum()==2*n*(k-1)*j*z,"Training coverage")
    require(not r.duplicated(["model","seed","row_id"]).any(),"Duplicate tests")
    require(tr.subject.ne(tr.test_subject).all(),"Training subject leakage")
    order = np.argsort(data[4])
    for _,g in r.groupby(["model","seed"]):
        g = g.sort_values("row_id")
        for col,x in (("row_id",data[4]),("subject",data[3]),("y_true",data[2])):
            np.testing.assert_array_equal(g[col],x[order])
    for _,g in pd.DataFrame(selected).groupby(["model","Fold"]):
        require(set(g.seed)==set(SEEDS),"Seed coverage")
        require(g[["grid_index","smooth_l1_beta","force_reg","refit_epochs"]].nunique().eq(1).all(),"Retuning")
    return r,tr,*map(pd.DataFrame,(scores,details,selected,audits))


def main():
    global mp,base,require,evidence,sha256,write_json
    parser = argparse.ArgumentParser()
    for k in ("config","core","out"): parser.add_argument("--"+k,required=True,type=Path)
    a = parser.parse_args()
    core = load_core(a.core.resolve())
    import mae_physics as mp
    import run_force_core as base
    from extract_r import require,evidence,sha256,write_json
    require(not a.out.exists(),"Output must be fresh")
    inputs = {}
    cfg = base.register(inputs,"config",a.config)
    base.register(inputs,"core",a.core)
    for k,path in (("mae_physics",mp.__file__),("runner",__file__),
                   ("split_helpers",base.__file__),("branch_fit",mp.branch_fit.__file__),
                   ("physics_only",mp.physics_only.__file__)):
        base.register(inputs,"source/"+k,path)
    specs = json.loads(cfg.read_text())["datasets"]
    require(bool(specs) and set(specs)<=set(mp.EPOCHS),"Dataset configuration")
    a.out.mkdir(parents=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        results = [run_dataset(core,n,c,cfg.parent,a.out,inputs) for n,c in sorted(specs.items())]
    r,tr,t,v,s,u = [pd.concat(x,ignore_index=True) for x in zip(*results)]
    p = person_metrics(r)
    b = p.groupby(["dataset","model","subject","condition"],as_index=False).agg(
        **{k:(k,"mean") for k in METRICS},n_seeds=("seed","nunique"),n_rows=("n_rows","first"))
    require(b.n_seeds.eq(len(SEEDS)).all(),"Seed coverage")
    m = b.groupby(["dataset","model","condition"],as_index=False).agg(
        **{k:(k,"mean") for k in METRICS},n_subjects=("subject","nunique"))
    tables = dict(test_predictions=r,training_person_metrics=tr,tuning_results=t,
        tuning_inner_person_metrics=v,selected_params=s,replay_audit=u,
        subject_metrics=p,seed_averaged_subject_metrics=b,macro_metrics=m)
    for name,table in tables.items():
        table.to_csv(a.out/f"{name}.csv",index=False,float_format="%.17g")
    saved = pd.read_csv(a.out/"test_predictions.csv",float_precision="round_trip")
    for k in ("row_id","subject","y_true","y_hat","neutral_y_hat","r_corr"):
        np.testing.assert_array_equal(saved[k],r[k])
    require(len(u)==len(s),"Replay coverage")
    for row in s.itertuples():
        require(sha256(a.out/row.model_path)==row.sha256,"Checkpoint hash mismatch")
    for k,ev in inputs.items(): require(sha256(ev["path"])==ev["sha256"],f"Changed input: {k}")
    write_json(a.out/"summary.json",dict(status="pass",architecture="physics_only",
        n_parameters=339,modes=list(MODES),seeds=list(SEEDS),tuning_seed=2026,split_seed=2026,
        smooth_l1_betas=list(BETAS),force_regs=list(FORCE_REGS),grid_size=len(GRID),
        n_inner_fits=len(t)*3,n_refits=len(s),n_checkpoints_replayed=len(u),
        retuned_later_seeds=False,refit_epoch_rule="median_inner_best_epoch",
        selection_metric="equal_person_validation_MAE",tie_break="lowest_grid_index",
        epoch_budgets=mp.EPOCHS,step_budgets={k:mp.step_budget(e) for k,e in mp.EPOCHS.items()},
        warmup=mp.WARMUP,patience=mp.PATIENCE,optimizer="AdamW",lr=mp.LR,weight_decay=mp.WD,
        grad_clip_norm=mp.GRAD_CLIP_NORM,output_residual=False,full_training_rows_saved=False,
        train_test_neutral_replay_verified=True,centered_RMSE_diagnostic_only=True,
        neutral_predictions_diagnostic_only=True,table_counts={k:len(v) for k,v in tables.items()}))
    write_json(a.out/"hashes.json",dict(inputs=inputs,outputs={
        str(f.relative_to(a.out)):sha256(f) for f in sorted(a.out.rglob("*")) if f.is_file()}))
    print(m.round(6).to_string(index=False))


if __name__=="__main__":
    main()

# Core loads before mae_physics; forward=model(raw,F), native=model.base.
# core.initialize_args(data,idx,cfg,mode,seed) returns (args,kwargs).
# CF+WF: 288 candidates, 864 inner fits, 216 outer refits and replays.
# All seeds reuse saved seed-2026 splits and selected hyperparameters/epochs.
# Median inner best epoch and lowest grid-index tie-break retained.
# No full training prediction CSV; training-person summaries only.

