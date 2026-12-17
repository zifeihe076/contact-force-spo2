# audit_mae_routes.py
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import native_core as nc
import mae_physics as mp
import run_force_core as base
from extract_r import require, evidence, sha256, write_json

SEEDS = (2026,2027,2028)
MODES = ("full","no_force")
N_SHUFFLES = 10
SHUFFLE_SEED = 2026
ATOL = 1e-5
ROUTES = ("natural","force_neutral","ppg_shuffle","force_shuffle")
METRICS = ["MAE","RMSE","MSE","bias","abs_bias","person_centered_RMSE"]


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def forward(model,raw,F):
    return model(raw,F)


def verify_manifest(study,inputs):
    path = study/"hashes.json"
    inputs["study/manifest"] = evidence(path)
    h = json.loads(path.read_text())
    required = {"summary.json","selected_params.csv","test_predictions.csv"}
    require(required<=set(h["outputs"]),"Missing registered outputs")
    for k,digest in h["outputs"].items():
        p = (study/k).resolve()
        require(p.is_relative_to(study.resolve()),"Escaping output path")
        require(sha256(p)==digest,f"Changed output: {k}")
        inputs["study/output/"+k] = evidence(p)
    for k,ev in h["inputs"].items():
        require(sha256(ev["path"])==ev["sha256"],f"Changed input: {k}")
        inputs["study/input/"+k] = evidence(Path(ev["path"]))
    require(json.loads((study/"summary.json").read_text())["status"]=="pass","Study failed")
    return h


def recording_groups(name,data,prov):
    _,_,_,s,ids = data
    if name=="cf":
        return np.array([f"person_{x}" for x in s]),"person_group_only"
    require(name=="wf","Unknown dataset")
    p = read(prov)
    require({"row_id","data_file"}<=set(p),"Missing provenance columns")
    require(p.row_id.is_unique,"Duplicate provenance IDs")
    require(not p[["row_id","data_file"]].isna().any().any(),"Missing provenance")
    require(p.data_file.astype(str).str.strip().ne("").all(),"Empty recording name")
    np.testing.assert_array_equal(np.sort(p.row_id),np.sort(ids))
    p = p.set_index("row_id").loc[ids]
    if "subject" in p:
        np.testing.assert_array_equal(p.subject,s)
    return np.array([f"{a}::{b}" for a,b in zip(s,p.data_file)]),"recording_file"


def shuffle_plan(name,fold,groups,ids):
    plans,audit = {},[]
    code = {"cf":1,"wf":2}[name]
    for route,rc in (("ppg_shuffle",1),("force_shuffle",2)):
        for repeat in range(1,N_SHUFFLES+1):
            rng = np.random.default_rng(np.random.SeedSequence(
                [SHUFFLE_SEED,code,fold,rc,repeat]))
            perm = np.arange(len(ids))
            for group in np.unique(groups):
                idx = np.flatnonzero(groups==group)
                perm[idx] = rng.permutation(idx)
            np.testing.assert_array_equal(np.sort(perm),np.arange(len(ids)))
            np.testing.assert_array_equal(groups[perm],groups)
            perm.setflags(write=False)
            plans[route,repeat] = perm
            digest = hashlib.sha256(np.asarray(ids[perm],dtype="<i8").tobytes()).hexdigest()
            audit.append(dict(dataset=name,Fold=fold,route=route,repeat=repeat,
                permutation_sha256=digest,n_rows=len(ids),
                moved_fraction=float(np.mean(perm!=np.arange(len(ids)))),
                within_group_verified=True))
    return plans,audit


def restore(study,row,data,split,cfg,manifest):
    path = (study/row.model_path).resolve()
    require(path.is_relative_to(study.resolve()),"Escaping checkpoint path")
    require(manifest["outputs"].get(row.model_path)==row.sha256,"Unregistered checkpoint")
    require(sha256(path)==row.sha256,"Checkpoint hash mismatch")
    ck = torch.load(path,map_location="cpu",weights_only=True)
    for k in ("dataset","model","seed","Fold","test_subject"):
        require(ck["metadata"][k]==getattr(row,k),f"Checkpoint metadata: {k}")
    for k,digest in ck["input_hashes"].items():
        require(k in manifest["inputs"],f"Unknown checkpoint input: {k}")
        require(manifest["inputs"][k]["sha256"]==digest,f"Checkpoint input mismatch: {k}")
    held,tr,te,_ = split
    require(held==row.test_subject,"Held-out subject mismatch")
    for role,idx in (("train",tr),("test",te)):
        np.testing.assert_array_equal(ck[role+"_row_ids"],data[4][idx])
        np.testing.assert_array_equal(ck[role+"_subjects"],np.unique(data[3][idx]))
    torch.manual_seed(row.seed)
    np.random.seed(row.seed)
    args,kwargs = nc.initialize_args(data,tr,cfg,row.model,row.seed)
    m = mp.initialize_model(*args,**kwargs)
    m.load_state_dict(ck["state_dict"],strict=True)
    m.eval()
    mp.verify_model(m)
    for k,v in m.state_dict().items():
        torch.testing.assert_close(v,ck["state_dict"][k],atol=0.,rtol=0.)
    a = ck["audit"]
    require(a["n_parameters"]==339,"Parameter count")
    require(a["smooth_l1_beta"]==row.smooth_l1_beta,"SmoothL1 beta mismatch")
    require(a["force_reg"]==row.force_reg,"Force regularization mismatch")
    require(a["epochs_completed"]==row.refit_epochs,"Refit epoch mismatch")
    require(a["optimizer_steps"]==mp.step_budget(row.refit_epochs),"Step mismatch")
    require(a["optimizer_steps"]<=mp.step_budget(mp.EPOCHS[row.dataset]),"Step budget")
    stats = mp.training_statistics(mp.prepare(tuple(x[tr] for x in data[:4])))
    for k,v in stats.items():
        np.testing.assert_allclose(a[k],v,atol=1e-10,rtol=0)
    return m,a,ck["state_dict"]


def predict(m,raw,F):
    p = mp.predict(m,raw,F,forward)
    for k in ("y","r_corr","spo2_phys","delta"):
        require(len(p[k])==len(raw) and np.isfinite(p[k]).all(),"Invalid output")
    np.testing.assert_array_equal(p["delta"],0.)
    np.testing.assert_array_equal(p["y"],p["spo2_phys"])
    b = m.base
    alpha = float((torch.nn.functional.softplus(b.alpha_raw)+1e-6).item())
    beta = float(b.beta.item())
    lo,hi = float(b.cfg.spo2_min),float(b.cfg.spo2_max)
    rc = torch.as_tensor(p["r_corr"],dtype=torch.float32)
    expected = lo+(hi-lo)*torch.sigmoid(-(alpha*rc+beta))
    np.testing.assert_allclose(p["y"],expected.numpy(),atol=ATOL,rtol=0)
    return p


def verify_replay(m,a,data,te,saved):
    raw,F,y,s,ids = [x[te] for x in data]
    require(len(saved)==len(te) and saved.row_id.is_unique,"Saved row coverage")
    saved = saved.set_index("row_id").loc[ids]
    for k,v in (("subject",s),("y_true",y),("force",F.reshape(-1)),("R",raw[:,4])):
        np.testing.assert_array_equal(saved[k],v)
    np.testing.assert_allclose(saved.force_reference,a["force_reference"],atol=ATOL,rtol=0)
    natural = predict(m,raw,F)
    neutral = predict(m,raw,np.full_like(F,a["force_reference"]))
    for k,v in (("y_hat",natural["y"]),("r_corr",natural["r_corr"]),
                ("spo2_phys",natural["spo2_phys"]),("delta",natural["delta"]),
                ("neutral_y_hat",neutral["y"]),("neutral_r_corr",neutral["r_corr"])):
        np.testing.assert_allclose(saved[k],v,atol=ATOL,rtol=0)
    return natural,neutral


def error_metrics(y,p):
    e = np.asarray(p,float)-np.asarray(y,float)
    b,mse = float(e.mean()),float(np.mean(e**2))
    c = float(np.sqrt(np.mean((e-b)**2)))
    np.testing.assert_allclose(mse,b*b+c*c,atol=1e-10,rtol=1e-10)
    return dict(MAE=float(abs(e).mean()),RMSE=np.sqrt(mse),MSE=mse,
                bias=b,abs_bias=abs(b),person_centered_RMSE=c)


def run_dataset(name,cfg,root,study,prov,selected,saved,inputs,h):
    cfg = dict(cfg)
    cfg.setdefault("dataset",name)
    require(cfg["dataset"]==name,"Dataset configuration mismatch")
    cfg["trainer"] = str(base.register(inputs,f"{name}/trainer",root/cfg["trainer"]))
    path = base.register(inputs,f"{name}/npz",root/cfg["npz"])
    require(sha256(path)==h["inputs"][f"{name}/npz"]["sha256"],"NPZ mismatch")
    data = base.load_data(path)
    spec = cfg["splits"]
    path = base.register(inputs,f"{name}/splits",root/(spec["2026"] if isinstance(spec,dict) else spec))
    require(sha256(path)==h["inputs"][f"{name}/splits"]["sha256"],"Split mismatch")
    folds = base.folds(base.load_splits(path,data),data)
    groups,scope = recording_groups(name,data,prov)
    models = selected[selected.dataset.eq(name)]
    require(not models.duplicated(["model","seed","Fold"]).any(),"Duplicate models")
    require(set(models.Fold)==set(folds),"Fold coverage")
    records,replays,permutations,group_audit = [],[],[],[]
    for fold,split in folds.items():
        held,tr,te,_ = split
        raw,F,y,s,ids = [x[te] for x in data]
        F = F.reshape(-1,1)
        require(np.all(s==held),"Subject mismatch")
        g = groups[te]
        plans,pa = shuffle_plan(name,fold,g,ids)
        permutations.extend(pa)
        for group in np.unique(g):
            group_audit.append(dict(dataset=name,Fold=fold,subject=held,
                group=group,group_scope=scope,n_rows=int((g==group).sum())))
        subset = models[models.Fold.eq(fold)]
        require(set(zip(subset.model,subset.seed))==
                {(m,s) for m in MODES for s in SEEDS},"Model/seed coverage")
        for row in subset.itertuples():
            m,a,state = restore(study,row,data,split,cfg,h)
            old = saved[saved.dataset.eq(name)&saved.model.eq(row.model)&
                        saved.seed.eq(row.seed)&saved.Fold.eq(fold)]
            natural,neutral = verify_replay(m,a,data,te,old)
            ident = dict(dataset=name,model=row.model,seed=row.seed,Fold=fold,
                         subject=held,group_scope=scope)
            for route,repeat,perm in [("natural",0,None),("force_neutral",0,None)]+[
                    (r,k,p) for (r,k),p in plans.items()]:
                if route=="natural": p = natural
                elif route=="force_neutral": p = neutral
                elif route=="ppg_shuffle": p = predict(m,raw[perm],F)
                else: p = predict(m,raw,F[perm])
                if row.model=="no_force" and route in ("force_neutral","force_shuffle"):
                    for k in ("y","r_corr"):
                        np.testing.assert_allclose(p[k],natural[k],atol=ATOL,rtol=0)
                records.append(dict(ident,route=route,repeat=repeat,n_rows=len(y),
                    moved_fraction=float(np.mean(perm!=np.arange(len(y)))) if perm is not None else 0.,
                    **error_metrics(y,p["y"])))
            for k,v in m.state_dict().items():
                torch.testing.assert_close(v,state[k],atol=0.,rtol=0.)
            replays.append(dict(ident,n_rows=len(y),n_groups=len(np.unique(g)),
                checkpoint_replay_verified=True,state_unchanged=True,
                grouping_verified=True,physical_mapping_verified=True))
        print(f"PASS {name}/fold_{fold:03d}",flush=True)
    p = pd.DataFrame(records)
    count = len(MODES)*len(SEEDS)*(2+2*N_SHUFFLES)
    require(len(p)==len(folds)*count,"Metric coverage")
    require(p.n_rows.sum()==len(data[4])*count,"Row coverage")
    return p,*map(pd.DataFrame,(replays,permutations,group_audit))


def aggregate(p):
    keys = ["dataset","model","subject","route","group_scope"]
    cols = METRICS+["moved_fraction"]
    require(not p.duplicated(keys+["seed","repeat"]).any(),"Duplicate metrics")
    require(p.groupby(keys).n_rows.nunique().eq(1).all(),"Row count mismatch")
    a = p.groupby(keys+["seed"],as_index=False).agg(
        **{k:(k,"mean") for k in cols},n_rows=("n_rows","first"),
        n_repeats=("repeat","nunique"))
    np.testing.assert_array_equal(a.n_repeats,np.where(a.route.str.endswith("shuffle"),10,1))
    b = a.groupby(keys,as_index=False).agg(
        **{k:(k,"mean") for k in cols},n_rows=("n_rows","first"),n_seeds=("seed","nunique"))
    require(b.n_seeds.eq(len(SEEDS)).all(),"Seed coverage")
    m = b.groupby(["dataset","model","route"],as_index=False).agg(
        **{k:(k,"mean") for k in cols},n_subjects=("subject","nunique"))
    keys = ["dataset","model","subject"]
    ref = b[b.route.eq("natural")][keys+METRICS]
    g = b[b.route.ne("natural")].merge(ref,on=keys,suffixes=("","_natural"),
                                      validate="many_to_one")
    require(len(g)==3*len(ref),"Paired route coverage")
    cols = ["MAE","RMSE","abs_bias","person_centered_RMSE"]
    for k in cols: g[k+"_gain"] = g[k]-g[k+"_natural"]
    gm = g.groupby(["dataset","model","route"],as_index=False)[[k+"_gain" for k in cols]].mean()
    return a,b,m,g,gm


def main():
    parser = argparse.ArgumentParser()
    for k in ("study","config","prov","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    a = parser.parse_args()
    require(not a.out.exists(),"Output must be fresh")
    inputs = {}
    h = verify_manifest(a.study,inputs)
    cfg = base.register(inputs,"config",a.config)
    require(sha256(cfg)==h["inputs"]["config"]["sha256"],"Config mismatch")
    prov = base.register(inputs,"provenance",a.prov)
    sources = dict(native_core=nc.__file__,mae_physics=mp.__file__,
        branch_fit=mp.branch_fit.__file__,physics_only=mp.physics_only.__file__,
        split_helpers=base.__file__,audit=__file__,
        ch5_core=nc.ch5_core.__file__,literature_grid=nc.literature_grid.__file__)
    for k,path in sources.items():
        p = base.register(inputs,"source/"+k,path)
        key = "core" if k=="native_core" else "source/"+k
        if key in h["inputs"]:
            require(sha256(p)==h["inputs"][key]["sha256"],f"Source mismatch: {k}")
    specs = json.loads(cfg.read_text())["datasets"]
    selected,saved = [read(a.study/f"{k}.csv") for k in ("selected_params","test_predictions")]
    require(set(specs)==set(selected.dataset)==set(saved.dataset),"Dataset coverage")
    require(set(selected.seed)==set(saved.seed)==set(SEEDS),"Seed coverage")
    require(saved.split.eq("test").all(),"Non-test predictions")
    require(not saved.duplicated(["dataset","model","seed","row_id"]).any(),"Duplicate rows")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        results = [run_dataset(n,c,cfg.parent,a.study,prov,selected,saved,inputs,h)
                   for n,c in sorted(specs.items())]
    p,u,q,b = [pd.concat(x,ignore_index=True) for x in zip(*results)]
    require(len(u)==len(selected) and u.n_rows.sum()==len(saved),"Replay coverage")
    x,z,m,g,gm = aggregate(p)
    tables = dict(person_seed_repeat_metrics=p,person_seed_metrics=x,
        seed_averaged_person_metrics=z,macro_metrics=m,paired_person_route_gains=g,
        macro_route_gains=gm,replay_audit=u,permutation_audit=q,grouping_audit=b)
    a.out.mkdir(parents=True)
    for k,t in tables.items():
        t.to_csv(a.out/f"{k}.csv",index=False,float_format="%.17g")
    for k,e in inputs.items():
        require(sha256(e["path"])==e["sha256"],f"Changed input: {k}")
    write_json(a.out/"summary.json",dict(status="pass",round="round3",
        seeds=list(SEEDS),models=list(MODES),routes=list(ROUTES),n_parameters=339,
        n_models_replayed=len(u),n_refits=0,n_rows_dropped=0,
        shuffle_seed=SHUFFLE_SEED,n_shuffles_per_route=N_SHUFFLES,
        shared_permutations_across_models_and_seeds=True,
        ppg_shuffle="joint_five_feature_vector_including_R",
        force_shuffle="scalar_contact_force",cf_scope="person_group_only",
        wf_scope="recording_file",singleton_groups_retained=True,fixed_points_allowed=True,
        saved_predictions_verified=True,input_hashes_verified=True,state_unchanged=True,
        shuffled_rows_saved=False,aggregation="repeat_mean_then_seed_mean_then_person_mean",
        gain_definition="perturbed_minus_natural_error",
        diagnostic_only=True,causal_effect_identified=False,
        table_counts={k:len(v) for k,v in tables.items()}))
    write_json(a.out/"hashes.json",dict(inputs=inputs,outputs={
        f.name:sha256(f) for f in sorted(a.out.iterdir()) if f.is_file()}))
    print(gm.round(6).to_string(index=False))


if __name__=="__main__":
    main()

# Usage:
# python audit_mae_routes.py --study force_study/round3 \
#   --config config_mae.json --prov wf_provenance.csv --out mae_route_audit
#
# CF=9 and WF=27 subjects:
#   216 checkpoint replays.
#   720 unique permutation plans.
#   4752 person-seed-repeat metric records.
#   864 person-seed-route metric records.
#   288 seed-averaged person-route metric records.
#
# Each checkpoint receives 22 route evaluations.
# Identical permutations are shared across both modes and all three seeds.
# PPG shuffling moves all five optical features jointly, including R.
# Round3 uses scalar mean force, unlike Round2's paired mean/SD input.
# Labels, target rows and recording membership remain unchanged.
# All rows retained; shuffled predictions are not saved.
# Positive gain means perturbation worsens prediction error.
# Assumes the previously supplied Round3 checkpoint and manifest schemas.
# Trainer paths and current sources are hashed; original trainer identity
# is independently verified only if registered in the upstream manifest.
# Permutations do not preserve temporal order or identify causal effects.
# Not execution-tested.
