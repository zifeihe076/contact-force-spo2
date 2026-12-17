# summarize_mae.py
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from extract_r import require, evidence, sha256, write_json

SEEDS = (2026,2027,2028)
MODES = ("full","no_force")
BETAS = (0.1,0.5)
REGS = (0.,0.1)
EPOCHS = {"cf":240,"wf":150}
ATOL = 1e-5
KEYS = ["dataset","model","seed","Fold","test_subject"]


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def verify_manifest(study,inputs):
    path = study/"hashes.json"
    inputs["study/manifest"] = evidence(path)
    h = json.loads(path.read_text())
    required = {"summary.json","selected_params.csv","test_predictions.csv",
                "training_person_metrics.csv","tuning_results.csv",
                "subject_metrics.csv","macro_metrics.csv"}
    require(required<=set(h["outputs"]),"Missing registered outputs")
    for k,digest in h["outputs"].items():
        p = (study/k).resolve()
        require(p.is_relative_to(study.resolve()),"Escaping output path")
        require(sha256(p)==digest,f"Changed output: {k}")
        inputs["study/output/"+k] = evidence(p)
    for k,ev in h["inputs"].items():
        require(sha256(ev["path"])==ev["sha256"],f"Changed input: {k}")
        inputs["study/input/"+k] = evidence(Path(ev["path"]))
    require(json.loads((study/"summary.json").read_text())["status"]=="pass",
            "Upstream study failed")
    return h


def verify_selected(s,t,manifest):
    require(not s.duplicated(KEYS).any(),"Duplicate selected parameters")
    require(set(s.seed)==set(SEEDS),"Seed coverage")
    require(s.n_parameters.eq(339).all(),"Parameter count")
    require(s.tuning_seed.eq(2026).all(),"Tuning seed")
    require(s.retuned.eq(False).all(),"Unexpected retuning")
    require(s.smooth_l1_beta.isin(BETAS).all(),"Unexpected beta")
    require(s.force_reg.isin(REGS).all(),"Unexpected force_reg")
    require(set(t.seed)=={2026},"Unexpected tuning seed")
    keys = ["dataset","model","Fold","test_subject"]
    for ident,g in s.groupby(keys):
        require(set(g.seed)==set(SEEDS),"Refit seed coverage")
        cols = ["grid_index","smooth_l1_beta","force_reg","refit_epochs"]
        require(g[cols].nunique().eq(1).all(),"Selection changed across seeds")
        name = ident[0]
        e = g.refit_epochs.iloc[0]
        require(int(e)==e and 0<=e<=EPOCHS[name],"Epoch budget")
        require(g.optimizer_steps.eq(min(e,30)+2*max(0,e-30)).all(),"Step budget")
        q = t
        for k,v in zip(keys,ident): q = q[q[k].eq(v)]
        require(len(q)==4 and q.grid_index.is_unique,"Grid coverage")
        require(set(zip(q.smooth_l1_beta,q.force_reg))==
                {(b,r) for b in BETAS for r in REGS},"Grid mismatch")
        best = q.sort_values(["val_MAE","grid_index"]).iloc[0]
        for k in cols:
            require(g[k].iloc[0]==best[k],f"Selection mismatch: {k}")
    for row in s.itertuples():
        require(manifest["outputs"].get(row.model_path)==row.sha256,
                "Checkpoint manifest mismatch")


def summarize_selection(s):
    # Count each held-out person once, not once per refit seed.
    p = s[s.seed.eq(2026)].copy()
    keys = ["dataset","model"]
    require(not p.duplicated(keys+["test_subject"]).any(),"Duplicate persons")
    epochs = p.groupby(keys,as_index=False).agg(
        n_subjects=("test_subject","nunique"),
        epoch_mean=("refit_epochs","mean"),
        epoch_median=("refit_epochs","median"),
        epoch_min=("refit_epochs","min"),
        epoch_max=("refit_epochs","max"),
        epoch_q25=("refit_epochs",lambda x:x.quantile(.25)),
        epoch_q75=("refit_epochs",lambda x:x.quantile(.75)),
        mean_optimizer_steps=("optimizer_steps","mean"),
        n_epoch_zero=("refit_epochs",lambda x:int((x==0).sum())))
    choices = p.groupby(keys+["smooth_l1_beta","force_reg"]).size().rename("n_selected")
    index = pd.MultiIndex.from_tuples(
        [(d,m,b,r) for d,m in p[keys].drop_duplicates().itertuples(index=False,name=None)
         for b in BETAS for r in REGS],
        names=keys+["smooth_l1_beta","force_reg"])
    choices = choices.reindex(index,fill_value=0).reset_index()
    choices["selection_fraction"] = choices.n_selected/choices.groupby(keys).n_selected.transform("sum")
    return p,epochs,choices


def verify_rows(r,s):
    cols = KEYS+["subject","row_id","y_true","y_hat","neutral_y_hat","R",
                 "r_corr","neutral_r_corr","force","delta","spo2_phys"]
    require(set(cols)<=set(r),"Missing prediction columns")
    require(not r[cols].isna().any().any(),"Missing predictions")
    require(np.isfinite(r[["y_true","y_hat","neutral_y_hat","R",
                          "r_corr","neutral_r_corr","force"]]).all().all(),"Nonfinite rows")
    require(r.split.eq("test").all(),"Non-test predictions")
    require(r.subject.eq(r.test_subject).all(),"Held-out subject mismatch")
    require(not r.duplicated(["dataset","model","seed","row_id"]).any(),"Duplicate rows")
    np.testing.assert_array_equal(r.delta,0.)
    np.testing.assert_array_equal(r.y_hat,r.spo2_phys)
    require(set(map(tuple,r[KEYS].drop_duplicates().to_numpy()))==
            set(map(tuple,s[KEYS].to_numpy())),"Selected/test fold mismatch")
    for name,g in r.groupby("dataset"):
        require(set(g.model)==set(MODES),"Model coverage")
        cols = ["row_id","subject","y_true","R","force"]
        ref = g[g.model.eq("full")&g.seed.eq(2026)][cols]
        ref = ref.sort_values("row_id").reset_index(drop=True)
        for (mode,seed),x in g.groupby(["model","seed"]):
            x = x[cols].sort_values("row_id").reset_index(drop=True)
            pd.testing.assert_frame_equal(x,ref,check_dtype=False,check_exact=True)
        require(set(g.seed)==set(SEEDS),"Prediction seed coverage")
    q = r[r.model.eq("no_force")]
    np.testing.assert_allclose(q.y_hat,q.neutral_y_hat,atol=ATOL,rtol=0)
    np.testing.assert_allclose(q.r_corr,q.neutral_r_corr,atol=ATOL,rtol=0)


def mae_gaps(r,tr):
    keys = KEYS+["condition"]
    require(tr.split.eq("train").all(),"Invalid training summaries")
    require(tr.subject.ne(tr.test_subject).all(),"Training leakage")
    require(not tr.duplicated(keys+["subject"]).any(),"Duplicate training persons")
    require(np.isfinite(tr.MAE).all() and tr.MAE.ge(0).all(),"Invalid training MAE")
    records = []
    for ident,g in r.groupby(KEYS):
        for condition,col in (("natural","y_hat"),("neutral","neutral_y_hat")):
            records.append(dict(zip(KEYS,ident),condition=condition,
                test_MAE=float(np.mean(abs(g[col]-g.y_true))),n_test_rows=len(g)))
    te = pd.DataFrame(records)
    for ident,g in tr.groupby(keys):
        name,mode,seed,fold,held,condition = ident
        expected = set(r.loc[r.dataset.eq(name),"subject"])-{held}
        require(set(g.subject)==expected,"Training person coverage")
    train = tr.groupby(keys,as_index=False).agg(
        train_MAE=("MAE","mean"),n_train_subjects=("subject","nunique"),
        n_train_rows=("n_rows","sum"))
    p = te.merge(train,on=keys,validate="one_to_one")
    require(len(p)==len(te)==len(train),"Train/test coverage")
    p["MAE_gap"] = p.test_MAE-p.train_MAE
    cols = ["train_MAE","test_MAE","MAE_gap"]
    a = p.groupby(["dataset","model","test_subject","condition"],as_index=False).agg(
        **{k:(k,"mean") for k in cols},n_seeds=("seed","nunique"))
    require(a.n_seeds.eq(3).all(),"Gap seed coverage")
    m = a.groupby(["dataset","model","condition"],as_index=False).agg(
        **{k:(k,"mean") for k in cols},n_subjects=("test_subject","nunique"))
    return p,a,m


def correlation(x,y,method):
    x,y = np.asarray(x,float),np.asarray(y,float)
    require(len(x)==len(y),"Correlation shape")
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:
        return np.nan
    return float(method(x,y)[0])


def tracking_metrics(g,condition):
    y = g.y_true.to_numpy(dtype=float)
    p = g["y_hat" if condition=="natural" else "neutral_y_hat"].to_numpy(dtype=float)
    R = g.R.to_numpy(dtype=float)
    Rc = g["r_corr" if condition=="natural" else "neutral_r_corr"].to_numpy(dtype=float)
    ys,ps = float(y.std(ddof=0)),float(p.std(ddof=0))
    return dict(
        raw_R_label_Pearson=correlation(R,y,pearsonr),
        raw_R_label_Spearman=correlation(R,y,spearmanr),
        corrected_R_label_Pearson=correlation(Rc,y,pearsonr),
        corrected_R_label_Spearman=correlation(Rc,y,spearmanr),
        prediction_label_Pearson=correlation(p,y,pearsonr),
        prediction_label_Spearman=correlation(p,y,spearmanr),
        label_SD=ys,prediction_SD=ps,
        label_variance=ys**2,prediction_variance=ps**2,
        amplitude_ratio=ps/ys if ys>0 else np.nan,
        label_range=float(np.ptp(y)),prediction_range=float(np.ptp(p)),
        constant_label=bool(np.ptp(y)==0),
        constant_prediction=bool(np.ptp(p)==0))


def tracking(r):
    records = []
    keys = ["dataset","model","seed","subject"]
    for ident,g in r.groupby(keys,sort=True):
        for condition in ("natural","neutral"):
            records.append(dict(zip(keys,ident),condition=condition,n_rows=len(g),
                                **tracking_metrics(g,condition)))
    p = pd.DataFrame(records)
    cols = [k for k in p if k not in keys+["condition","n_rows"]]
    keys = ["dataset","model","subject","condition"]
    a = p.groupby(keys,as_index=False).agg(
        **{k:(k,"mean") for k in cols},n_seeds=("seed","nunique"),
        n_rows=("n_rows","first"))
    require(a.n_seeds.eq(3).all(),"Tracking seed coverage")
    for k in cols:
        if p[k].isna().any() or "Pearson" in k or "Spearman" in k or k=="amplitude_ratio":
            count = p.groupby(keys)[k].count().rename(k+"_valid_seeds").reset_index()
            a = a.merge(count,on=keys,validate="one_to_one")
    m = a.groupby(["dataset","model","condition"],as_index=False).agg(
        **{k:(k,"mean") for k in cols},n_subjects=("subject","nunique"))
    for k in cols:
        if k+"_valid_seeds" in a:
            count = a.groupby(["dataset","model","condition"])[k].count()
            m = m.merge(count.rename(k+"_valid_subjects").reset_index(),
                        on=["dataset","model","condition"],validate="one_to_one")
    m["balanced_label_RMS_SD"] = np.sqrt(m.label_variance)
    m["balanced_prediction_RMS_SD"] = np.sqrt(m.prediction_variance)
    m["balanced_RMS_amplitude_ratio"] = (
        m.balanced_prediction_RMS_SD/m.balanced_label_RMS_SD.replace(0,np.nan))
    return p,a,m


def verify_metric_parity(gaps,study):
    p = read(study/"subject_metrics.csv")
    require(p.split.eq("test").all(),"Unexpected subject metric split")
    keys = KEYS+["condition"]
    q = gaps.merge(p[keys+["MAE"]],on=keys,validate="one_to_one")
    require(len(q)==len(gaps)==len(p),"Subject metric coverage")
    np.testing.assert_allclose(q.test_MAE,q.MAE,atol=ATOL,rtol=0)


def main():
    parser = argparse.ArgumentParser()
    for k in ("study","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    a = parser.parse_args()
    require(not a.out.exists(),"Output must be fresh")
    inputs = {"source/summarize_mae":evidence(Path(__file__).resolve())}
    h = verify_manifest(a.study,inputs)
    s,t,r,tr = [read(a.study/f"{k}.csv") for k in (
        "selected_params","tuning_results","test_predictions","training_person_metrics")]
    verify_selected(s,t,h)
    verify_rows(r,s)
    sp,ep,ch = summarize_selection(s)
    gp,ga,gm = mae_gaps(r,tr)
    verify_metric_parity(gp,a.study)
    tp,ta,tm = tracking(r)
    tables = dict(selected_person_parameters=sp,epoch_summary=ep,
        hyperparameter_choices=ch,person_seed_MAE_gaps=gp,
        seed_averaged_person_MAE_gaps=ga,macro_MAE_gaps=gm,
        person_seed_tracking=tp,seed_averaged_person_tracking=ta,
        macro_tracking=tm)
    a.out.mkdir(parents=True)
    for k,v in tables.items():
        v.to_csv(a.out/f"{k}.csv",index=False,float_format="%.17g")
    for k,ev in inputs.items():
        require(sha256(ev["path"])==ev["sha256"],f"Changed input: {k}")
    write_json(a.out/"summary.json",dict(status="pass",round="round3",
        seeds=list(SEEDS),models=list(MODES),n_parameters=339,
        n_selected_person_models=len(sp),n_checkpoints=len(s),
        n_rows_dropped=0,input_hashes_verified=True,selection_verified=True,
        subject_metric_parity_verified=True,selection_counts_once_per_person=True,
        aggregation="person_seed_metrics_then_seed_mean_then_equal_person_mean",
        training_MAE="equal_training_person_mean_within_outer_fold",
        gap_definition="test_MAE_minus_train_MAE",
        training_metrics_in_sample=True,correlations_within_person=True,
        correlation_aggregation="arithmetic_mean_of_valid_correlations",
        undefined_correlations="NaN_with_valid_counts",
        amplitude_SD_ddof=0,amplitude_ratio="prediction_SD_over_label_SD",
        zero_label_SD_ratio="NaN",prediction_ensemble_used=False,
        tracking_diagnostic_only=True,causal_effect_identified=False,
        table_counts={k:len(v) for k,v in tables.items()}))
    write_json(a.out/"hashes.json",dict(inputs=inputs,outputs={
        f.name:sha256(f) for f in sorted(a.out.iterdir()) if f.is_file()}))
    for name,table in (("Epochs",ep),("Hyperparameters",ch),
                       ("MAE gaps",gm),("Tracking",tm)):
        print(f"\n{name}\n{table.round(6).to_string(index=False)}")


if __name__=="__main__":
    main()

# Usage:
# python summarize_mae.py --study force_study/round3 --out mae_summary
#
# Expected CF=9 and WF=27 subject coverage:
#   216 selected checkpoints
#    72 unique person-model hyperparameter selections
#     4 epoch summary records
#    16 hyperparameter choice records, including zero-frequency choices
#   432 person-seed-condition MAE gap records
#   144 seed-averaged person-condition MAE gap records
#   432 person-seed-condition tracking records
#   144 seed-averaged person-condition tracking records
#     8 macro MAE gap and 8 macro tracking records
#
# Positive MAE gap indicates worse held-out performance.
# Training MAE is balanced across training persons within each outer fold.
# Hyperparameter frequencies count each held-out person only once.
# Correlations are calculated within persons, not across pooled subjects.
# Raw R, corrected Rc and predictions are separately correlated with labels.
# Constant signals produce undefined correlations, not artificial zeros.
# Amplitude ratio below 1 indicates reduced prediction variability.
# Both mean individual SD ratios and balanced RMS SD ratios are reported.
# Natural and force-neutral conditions remain separate.
# No prediction averaging, retraining or test-label calibration.
# Training correlations/amplitudes cannot be recovered from MAE summaries.
# Hash checks verify checkpoint integrity, not independent model replay.
# Assumes the previously supplied Round3 output and manifest schemas.
# Not execution-tested.
