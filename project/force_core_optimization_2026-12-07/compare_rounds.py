# compare_rounds.py
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from extract_r import require, evidence, sha256, write_json

SEED = 2026
CONTROL_SEEDS = (2026, 2027, 2028)
N_BOOT = 10000
METRICS = ["MAE","RMSE","bias","abs_bias","MSE","person_centered_RMSE"]
BOOT_METRICS = ["MAE","RMSE","abs_bias","person_centered_RMSE"]
MODELS = dict(round1=("no_force","additive","interaction","staged"),
              round2=("no_force","force_mean","force_dynamics","staged"))
COLORS = dict(MAE="#4477AA",RMSE="#EE7733",bias="#228833",
              abs_bias="#AA3377",person_centered_RMSE="#66CCEE")
KEYS = ["dataset","source","model","model_id","subject"]


def verify_manifest(path,source,inputs):
    root = path.parent.resolve()
    manifest = root/"hashes.json"
    h = json.loads(manifest.read_text())
    inputs[source+"/manifest"] = evidence(manifest)
    require(path.name in h["outputs"],"Unregistered predictions")
    for name,digest in h["outputs"].items():
        f = (root/name).resolve()
        require(f.is_relative_to(root),"Escaping output path")
        require(sha256(f)==digest,f"Changed output: {f}")
        inputs[f"{source}/outputs/{name}"] = evidence(f)
    for name,ev in h["inputs"].items():
        require(sha256(ev["path"])==ev["sha256"],f"Changed input: {name}")
        inputs[f"{source}/inputs/{name}"] = evidence(Path(ev["path"]))
    require(json.loads((root/"summary.json").read_text())["status"]=="pass",
            f"Failed upstream stage: {source}")


def load_all(root,controls,inputs):
    paths = dict(round1=root/"round1"/"test_predictions.csv",
                 round2=root/"round2"/"test_predictions.csv",
                 control=controls/"normalized"/"normalized_rows.csv")
    frames = []
    for source,path in paths.items():
        verify_manifest(path,source,inputs)
        d = pd.read_csv(path,float_precision="round_trip")
        cols = ["dataset","model","seed","subject","row_id","y_true","y_hat"]
        require(set(cols)<=set(d),f"Missing columns: {source}")
        require(len(d)>0 and not d[cols].isna().any().any(),"Missing values")
        require(np.isfinite(d[["y_true","y_hat"]]).all().all(),"Nonfinite predictions")
        require(not d.duplicated(["dataset","model","seed","row_id"]).any(),"Duplicates")
        if "split" in d: require(d.split.eq("test").all(),"Non-test rows")
        if source!="control":
            require("neutral_y_hat" in d,"Missing neutral predictions")
            require(np.isfinite(d.neutral_y_hat).all(),"Nonfinite neutral predictions")
        d["source"],d["model_id"] = source,source+"/"+d.model.astype(str)
        frames.append(d)
    d = pd.concat(frames,ignore_index=True,sort=False)
    for source,g in d.groupby("source"):
        require(set(g.dataset)==set(d.dataset),"Dataset coverage")
    for dataset,g in d.groupby("dataset"):
        for source,models in MODELS.items():
            require(set(g.loc[g.source.eq(source),"model"])==set(models),"Model coverage")
        cols = ["row_id","subject","y_true"]
        ref = g[g.model_id.eq("round1/no_force")][cols].sort_values("row_id").reset_index(drop=True)
        require(not ref.row_id.duplicated().any(),"Duplicate reference IDs")
        for (source,model),h in g.groupby(["source","model"]):
            require(set(h.seed)==set(CONTROL_SEEDS if source=="control" else [SEED]),"Seeds")
            for _,x in h.groupby("seed"):
                x = x[cols].sort_values("row_id").reset_index(drop=True)
                pd.testing.assert_frame_equal(x,ref,check_dtype=False,check_exact=True)
    return d


def error_metrics(e):
    e = np.asarray(e,dtype=float)
    b,mse = float(e.mean()),float(np.mean(e**2))
    c = float(np.sqrt(np.mean((e-b)**2)))
    np.testing.assert_allclose(mse,b*b+c*c,atol=1e-10,rtol=1e-10)
    return dict(MAE=float(abs(e).mean()),RMSE=np.sqrt(mse),MSE=mse,
                bias=b,abs_bias=abs(b),person_centered_RMSE=c)


def person_metrics(d):
    rows = []
    for ident,g in d.groupby(KEYS+["seed"],sort=True):
        meta = dict(zip(KEYS+["seed"],ident),n_rows=len(g))
        rows.append(dict(meta,condition="natural",**error_metrics(g.y_hat-g.y_true)))
        if meta["source"]!="control":
            rows.append(dict(meta,condition="neutral",
                             **error_metrics(g.neutral_y_hat-g.y_true)))
    return pd.DataFrame(rows)


def aggregate(p):
    keys = KEYS+["condition"]
    require(p.groupby(keys).n_rows.nunique().eq(1).all(),"Seed row mismatch")
    a = p.groupby(keys,as_index=False).agg(
        **{k:(k,"mean") for k in METRICS},
        n_rows=("n_rows","first"),n_seeds=("seed","nunique"))
    np.testing.assert_array_equal(a.n_seeds,np.where(a.source.eq("control"),3,1))
    m = a.groupby(["dataset","source","model","model_id","condition"],as_index=False).agg(
        **{k:(k,"mean") for k in METRICS},
        n_subjects=("subject","nunique"),n_rows=("n_rows","sum"))
    m["sqrt_macro_MSE"] = np.sqrt(m.MSE)
    return a,m


def comparison_pairs(g):
    natural = sorted(g.loc[g.condition.eq("natural"),"model_id"].unique())
    pairs = [("all_models",b,"natural",c,"natural")
             for i,b in enumerate(natural) for c in natural[i+1:]]
    for model in natural:
        if not model.startswith("control/"):
            pairs.append(("force_neutral",model,"neutral",model,"natural"))
    return pairs


def bootstrap(a):
    rng = np.random.default_rng(SEED)
    intervals,gains = [],[]
    for dataset,g in a.groupby("dataset",sort=True):
        subjects = np.sort(g.subject.unique())
        n = len(subjects)
        require(n>=2,"Insufficient bootstrap subjects")
        draws = rng.integers(0,n,size=(N_BOOT,n))
        lookup = {(m,c):h.set_index("subject").loc[subjects]
                  for (m,c),h in g.groupby(["model_id","condition"])}
        for family,b,bc,c,cc in comparison_pairs(g):
            for metric in BOOT_METRICS:
                x,y = lookup[b,bc][metric].to_numpy(),lookup[c,cc][metric].to_numpy()
                gain = x-y
                lo,hi = np.quantile(gain[draws].mean(axis=1),[.025,.975])
                ident = dict(dataset=dataset,family=family,baseline=b,candidate=c,
                             baseline_condition=bc,candidate_condition=cc,metric=metric)
                intervals.append(dict(ident,n_subjects=n,mean_gain=float(gain.mean()),
                    median_gain=float(np.median(gain)),ci_low=float(lo),ci_high=float(hi),
                    n_improved=int((gain>0).sum()),n_worsened=int((gain<0).sum()),
                    n_tied=int((gain==0).sum()),n_boot=N_BOOT,confidence=.95,
                    ci_excludes_zero=bool(lo>0 or hi<0)))
                gains.extend(dict(ident,subject=int(s),baseline_value=float(u),
                    candidate_value=float(v),gain=float(z))
                    for s,u,v,z in zip(subjects,x,y,gain))
    return pd.DataFrame(intervals),pd.DataFrame(gains)


def model_order(g):
    ids = set(g.model_id)
    order = [s+"/"+m for s,models in MODELS.items() for m in models]
    order += sorted(m for m in ids if m.startswith("control/"))
    return [m for m in order if m in ids]


def label(m):
    s,k = m.split("/",1)
    return {"round1":"R1","round2":"R2","control":"Control"}[s]+": "+k.replace("_"," ")


def save_fig(fig,out,name):
    fig.savefig(out/f"{name}.png",dpi=300,bbox_inches="tight")
    fig.savefig(out/f"{name}.pdf",bbox_inches="tight")
    plt.close(fig)


def plot_overview(m,out):
    d = m[m.condition.eq("natural")]
    datasets = sorted(d.dataset.unique())
    metrics = ["MAE","RMSE","bias","person_centered_RMSE"]
    height = max(len(model_order(g)) for _,g in d.groupby("dataset"))
    fig,axes = plt.subplots(len(datasets),4,figsize=(17,max(5,height*.35)*len(datasets)),
                           squeeze=False,sharey=False)
    for i,dataset in enumerate(datasets):
        g = d[d.dataset.eq(dataset)]
        g = g.set_index("model_id").loc[model_order(g)].reset_index()
        y = np.arange(len(g))
        for j,metric in enumerate(metrics):
            ax = axes[i,j]
            ax.barh(y,g[metric],color=COLORS[metric],height=.72)
            ax.set_yticks(y,[label(x) for x in g.model_id] if j==0 else [""]*len(y))
            ax.invert_yaxis()
            ax.axvline(0,color="black",lw=.7)
            ax.grid(axis="x",alpha=.2)
            ax.set_axisbelow(True)
            ax.set_title(dataset.upper()+" | "+metric.replace("person_centered_","Centered "))
            ax.set_xlabel("Percentage points")
    fig.tight_layout()
    save_fig(fig,out,"overview_metrics")


def plot_neutral(intervals,out):
    d = intervals[intervals.family.eq("force_neutral")]
    datasets = sorted(d.dataset.unique())
    fig,axes = plt.subplots(len(datasets),4,figsize=(17,4.5*len(datasets)),squeeze=False)
    for i,dataset in enumerate(datasets):
        g = d[d.dataset.eq(dataset)]
        order = [s+"/"+m for s,models in MODELS.items() for m in models]
        for j,metric in enumerate(BOOT_METRICS):
            ax = axes[i,j]
            h = g[g.metric.eq(metric)].set_index("candidate").loc[order]
            y = np.arange(len(h))
            ax.hlines(y,h.ci_low,h.ci_high,color=COLORS[metric],lw=2)
            ax.scatter(h.mean_gain,y,color=COLORS[metric],s=28,zorder=3)
            ax.set_yticks(y,[label(x) for x in order] if j==0 else [""]*len(y))
            ax.invert_yaxis()
            ax.axvline(0,color="black",ls="--",lw=.8)
            ax.grid(axis="x",alpha=.2)
            ax.set_title(dataset.upper()+" | "+metric.replace("person_centered_","Centered "))
            ax.set_xlabel("Neutral − natural (pp)")
    fig.suptitle("Explicit force gains: paired-person 95% bootstrap intervals")
    fig.tight_layout()
    save_fig(fig,out,"overview_force_neutral_gains")


def main():
    parser = argparse.ArgumentParser()
    for k in ("root","controls","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    args = parser.parse_args()
    require(not args.out.exists(),"Output directory must be fresh")
    inputs = {"source":evidence(Path(__file__).resolve())}
    d = load_all(args.root,args.controls,inputs)
    p = person_metrics(d)
    a,m = aggregate(p)
    ci,gains = bootstrap(a)
    tables = dict(person_seed_metrics=p,seed_averaged_person_metrics=a,macro_metrics=m,
        paired_bootstrap=ci,paired_subject_gains=gains,
        force_neutral_gains=ci[ci.family.eq("force_neutral")],
        force_neutral_subject_gains=gains[gains.family.eq("force_neutral")])
    args.out.mkdir(parents=True)
    figures = args.out/"figures"
    figures.mkdir()
    for name,t in tables.items():
        t.to_csv(args.out/f"{name}.csv",index=False,float_format="%.17g")
    plot_overview(m,figures)
    plot_neutral(ci,figures)
    for k,ev in inputs.items():
        require(sha256(ev["path"])==ev["sha256"],f"Changed input: {k}")
    write_json(args.out/"summary.json",dict(status="pass",n_rows=len(d),
        datasets=sorted(d.dataset.unique()),models=sorted(d.model_id.unique()),
        round_seeds=[SEED],control_seeds=list(CONTROL_SEEDS),n_rows_dropped=0,
        aggregation="person_seed_metrics_then_seed_mean_then_equal_person_mean",
        bootstrap_unit="paired_person",bootstrap_repeats=N_BOOT,bootstrap_seed=SEED,
        confidence=.95,bootstrap_method="percentile",shared_draws_within_dataset=True,
        gain_definition="baseline_minus_candidate",neutral_gain="neutral_minus_natural",
        multiple_comparison_adjustment=False,exact_row_subject_label_parity=True,
        predictions_averaged_across_seeds=False,centered_RMSE_diagnostic_only=True,
        neutral_predictions_diagnostic_only=True,cross_round_single_factor_isolation=False,
        n_figures=2,table_counts={k:len(v) for k,v in tables.items()}))
    write_json(args.out/"hashes.json",dict(inputs=inputs,outputs={
        str(f.relative_to(args.out)):sha256(f) for f in sorted(args.out.rglob("*")) if f.is_file()}))
    print(m[m.condition.eq("natural")].round(6).to_string(index=False))


if __name__=="__main__":
    main()

# Usage: python compare_rounds.py --root force_study --controls bias_study --out comparison
# All models retained; all unordered natural-model pairs compared.
# Control metrics averaged per person across seeds, never prediction ensembles.
# Positive neutral-minus-natural gain favors explicit force input.
# Neutral gains hold optical features fixed and are not causal effects.
# Signed bias is descriptive; absolute bias enters bootstrap comparisons.
# Two overview figures, each saved as PNG (300 dpi) and PDF.
# Metric colors remain identical across models, datasets and figures.
# Bootstrap intervals are marginal, not multiplicity-adjusted.
# Missing SD cannot establish measured force-dynamics benefits.
# Assumes existing upstream manifests and identical evaluation labels.
# Not execution-tested.

