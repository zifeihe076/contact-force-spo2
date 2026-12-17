# Copied from Chrome web ChatGPT, 2026-12-14.
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
MODELS=('full','no_force')
SEEDS=(2026,2027,2028)
N_ROWS,N_SUBJECTS=1620,9
COLORS={'full':'#4477AA','no_force':'#EE7733'}
LABELS={'full':'Full','no_force':'No-force'}
KEYS=['seed','subject','row_id']
def require(condition,message):
    if not condition: raise ValueError(message)
def load_predictions(path):
    d=pd.read_csv(path,float_precision='round_trip')
    cols=['model']+KEYS+['force','y_true','y_hat']
    require(set(cols)<=set(d.columns),'Missing prediction columns')
    require(d[cols].notna().all().all(),'Missing values')
    require(set(d['model'])==set(MODELS),'Incorrect models')
    require(set(d['seed'])==set(SEEDS),'Incorrect seeds')
    require(not d.duplicated(['model']+KEYS).any(),'Duplicate keys')
    require(np.isfinite(d[['force','y_true','y_hat']]).all().all(),'Nonfinite values')
    require(len(d)==N_ROWS*len(MODELS)*len(SEEDS),'Incorrect total row count')
    d=d.copy()
    d['error']=d['y_hat']-d['y_true']
    d['abs_error']=d['error'].abs()
    d['sq_error']=d['error']**2
    d['force_level']=d['force'].round(3)
    verify_coverage(d)
    return d
def verify_coverage(d):
    reference=None
    cols=['row_id','subject','force','y_true']
    for model in MODELS:
        for seed in SEEDS:
            g=d[d['model'].eq(model)&d['seed'].eq(seed)]
            g=g.sort_values('row_id').reset_index(drop=True)
            require(len(g)==N_ROWS,'Incorrect model-seed coverage')
            require(g['row_id'].is_unique,'Duplicate row IDs')
            require(g['subject'].nunique()==N_SUBJECTS,'Incorrect subject count')
            np.testing.assert_array_equal(g['row_id'],np.arange(N_ROWS))
            if reference is None: reference=g[cols].copy()
            else: pd.testing.assert_frame_equal(reference,g[cols],check_exact=True)
    require(np.isfinite(d[['error','sq_error']]).all().all(),'Nonfinite errors')
def person_metrics(d):
    keys=['model','seed','subject']
    seed=d.groupby(keys,as_index=False).agg(n_rows=('row_id','size'),MAE=('abs_error','mean'),MSE=('sq_error','mean'),bias=('error','mean'))
    seed['RMSE']=np.sqrt(seed['MSE'])
    g=seed.groupby(['model','subject'],sort=True)
    require(g['seed'].nunique().eq(len(SEEDS)).all(),'Missing person seeds')
    require(g['n_rows'].nunique().eq(1).all(),'Inconsistent person row counts')
    person=g[['MAE','RMSE','bias']].mean().reset_index()
    person['n_rows']=g['n_rows'].first().to_numpy()
    person['n_seeds']=g['seed'].nunique().to_numpy()
    require(len(seed)==54,'Incorrect person-seed count')
    require(len(person)==18,'Incorrect person count')
    return seed,person
def save_figure(fig,out,name):
    fig.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(out/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)
def style_axis(ax,axis='y'):
    ax.grid(axis=axis,alpha=.2);ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
def plot_person(person,out):
    subjects=sorted(person['subject'].unique());x=np.arange(len(subjects));width=.36
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    ymax=1.18*max(person[['MAE','RMSE']].to_numpy().max(),.1)
    for ax,metric in zip(axes,('MAE','RMSE')):
        for i,model in enumerate(MODELS):
            g=person[person['model'].eq(model)].set_index('subject')
            values=g.loc[subjects,metric]
            ax.bar(x+(i-.5)*width,values,width,color=COLORS[model],label=LABELS[model])
        ax.set_xticks(x);ax.set_xticklabels(subjects);ax.set_xlabel('Subject')
        ax.set_ylabel('SpO2 error (percentage points)');ax.set_title(f'Per-subject {metric}')
        ax.set_ylim(0.,ymax);style_axis(ax);ax.legend(frameon=False)
    fig.suptitle('CF: Subject-level Prediction Errors');fig.tight_layout()
    save_figure(fig,out,'cf_person_errors')
def weighted_cdf(d):
    d=d.copy()
    counts=d.groupby(['model','seed','subject'])['row_id'].transform('size')
    d['weight']=1./(N_SUBJECTS*len(SEEDS)*counts)
    mass=d.groupby(['model','seed','subject'])['weight'].sum()
    np.testing.assert_allclose(mass,1./(N_SUBJECTS*len(SEEDS)),atol=1e-12,rtol=0.)
    rows=[]
    for model in MODELS:
        g=d[d['model'].eq(model)]
        np.testing.assert_allclose(g['weight'].sum(),1.,atol=1e-12,rtol=0.)
        cdf=g.groupby('abs_error',as_index=False)['weight'].sum().sort_values('abs_error')
        cdf['CDF']=cdf['weight'].cumsum();cdf['model']=model
        cdf['CDF']=cdf['CDF']/cdf['CDF'].iloc[-1]
        require(cdf['CDF'].is_monotonic_increasing,'Invalid CDF');rows.append(cdf)
    return pd.concat(rows,ignore_index=True)
def plot_cdf(cdf,out):
    fig,ax=plt.subplots(figsize=(7.5,5.5))
    for model in MODELS:
        g=cdf[cdf['model'].eq(model)]
        x=np.r_[0.,g['abs_error'].to_numpy()];y=np.r_[0.,g['CDF'].to_numpy()]
        ax.step(x,y,where='post',linewidth=2.,color=COLORS[model],label=LABELS[model])
    ax.set_xlabel('Absolute SpO2 error (percentage points)');ax.set_ylabel('Cumulative probability')
    ax.set_title('CF: Equal-subject and Equal-seed Error CDF');ax.set_ylim(0.,1.02);ax.set_xlim(left=0.)
    ax.legend(frameon=False,loc='lower right');style_axis(ax,axis='both');fig.tight_layout()
    save_figure(fig,out,'cf_error_cdf')
def force_metrics(d):
    keys=['model','seed','subject','force_level']
    seed=d.groupby(keys,as_index=False).agg(n_rows=('row_id','size'),MAE=('abs_error','mean'),bias=('error','mean'))
    require(seed['n_rows'].sum()==len(d),'Lost force rows')
    g=seed.groupby(['model','subject','force_level'],sort=True)
    require(g['seed'].nunique().eq(len(SEEDS)).all(),'Missing force-level seeds')
    require(g['n_rows'].nunique().eq(1).all(),'Inconsistent force-level counts')
    person=g[['MAE','bias']].mean().reset_index()
    person['n_rows']=g['n_rows'].first().to_numpy();person['n_seeds']=g['seed'].nunique().to_numpy()
    return seed,person,macro_force_metrics(person)
def macro_force_metrics(person):
    macro=person.groupby(['model','force_level'],as_index=False).agg(MAE=('MAE','mean'),bias=('bias','mean'),n_subjects=('subject','nunique'),n_rows=('n_rows','sum'))
    a=macro[macro['model'].eq('full')];b=macro[macro['model'].eq('no_force')]
    cols=['force_level','n_subjects','n_rows']
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True),b[cols].reset_index(drop=True))
    require(a['n_rows'].sum()==N_ROWS,'Lost Full force rows');require(b['n_rows'].sum()==N_ROWS,'Lost No-force rows')
    return macro
def plot_force(macro,out):
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,metric in zip(axes,('MAE','bias')):
        for model in MODELS:
            g=macro[macro['model'].eq(model)].sort_values('force_level')
            ax.plot(g['force_level'],g[metric],marker='o',markersize=4,linewidth=1.8,color=COLORS[model],label=LABELS[model])
        ax.set_xlabel('Contact force (N)');ax.set_ylabel('SpO2 error (percentage points)')
        ax.set_title('MAE by Contact Force' if metric=='MAE' else 'Signed Bias by Contact Force')
        if metric=='bias': ax.axhline(0.,color='black',linestyle='--',linewidth=1.)
        else: ax.set_ylim(bottom=0.)
        style_axis(ax);ax.legend(frameon=False)
    fig.suptitle('CF: Force-dependent Prediction Errors');fig.tight_layout();save_figure(fig,out,'cf_force_errors')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--predictions',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    require(not args.out.exists(),'Output directory already exists')
    d=load_predictions(args.predictions);person_seed,person=person_metrics(d);cdf=weighted_cdf(d);force_seed,force_person,force_macro=force_metrics(d)
    args.out.mkdir(parents=True,exist_ok=False)
    tables=dict(person_seed_metrics=person_seed,per_person_metrics=person,weighted_error_cdf=cdf,force_person_seed_metrics=force_seed,force_person_metrics=force_person,force_macro_metrics=force_macro)
    for name,table in tables.items(): table.to_csv(args.out/f'{name}.csv',index=False)
    plot_person(person,args.out);plot_cdf(cdf,args.out);plot_force(force_macro,args.out)
    print('Macro subject metrics:');print(person.groupby('model')[['MAE','RMSE','bias']].mean().to_string())
    print(f'Input predictions: {len(d)}');print(f"Distinct force levels: {d['force_level'].nunique()}")
if __name__=='__main__':main()
