# Plot-only code copied from the existing Chrome ChatGPT conversation.
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
COLORS={'MAE':'#4477AA','RMSE':'#EE7733'}

def compare(csv,out):
    d=pd.read_csv(csv,float_precision='round_trip')
    cols=['key','label','MAE','RMSE']
    assert set(cols)<=set(d.columns)
    assert len(d)>0
    assert d[cols].notna().all().all()
    assert d['key'].is_unique
    assert np.isfinite(d[['MAE','RMSE']]).all().all()
    assert (d[['MAE','RMSE']]>=0).all().all()
    fig,axes=plt.subplots(1,2,figsize=(7,3),sharey=True)
    y=np.arange(len(d))
    xmax=max(d[['MAE','RMSE']].to_numpy().max(),.01)*1.25
    for ax,metric in zip(axes,('MAE','RMSE')):
        bars=ax.barh(y,d[metric],height=.65,color=COLORS[metric])
        for bar,key in zip(bars,d['key']):
            if key=='proposed':bar.set_edgecolor('black');bar.set_linewidth(1.5)
        ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=10)
        ax.set_yticks(y);ax.set_yticklabels(d['label'],fontsize=10)
        ax.set_xlabel(f'{metric} (pp)',fontsize=10)
        ax.set_xlim(0,xmax);ax.tick_params(axis='both',labelsize=10,length=3)
        ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        for spine in ('top','right'):ax.spines[spine].set_visible(False)
    axes[0].invert_yaxis();axes[1].tick_params(axis='y',labelleft=False)
    fig.tight_layout(pad=.8,w_pad=1.2)
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out.with_suffix('.pdf'),facecolor='white')
    fig.savefig(out.with_suffix('.png'),dpi=300,facecolor='white');plt.close(fig)

MODELS=('full','no_force')
LABELS={'full':'Proposed','no_force':'No force'}
MODEL_COLORS={'full':'#4477AA','no_force':'#EE7733'}

def save_plot(fig,out):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out.with_suffix('.pdf'),facecolor='white')
    fig.savefig(out.with_suffix('.png'),dpi=300,facecolor='white');plt.close(fig)

def style_axis(ax):
    ax.tick_params(axis='both',labelsize=10,length=3)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    for spine in ('top','right'):ax.spines[spine].set_visible(False)

def force(csv,out):
    d=pd.read_csv(csv,float_precision='round_trip')
    cols=['model','force_level','MAE','bias']
    assert set(cols)<=set(d.columns)
    assert d[cols].notna().all().all()
    assert set(d['model'])==set(MODELS)
    assert not d.duplicated(['model','force_level']).any()
    assert np.isfinite(d[cols[1:]]).all().all()
    assert (d['MAE']>=0.).all()
    a=d[d['model'].eq('full')].sort_values('force_level')
    b=d[d['model'].eq('no_force')].sort_values('force_level')
    np.testing.assert_array_equal(a['force_level'],b['force_level'])
    fig,axes=plt.subplots(1,2,figsize=(7,3))
    for ax,metric in zip(axes,('MAE','bias')):
        for model in MODELS:
            g=d[d['model'].eq(model)].sort_values('force_level')
            ax.plot(g['force_level'],g[metric],color=MODEL_COLORS[model],label=LABELS[model],marker='o',markersize=3,linewidth=1.5)
        ax.set_xlabel('Contact force (N)',fontsize=10)
        ax.set_ylabel('MAE (pp)' if metric=='MAE' else 'Bias (pp)',fontsize=10)
        if metric=='bias':ax.axhline(0.,color='black',linestyle='--',linewidth=.8)
        else:ax.set_ylim(bottom=0.)
        ax.legend(fontsize=10,frameon=False,loc='best');style_axis(ax)
    fig.tight_layout(pad=.8,w_pad=1.2);save_plot(fig,out)

def cdf(csv,out):
    d=pd.read_csv(csv,float_precision='round_trip')
    cols=['model','abs_error','CDF']
    assert set(cols)<=set(d.columns)
    assert d[cols].notna().all().all()
    assert set(d['model'])==set(MODELS)
    assert not d.duplicated(['model','abs_error']).any()
    assert np.isfinite(d[cols[1:]]).all().all()
    assert (d['abs_error']>=0.).all()
    assert d['CDF'].between(0.,1.).all()
    fig,ax=plt.subplots(figsize=(3.4,2.6))
    for model in MODELS:
        g=d[d['model'].eq(model)].sort_values('abs_error')
        assert g['CDF'].is_monotonic_increasing
        assert np.isclose(g['CDF'].iloc[-1],1.,atol=1e-10,rtol=0.)
        x=np.r_[0.,g['abs_error'].to_numpy()];y=np.r_[0.,g['CDF'].to_numpy()]
        ax.step(x,y,where='post',linewidth=1.5,color=MODEL_COLORS[model],label=LABELS[model])
    ax.set_xlabel('Absolute error (pp)',fontsize=10);ax.set_ylabel('Cumulative probability',fontsize=10)
    ax.set_xlim(left=0.);ax.set_ylim(0.,1.02);ax.set_yticks(np.linspace(0.,1.,6))
    ax.legend(fontsize=10,frameon=False,loc='lower right');style_axis(ax)
    fig.tight_layout(pad=.8);save_plot(fig,out)

def person(csv,out):
    d=pd.read_csv(csv,float_precision='round_trip')
    cols=['model','subject','MAE','RMSE'];models=('full','no_force')
    labels={'full':'Proposed','no_force':'No force'}
    colors={'full':'#4477AA','no_force':'#EE7733'}
    assert set(cols)<=set(d.columns)
    assert d[cols].notna().all().all()
    assert set(d['model'])==set(models)
    assert not d.duplicated(['model','subject']).any()
    assert np.isfinite(d[['MAE','RMSE']]).all().all()
    assert (d[['MAE','RMSE']]>=0).all().all()
    subjects=sorted(d['subject'].unique());assert len(subjects)==9
    for model in models:
        g=d[d['model'].eq(model)];assert sorted(g['subject'])==subjects
    x=np.arange(len(subjects));width=.36
    fig,axes=plt.subplots(1,2,figsize=(7,3),sharey=True)
    ymax=1.18*max(d[['MAE','RMSE']].to_numpy().max(),.01)
    for ax,metric in zip(axes,('MAE','RMSE')):
        for i,model in enumerate(models):
            g=d[d['model'].eq(model)].set_index('subject')
            values=g.loc[subjects,metric].to_numpy()
            ax.bar(x+(i-.5)*width,values,width,color=colors[model],label=labels[model])
        ax.set_xticks(x);ax.set_xticklabels(subjects,fontsize=10)
        ax.set_xlabel('Subject',fontsize=10);ax.set_ylabel(f'{metric} (pp)',fontsize=10)
        ax.set_ylim(0.,ymax);ax.tick_params(axis='both',labelsize=10,length=3)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for spine in ('top','right'):ax.spines[spine].set_visible(False)
    axes[1].tick_params(axis='y',labelleft=True)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.99),ncol=2,fontsize=10,frameon=False)
    fig.tight_layout(rect=(0,0,1,.88),pad=.8,w_pad=1.2)
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out.with_suffix('.pdf'),facecolor='white')
    fig.savefig(out.with_suffix('.png'),dpi=300,facecolor='white');plt.close(fig)

def gate(csv,out):
    d=pd.read_csv(csv,float_precision='round_trip')
    cols=['n_tasks','n_released','n_deferred']
    assert set(cols)<=set(d.columns)
    assert len(d)==4
    assert d[cols].notna().all().all()
    counts=d[cols].to_numpy(float)
    assert np.isfinite(counts).all()
    assert (counts>=0).all()
    assert (counts==np.floor(counts)).all()
    assert (d['n_tasks']>0).all()
    assert (d['n_released']+d['n_deferred']==d['n_tasks']).all()
    labels=['Clean','Force\nmissing','Verified\nrepair','Model\nmismatch']
    x=np.arange(4);released=d['n_released'].to_numpy();deferred=d['n_deferred'].to_numpy()
    fig,ax=plt.subplots(figsize=(3.4,2.8))
    a=ax.bar(x,released,width=.65,color='#4477AA',label='Release')
    b=ax.bar(x,deferred,bottom=released,width=.65,color='#EE7733',label='Defer')
    for bars in (a,b):
        values=[f'{int(bar.get_height())}' if bar.get_height()>0 else '' for bar in bars]
        ax.bar_label(bars,labels=values,label_type='center',fontsize=10,color='white')
    ax.set_xticks(x);ax.set_xticklabels(labels,fontsize=10)
    ax.set_ylabel('Number of tasks',fontsize=10);ax.set_ylim(0.,1.15*d['n_tasks'].max())
    ax.legend(fontsize=10,frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.01))
    style_axis(ax);fig.tight_layout(pad=.8);save_plot(fig,out)

import argparse

def main():
    parser=argparse.ArgumentParser()
    for name in ('accuracy','ablation','person','force','cdf','gate','out'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    compare(args.accuracy,out/'cf_accuracy')
    compare(args.ablation,out/'cf_ablation')
    person(args.person,out/'cf_person_errors')
    force(args.force,out/'cf_force_errors')
    cdf(args.cdf,out/'cf_error_cdf')
    gate(args.gate,out/'cf_gate_decisions')
    print(f'Saved six figures (PDF and PNG) to {out}')

if __name__=='__main__':main()
