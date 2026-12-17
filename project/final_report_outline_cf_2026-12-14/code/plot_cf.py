import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
COLORS={'MAE':'#4477AA','RMSE':'#EE7733'}
METRICS=('MAE','RMSE')
def require(condition,message):
    if not condition: raise ValueError(message)
def load_table(path):
    d=pd.read_csv(path,float_precision='round_trip')
    cols=['key','label','MAE','RMSE']
    require(set(cols)<=set(d.columns),f'Missing columns: {path}')
    d=d[cols].copy()
    require(len(d)>0,'Empty comparison table')
    require(d.notna().all().all(),'Missing values')
    require(d['key'].is_unique,'Duplicate model keys')
    require(d['label'].is_unique,'Duplicate model labels')
    for metric in METRICS:
        d[metric]=pd.to_numeric(d[metric],errors='raise')
    require(np.isfinite(d[list(METRICS)]).all().all(),'Nonfinite metrics')
    require((d[list(METRICS)]>=0.).all().all(),'Negative error metrics')
    return d.reset_index(drop=True)
def plot_panel(ax,data,metric,main_key,ymax):
    x=np.arange(len(data));values=data[metric].to_numpy(float)
    bars=ax.bar(x,values,width=.65,color=COLORS[metric],alpha=.95)
    for i,key in enumerate(data['key']):
        if key==main_key:
            bars[i].set_edgecolor('black');bars[i].set_linewidth(1.8)
    ax.bar_label(bars,fmt='%.3f',padding=4,fontsize=9)
    ax.set_xticks(x);ax.set_xticklabels(data['label'],rotation=30,ha='right')
    ax.set_title(metric,fontsize=12,fontweight='bold')
    ax.set_ylabel('SpO2 error (percentage points)')
    ax.set_ylim(0.,ymax);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
def plot_comparison(data,title,main_key,out,filename):
    require(main_key in set(data['key']),f'Main model not found: {main_key}')
    fig,axes=plt.subplots(1,2,figsize=(max(10,1.5*len(data)),5.2),sharey=True)
    ymax=1.20*max(data[list(METRICS)].to_numpy().max(),.1)
    for ax,metric in zip(axes,METRICS):plot_panel(ax,data,metric,main_key,ymax)
    axes[1].tick_params(axis='y',labelleft=True)
    fig.suptitle(title,fontsize=15,fontweight='bold')
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(out/f'{filename}.png',dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(out/f'{filename}.pdf',bbox_inches='tight')
    plt.close(fig)
def verify_main(accuracy,ablation,main_key):
    for d in (accuracy,ablation):require(main_key in set(d['key']),'Missing main model')
    a=accuracy.set_index('key').loc[main_key,list(METRICS)]
    b=ablation.set_index('key').loc[main_key,list(METRICS)]
    np.testing.assert_allclose(a.to_numpy(float),b.to_numpy(float),atol=1e-10,rtol=0.)
def main_first(data,main_key):
    main=data[data['key'].eq(main_key)];others=data[~data['key'].eq(main_key)]
    return pd.concat([main,others],ignore_index=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--accuracy',type=Path,required=True)
    parser.add_argument('--ablation',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--main-key',default='branch_full')
    args=parser.parse_args()
    accuracy=load_table(args.accuracy);ablation=load_table(args.ablation)
    verify_main(accuracy,ablation,args.main_key)
    accuracy=main_first(accuracy,args.main_key);ablation=main_first(ablation,args.main_key)
    args.out.mkdir(parents=True,exist_ok=False)
    plot_comparison(accuracy,'Accuracy: Optical Benchmarks',args.main_key,args.out,'cf_accuracy')
    plot_comparison(ablation,'Ablation and Diagnostic Controls',args.main_key,args.out,'cf_ablation')
if __name__=='__main__':main()
