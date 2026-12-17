# Copied from Chrome web ChatGPT, including corrected scenario identifiers.
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
COLORS={'release':'#4477AA','defer':'#EE7733'}
SCENARIOS=[('gate_only','clean','Clean'),('gate_only','force_dropout','Missing Force'),('verified_cache_repair','force_dropout','Verified Repair'),('verified_cache_repair','model_hash_mismatch','Model Mismatch')]
def require(condition,message):
    if not condition: raise ValueError(message)
def load_gate(path):
    d=pd.read_csv(path);cols=['mode','fault','n_tasks','n_acted','n_deferred']
    require(set(cols)<=set(d.columns),'Missing gate columns');d=d[cols].copy()
    require(d.notna().all().all(),'Missing gate values')
    require(not d.duplicated(['mode','fault']).any(),'Duplicate mode/fault records')
    for col in ['n_tasks','n_acted','n_deferred']:
        x=pd.to_numeric(d[col],errors='raise')
        require(np.isfinite(x).all(),'Nonfinite counts');require((x>=0).all(),'Negative counts');require((x==np.floor(x)).all(),'Noninteger counts');d[col]=x.astype(np.int64)
    require((d['n_tasks']>0).all(),'Empty task group')
    require((d['n_acted']+d['n_deferred']==d['n_tasks']).all(),'Release/defer counts do not sum to task count')
    return d
def select_scenarios(d):
    rows=[]
    for mode,fault,label in SCENARIOS:
        g=d[d['mode'].eq(mode)&d['fault'].eq(fault)]
        require(len(g)==1,f'Missing or ambiguous scenario: {mode}/{fault}')
        row=g.iloc[0].to_dict();row['label']=label;row['n_released']=row['n_acted']
        row['release_rate']=row['n_acted']/row['n_tasks'];row['defer_rate']=row['n_deferred']/row['n_tasks'];rows.append(row)
    result=pd.DataFrame(rows)
    require(len(result)==4,'Incorrect scenario count');require(result['n_tasks'].nunique()==1,'Scenarios have different task counts')
    return result
def plot_gate(d,out):
    x=np.arange(len(d));released=d['n_released'].to_numpy();deferred=d['n_deferred'].to_numpy();totals=d['n_tasks'].to_numpy()
    fig,ax=plt.subplots(figsize=(9,5.5))
    a=ax.bar(x,released,width=.62,color=COLORS['release'],label='Release')
    b=ax.bar(x,deferred,bottom=released,width=.62,color=COLORS['defer'],label='Defer')
    for bars in (a,b):
        labels=[str(int(bar.get_height())) if bar.get_height()>0 else '' for bar in bars]
        ax.bar_label(bars,labels=labels,label_type='center',fontsize=11,color='white',fontweight='bold')
    for i,total in enumerate(totals):ax.text(i,total+.025*totals.max(),f'N = {total:,}',ha='center',va='bottom',fontsize=10)
    ax.set_xticks(x);ax.set_xticklabels(['Clean','Missing\nForce','Verified\nRepair','Model\nMismatch'])
    ax.set_ylabel('Number of Tasks');ax.set_title('CF: Runtime Gate Decisions');ax.set_ylim(0.,1.15*totals.max())
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.01),ncol=2);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False);fig.tight_layout()
    fig.savefig(out/'cf_gate_decisions.png',dpi=300,bbox_inches='tight');fig.savefig(out/'cf_gate_decisions.pdf',bbox_inches='tight');plt.close(fig)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gate',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    require(not args.out.exists(),'Output directory already exists');d=load_gate(args.gate);scenarios=select_scenarios(d)
    args.out.mkdir(parents=True,exist_ok=False);scenarios.to_csv(args.out/'gate_plot_data.csv',index=False);plot_gate(scenarios,args.out)
    print(scenarios[['label','mode','fault','n_tasks','n_released','n_deferred']].to_string(index=False))
if __name__=='__main__':main()
