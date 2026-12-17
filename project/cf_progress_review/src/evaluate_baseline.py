"""Generate the formal five-model tables and plots from newly trained runs.

All metric, constant, force-bin and bootstrap implementations are reused from
the frozen study. Only discovery and model selection for reporting are adapted.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repro_common import ROOT,SEEDS,MODELS,configure_imports,save_json
configure_imports()
import torch
import force_report as fr
import formal_report as formal

def discover(root,datasets):
    result={}
    for dataset in datasets:
        for mode,model in MODELS.items():
            for seed in SEEDS:
                folder=root/'runs'/dataset/mode/f'seed_{seed}'
                settings=json.loads((folder/'settings.json').read_text(encoding='utf-8'))
                actual=settings.get('model',f"branch_{settings.get('mode')}")
                if (settings['dataset'],actual,int(settings['seed']))!=(dataset,model,seed):
                    raise ValueError('Run identity mismatch: '+str(folder))
                result[(dataset,model,seed)]=(folder,settings)
    return result

def evaluate(root,datasets,report_name='evaluation'):
    root=Path(root).resolve();out=root/report_name
    if out.exists():raise FileExistsError('Evaluation already exists: '+str(out))
    torch.set_num_threads(1)
    with formal.patched_report():
        runs=discover(root,datasets)
        tables=fr.load_runs(runs)
        fr.validate_selections(tables['selected_params'])
        reports=fr.build_reports(tables)
        formal.validate_coverage(reports);formal.validate_comparisons(reports);formal.add_labels(reports)
        out.mkdir(parents=True)
        formal.save_tables(reports,out)
        settings={'models':list(formal.MODELS),'datasets':list(datasets),'seeds':list(SEEDS),
            'n_bootstrap':10000,'bootstrap_seed':2026,'bootstrap_unit':'paired_person',
            'seed_aggregation':'mean_metrics_within_person','macro_aggregation':'equal_person',
            'constant_mean':'outer_training_row_mean','constant_median':'outer_training_row_median',
            'gain_definition':'baseline_minus_candidate','training_test_split':'nested_LOSO_GroupKFold3',
            'rows_excluded':0,'test_based_selection':False,'old_force_only_required':False}
        save_json(out/'report_settings.json',settings)
        fr.make_plots(reports,out)
    changes=[]
    for dataset in datasets:
        old=pd.read_csv(ROOT/'reference'/f'{dataset}_legacy_macro.csv')
        new=reports['seed_averaged_macro_metrics'].query('dataset == @dataset')
        for model in formal.MODELS:
            a=old.loc[old['model'].eq(model)].iloc[0];b=new.loc[new['model'].eq(model)].iloc[0]
            for metric in ['MAE','RMSE','bias']:
                key=metric+'_mean';changes.append(dict(dataset=dataset,model=model,metric=metric,legacy=float(a[key]),
                    rebuilt=float(b[key]),difference=float(b[key]-a[key])))
    pd.DataFrame(changes).to_csv(out/'legacy_result_comparison.csv',index=False)
    formal.print_summary(reports)
    print('Evaluation complete. No old force-only run or precomputed report dependency.',flush=True)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--dataset',nargs='+',choices=['cf','wf'],default=['cf','wf']);p.add_argument('--report-name',default='evaluation')
    args=p.parse_args();evaluate(args.out,args.dataset,args.report_name)
