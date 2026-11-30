"""Repeat saved seed-2026 outer refits from fresh weights, without retuning.

This is an optional cross-environment check, not additional model selection.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from repro_common import ROOT,MODELS,configure_imports,save_json,verify_protocol
configure_imports()
from cf_data import load_cf
from ch5_core import load_trainer
from literature_fit import fit_once
from force_fit import fit

def repeat(root,datasets,out):
    root=Path(root);verify_protocol();torch.set_num_threads(1);torch.set_num_interop_threads(1);records=[]
    for dataset in datasets:
        raw,F,y,subject,row=load_cf(root/'prepared'/f'{dataset}_features.npz')
        for mode in MODELS:
            folder=root/'runs'/dataset/mode/'seed_2026'
            saved=pd.read_csv(folder/'selected_params.csv').sort_values('Fold').iloc[0]
            p=json.loads(saved['params']);epochs=int(saved['refit_epochs']);fold=int(saved['Fold'])
            assignments=pd.read_csv(folder/'fold_assignments.csv')
            subset=assignments[(assignments.Fold==fold)&(assignments.inner_fold==0)]
            tr=subset.loc[subset.role.eq('outer_train'),'row_id'].to_numpy(dtype=int)
            if not np.array_equal(row,np.arange(len(row))):raise AssertionError('Row IDs are not positional')
            if mode=='force':model,_=fit(F,y,subject,tr,None,p,2026,epochs=epochs)
            else:
                trainer=load_trainer(ROOT/'native'/f'{dataset}.py')
                model,_=fit_once(trainer,raw,F,y,subject,tr,None,p,2026,'full' if mode=='full' else 'no_force',epochs=epochs)
            value=Path(str(saved['model_path']).replace('\\','/'))
            path=folder/value
            if not path.exists():path=folder.parent/value
            checkpoint=torch.load(path,map_location='cpu',weights_only=True)
            expected=checkpoint['state_dict'];actual=model.state_dict()
            if actual.keys()!=expected.keys():raise AssertionError('State dict keys differ')
            equal=all(torch.equal(actual[k],expected[k]) for k in actual)
            if not equal:raise AssertionError(f'Repeated fit weights differ: {dataset}/{mode}')
            records.append({'dataset':dataset,'mode':mode,'fold':fold,'seed':2026,'epochs':epochs,'state_dict_bitwise_equal':True})
            print('PASS repeated fresh fit',dataset,mode,fold,flush=True)
    save_json(out,{'passed':True,'fits':records})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--dataset',nargs='+',choices=['cf','wf'],default=['wf'])
    a=p.parse_args();repeat(a.run,a.dataset,a.out)
