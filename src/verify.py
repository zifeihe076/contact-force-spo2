"""Check all checkpoint predictions and regenerated five-model report summaries."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from repro_common import ROOT,MODELS,SEEDS,configure_imports,save_json,sha256,verify_protocol,validate_environment
configure_imports()
import branch_run as br
from model_runtime import load_data,restore,predict

def resolve(folder,value):
    value=Path(str(value).replace('\\','/'));path=folder/value
    return path if path.exists() else folder.parent/value

def check_saved(frame,data,indices,pred):
    ids=data[4][indices];a=frame.set_index('row_id').loc[ids]
    if len(a)!=len(indices) or not a.index.is_unique:raise AssertionError('Incomplete/duplicate prediction coverage')
    np.testing.assert_array_equal(a['subject'],data[3][indices])
    for column,expected in [('y',data[2][indices].reshape(-1)),('force',data[1][indices].reshape(-1))]:
        np.testing.assert_array_equal(a[column].to_numpy(dtype=np.float32),expected)
    np.testing.assert_allclose(a['y_hat'],pred['y'],atol=1e-5,rtol=0)
    return float(np.max(np.abs(a['y_hat'].to_numpy()-pred['y'])))

def verify(root,datasets):
    verify_protocol();env=validate_environment();root=Path(root).resolve()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    golden=np.load(ROOT/'reference/heldout_predictions.npz')
    expected_splits=json.loads((ROOT/'reference/legacy_split_hashes.json').read_text(encoding='utf-8'))
    records=[]
    for ds in datasets:
        path=root/'prepared'/f'{ds}_features.npz';data=load_data(path)
        splits={fold:(tr,te) for fold,tr,te in br.outer_splits(data)}
        split_reference=None
        for mode in MODELS:
            for seed in SEEDS:
                folder=root/'runs'/ds/mode/f'seed_{seed}'
                selected=pd.read_csv(folder/'selected_params.csv')
                assignments=pd.read_csv(folder/'fold_assignments.csv')
                keys=expected_splits[ds]['canonical_sorted_columns']
                canonical=assignments[keys].sort_values(keys).reset_index(drop=True).to_csv(index=False).encode()
                if hashlib.sha256(canonical).hexdigest()!=expected_splits[ds]['sha256']:
                    raise AssertionError('LOSO/inner-group splits changed')
                saved_test=pd.read_csv(folder/'predictions.csv');saved_train=pd.read_csv(folder/'train_predictions.csv')
                if len(selected)!=len(splits) or selected.Fold.duplicated().any():raise AssertionError('Fold coverage')
                for _,row in selected.iterrows():
                    fold=int(row.Fold);tr,te=splits[fold]
                    checkpoint=torch.load(resolve(folder,row.model_path),map_location='cpu',weights_only=True)
                    if checkpoint['npz_sha256']!=sha256(path):raise AssertionError('Model input container changed')
                    if checkpoint['params']!=json.loads(row.params):raise AssertionError('Hyperparameters changed')
                    epochs=int(row.refit_epochs);p=checkpoint['params']
                    expected=min(epochs,p['warm'])+2*max(0,epochs-p['warm'])
                    if int(row.optimizer_steps)!=expected:raise AssertionError('Update budget changed')
                    model=restore(checkpoint,data,ds,mode,seed,fold,tr,te)
                    values=predict(model,data,te,mode,ds)
                    np.testing.assert_allclose(values['y'],golden[f'{ds}_{mode}_{seed}'][data[4][te]],atol=1e-5,rtol=0)
                    test_diff=check_saved(saved_test.loc[saved_test.Fold.eq(fold)],data,te,values)
                    train_diff=check_saved(saved_train.loc[saved_train.Fold.eq(fold)],data,tr,predict(model,data,tr,mode,ds))
                    records.append({'dataset':ds,'mode':mode,'seed':seed,'fold':fold,'passed':True,
                        'max_prediction_difference':max(test_diff,train_diff)})
        print('PASS all checkpoints:',ds,flush=True)
    summary=pd.read_csv(root/'evaluation/seed_averaged_macro_metrics.csv')
    expected=pd.read_csv(ROOT/'results/seed_averaged_macro_metrics.csv')
    for ds in datasets:
        for model in [*MODELS.values(),'constant_mean','constant_median']:
            a=summary[(summary.dataset==ds)&(summary.model==model)].iloc[0]
            b=expected[(expected.dataset==ds)&(expected.model==model)].iloc[0]
            for key in ['MAE_mean','RMSE_mean','bias_mean']:np.testing.assert_allclose(a[key],b[key],atol=1e-5,rtol=0)
    out=root/'verification';out.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(out/'checkpoints.csv',index=False)
    save_json(out/'environment.json',env)
    save_json(out/'complete.json',{'passed':True,'datasets':datasets,'checkpoints':len(records),
        'all_reference_predictions_and_summary_metrics_match':True,'prediction_atol':1e-5,
        'frozen_model_files':33,'maximum_prediction_difference':max(r['max_prediction_difference'] for r in records)})
    print('PASS predictions, splits, normalization, model settings and five-model summaries',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--dataset',nargs='+',choices=['cf','wf'],default=['cf','wf'])
    a=p.parse_args();verify(a.out,a.dataset)
