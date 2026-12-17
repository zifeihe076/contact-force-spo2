"""Restore unchanged Chapter 5 / ForceMLP states with training-only statistics."""
import numpy as np
import torch
from repro_common import ROOT,configure_imports
configure_imports()
from cf_data import load_cf
from ch5_core import load_trainer
from branch_fit import initialize_model
from force_mlp import ForceMLP

BOUNDS={'cf':(90.,100.),'wf':(85.,100.)}

def load_data(path):
    x,f,y,s,ids=load_cf(path)
    return x.astype('float32'),f.astype('float32').reshape(-1,1),y.astype('float32').reshape(-1,1),s,ids

def restore(checkpoint,data,dataset,mode,seed,fold,tr,te):
    x,f,y,subjects,ids=data;meta=checkpoint['metadata'];p=checkpoint['params']
    model_name={'full':'branch_full','ppg':'branch_no_force','force':'force_mlp'}[mode]
    for key,value in [('dataset',dataset),('model',model_name),('seed',seed),('Fold',fold)]:
        if meta[key]!=value:raise AssertionError('Checkpoint identity mismatch: '+key)
    np.testing.assert_array_equal(checkpoint['train_row_ids'].numpy(),ids[tr])
    np.testing.assert_array_equal(checkpoint['test_row_ids'].numpy(),ids[te])
    if set(subjects[tr])&set(subjects[te]):raise AssertionError('Subject leakage')
    if mode=='force':
        target=torch.as_tensor(y[tr]);people=torch.as_tensor(subjects[tr])
        mean=torch.stack([target[people==s].mean() for s in torch.unique(people)]).mean()
        model=ForceMLP(torch.as_tensor(f[tr]),float(mean),dataset,p['width'])
    else:
        native=load_trainer(ROOT/'native'/f'{dataset}.py')
        model=initialize_model(native,torch.as_tensor(x[tr]),torch.as_tensor(f[tr]),torch.as_tensor(y[tr]),
            p,seed,'full' if mode=='full' else 'no_force')
    state=checkpoint['state_dict']
    for key,value in model.named_buffers():
        if key.split('.')[-1] in ['force_mean','force_std','phys_mean','phys_std']:
            torch.testing.assert_close(state[key],value,atol=0,rtol=0)
    if not all(torch.isfinite(t).all() for t in state.values()):raise AssertionError('Nonfinite model state')
    model.load_state_dict(state,strict=True);model.cpu().eval()
    if tuple(checkpoint['prediction_clip'])!=BOUNDS[dataset]:raise AssertionError('Native bounds changed')
    return model

@torch.inference_mode()
def predict(model,data,indices,mode,dataset):
    x,f=data[:2];force=torch.as_tensor(f[indices])
    output={'y':model(force)} if mode=='force' else model(torch.as_tensor(x[indices]),force)
    result={k:v.detach().cpu().numpy().reshape(-1) for k,v in output.items() if k in ['y','spo2_phys','delta','r_corr']}
    if not all(np.isfinite(v).all() for v in result.values()):raise AssertionError('Nonfinite predictions')
    lo,hi=BOUNDS[dataset]
    if not ((result['y']>=lo)&(result['y']<=hi)).all():raise AssertionError('Prediction outside native bounds')
    return result
