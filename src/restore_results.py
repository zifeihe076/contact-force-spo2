"""Materialize evaluation inputs from compact checkpoints, not archived CSVs."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from repro_common import ROOT,MODELS,configure_imports,save_json,sha256
configure_imports()
import branch_run as br
import force_run as force
from model_runtime import load_data,restore,predict

def materialize(out,datasets):
    out=Path(out).resolve();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    index=json.loads((ROOT/'weights/index.json').read_text(encoding='utf-8'))
    gold=np.load(ROOT/'reference/heldout_predictions.npz')
    data_cache={ds:load_data(out/'prepared'/f'{ds}_features.npz') for ds in datasets}
    assignment_cache={}
    for ds,data in data_cache.items():
        frames=[]
        for fold,tr,te in br.outer_splits(data):
            groups=[(0,'outer_train',tr),(0,'outer_test',te)]
            for inner,a,b in br.inner_splits(data,tr):groups.extend([(inner,'inner_train',a),(inner,'inner_val',b)])
            for inner,role,ids in groups:
                frames.append(pd.DataFrame({'Fold':fold,'inner_fold':inner,'role':role,'subject':data[3][ids],'row_id':data[4][ids]}))
        assignment_cache[ds]=pd.concat(frames,ignore_index=True)
    for record in index['runs']:
        ds,mode,seed=record['dataset'],record['mode'],record['seed']
        if ds not in datasets:continue
        folder=out/'runs'/ds/mode/f'seed_{seed}'
        folder.mkdir(parents=True,exist_ok=False)
        data=data_cache[ds];splits={fold:(tr,te) for fold,tr,te in br.outer_splits(data)}
        train=[];test=[];selected=[]
        for item in record['folds']:
            path=ROOT/item['path']
            if sha256(path)!=item['sha256']:raise AssertionError('Archived checkpoint changed')
            checkpoint=torch.load(path,map_location='cpu',weights_only=True)
            fold=item['Fold'];tr,te=splits[fold]
            model=restore(checkpoint,data,ds,mode,seed,fold,tr,te)
            meta=checkpoint['metadata'];pred=predict(model,data,te,mode,ds)
            np.testing.assert_allclose(pred['y'],gold[f'{ds}_{mode}_{seed}'][data[4][te]],atol=1e-5,rtol=0)
            for ids,role,parts in [(tr,'train',train),(te,'test',test)]:
                values=predict(model,data,ids,mode,ds) if role=='train' else pred
                frame=force.build_predictions(data,ids,values['y'],meta,role) if mode=='force' else br.build_predictions(data,meta,ids,values,role)
                parts.append(frame)
            destination=folder/'models'/MODELS[mode]/path.name;destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,destination)
            row={**meta,**{k:v for k,v in item.items() if k not in ['path','sha256']},
                 'n_train':len(tr),'n_test':len(te),'model_path':destination.relative_to(folder).as_posix()}
            selected.append(row)
        pd.concat(train,ignore_index=True).to_csv(folder/'train_predictions.csv',index=False)
        pd.concat(test,ignore_index=True).to_csv(folder/'predictions.csv',index=False)
        assignment_cache[ds].assign(dataset=ds,model=MODELS[mode],seed=seed).to_csv(folder/'fold_assignments.csv',index=False)
        pd.DataFrame(selected).to_csv(folder/'selected_params.csv',index=False)
        settings={**record['settings'],'dataset':ds,'seed':seed,'model':MODELS[mode],
            'npz_path':str(out/'prepared'/f'{ds}_features.npz'),
            'trainer_path':str(ROOT/'native'/f'{ds}.py'),'restored_from_archive':True,'training_performed':False}
        save_json(folder/'settings.json',settings)
        print('Restored',ds,mode,seed,len(selected),'checkpoints',flush=True)
    save_json(out/'restoration.json',{'passed':True,'datasets':datasets,'training_performed':False,
        'heldout_predictions_checked_against_compact_reference':True})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--dataset',nargs='+',choices=['cf','wf'],default=['cf','wf'])
    a=p.parse_args();materialize(a.out,a.dataset)
