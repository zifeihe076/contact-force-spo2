"""Run the unchanged nested-LOSO trainers in independent CPU subprocesses."""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from repro_common import ROOT,SEEDS,MODELS,sha256,save_json,subprocess_env

def run_step(run_root,name,module,arguments):
    log=run_root/'logs'/f'{name}.log';status=run_root/'status'/f'{name}.json'
    command=[sys.executable,'-c',f'from {module} import main; main()',*map(str,arguments)]
    identity={'command':command,'module_sha256':sha256(ROOT/'src'/('force_only' if module=='force_run' else 'chapter5')/(module+'.py'))}
    if status.exists():
        old=json.loads(status.read_text(encoding='utf-8'))
        if old.get('passed') and old.get('identity')==identity:
            print('Already completed:',name,flush=True);return
        raise RuntimeError(f'Existing failed/changed step {name}; use a new --out directory')
    log.parent.mkdir(parents=True,exist_ok=True);start=time.time()
    print('Starting',name,flush=True)
    with log.open('w',encoding='utf-8') as f:
        result=subprocess.run(command,cwd=run_root,env=subprocess_env(),stdout=f,stderr=subprocess.STDOUT)
    record={'identity':identity,'returncode':result.returncode,'passed':result.returncode==0,'elapsed_seconds':time.time()-start,'log':str(log)}
    save_json(status,record)
    if result.returncode:raise RuntimeError(f'{name} failed; see {log}')
    print('Completed',name,f'({record["elapsed_seconds"]:.1f} s)',flush=True)

def train(run_root,dataset,mode):
    root=Path(run_root).resolve();root.mkdir(parents=True,exist_ok=True)
    npz=root/'prepared'/f'{dataset}_features.npz';trainer=ROOT/'native'/f'{dataset}.py'
    if not npz.exists():raise FileNotFoundError('Run preprocessing first: '+str(npz))
    folder=root/'runs'/dataset/mode
    if mode=='force':
        source=root/'runs'/dataset/'full'/'seed_2026'
        if not (source/'selected_params.csv').exists():raise RuntimeError('Complete full seed 2026 first')
        run_step(root,f'{dataset}_force_all_seeds','force_run',['--npz',npz,'--source',source,'--dataset',dataset,'--out',folder])
    else:
        native_mode='full' if mode=='full' else 'no_force'
        for seed in SEEDS:
            arguments=['--npz',npz,'--trainer',trainer,'--dataset',dataset,'--mode',native_mode,'--seed',seed,'--out',folder/f'seed_{seed}']
            module='literature_run' if seed==2026 else 'literature_refit'
            if seed!=2026:arguments+=['--source',folder/'seed_2026']
            run_step(root,f'{dataset}_{mode}_{seed}',module,arguments)
    save_json(root/'status'/f'{dataset}_{mode}_complete.json',{'dataset':dataset,'model':MODELS[mode],'seeds':list(SEEDS),
        'feature_sha256':sha256(npz),'trainer_sha256':sha256(trainer),'training_from_scratch':True,'passed':True})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--dataset',choices=['cf','wf'],required=True);p.add_argument('--mode',choices=list(MODELS),required=True)
    args=p.parse_args();train(args.out,args.dataset,args.mode)
