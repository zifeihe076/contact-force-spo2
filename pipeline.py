"""One entry: source data -> features -> nested training -> metrics -> figures.

Example: python pipeline.py --out ./my_run --jobs 2
The saved validation_run is never overwritten. Parallelism uses independent
one-thread workers; per-model arithmetic and tuning budgets are unchanged.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'src'))
from repro_common import ROOT,environment,save_json,subprocess_env,sha256,verify_protocol,validate_environment

def step(script,args,out,name):
    command=[sys.executable,str(ROOT/'src'/script),*map(str,args)]
    log=out/'logs'/f'pipeline_{name}.log';log.parent.mkdir(parents=True,exist_ok=True)
    print('Starting',name,flush=True)
    with log.open('w',encoding='utf-8') as stream:
        done=subprocess.run(command,cwd=out,env=subprocess_env(),stdout=stream,stderr=subprocess.STDOUT)
    if done.returncode:raise RuntimeError(f'{name} failed; see {log}')
    print('Completed',name,flush=True)

def train_dataset_mode(out,dataset,mode):
    step('train.py',['--out',out,'--dataset',dataset,'--mode',mode],out,dataset+'_'+mode)
    if mode=='full':
        step('train.py',['--out',out,'--dataset',dataset,'--mode','force'],out,dataset+'_force')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dataset',choices=['cf','wf'],nargs='+',default=['cf','wf'])
    p.add_argument('--jobs',type=int,default=2,choices=[1,2,3,4])
    p.add_argument('--stages',nargs='+',choices=['preprocess','train','evaluate','verify'],default=['preprocess','train','evaluate','verify'])
    args=p.parse_args();verify_protocol();env=validate_environment();out=args.out.resolve()
    if out==ROOT/'validation_run':raise ValueError('Use a new output directory; validation_run is frozen evidence')
    out.mkdir(parents=True,exist_ok=True)
    config={'datasets':args.dataset,'stages':args.stages,'jobs':args.jobs,'environment':env}
    save_json(out/'pipeline_invocation.json',config)
    if 'preprocess' in args.stages:
        for dataset in args.dataset:
            step('preprocess.py',['--dataset',dataset,'--out',out/'prepared'],out,'preprocess_'+dataset)
    if 'train' in args.stages:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            tasks=[pool.submit(train_dataset_mode,out,ds,mode) for ds in args.dataset for mode in ['full','ppg']]
            for task in concurrent.futures.as_completed(tasks):task.result()
    if 'evaluate' in args.stages:step('evaluate.py',['--out',out,'--dataset',*args.dataset],out,'evaluate')
    if 'verify' in args.stages:step('verify.py',['--out',out,'--dataset',*args.dataset],out,'verify')
    save_json(out/'pipeline_complete.json',{'passed':True,'datasets':args.dataset,'stages':args.stages})
    print('All requested stages complete:',out,flush=True)

if __name__=='__main__':main()
