"""Rebuild data, restore saved weights, recompute metrics and regenerate plots."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from repro_common import validate_environment,verify_protocol,save_json
from pipeline import step

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dataset',nargs='+',choices=['cf','wf'],default=['cf','wf']);a=p.parse_args()
    verify_protocol();validate_environment();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    for ds in a.dataset:step('preprocess.py',['--dataset',ds,'--out',out/'prepared'],out,'preprocess_'+ds)
    for script in ['restore_results.py','evaluate.py','verify.py']:
        step(script,['--out',out,'--dataset',*a.dataset],out,script[:-3])
    save_json(out/'complete.json',{'passed':True,'datasets':a.dataset,'training_performed':False,
        'source_data_preprocessed':True,'metrics_and_plots_regenerated':True})
    print('Complete saved-weight reproduction:',out,flush=True)

if __name__=='__main__':main()
