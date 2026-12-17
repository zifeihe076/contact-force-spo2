"""Rebuild original input arrays from CF MATLAB / WF released session CSVs.

Signal-processing arithmetic, four-beat grouping, inclusivity, and native 100Hz
WF feature convention intentionally match the frozen current experiments.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter,filtfilt,find_peaks
from repro_common import ROOT,sha256,save_json,load_native,array_fingerprint

def cf_ac_dc(signal):
    signal=np.asarray(signal,dtype=np.float32).squeeze()
    if len(signal)<5:return (0.,float(np.mean(signal)) if len(signal) else 0.)
    dc=float(np.mean(signal));b,a=butter(4,[.5/(.5*250),5/(.5*250)],btype='band')
    bp=filtfilt(b,a,signal)
    peaks,_=find_peaks(bp,distance=max(1,int(.25*250)))
    valleys,_=find_peaks(-bp,distance=max(1,int(.25*250)))
    ac=float(np.mean(bp[peaks]))-float(np.mean(bp[valleys])) if len(peaks) and len(valleys) else float(np.max(bp)-np.min(bp))
    return (ac if np.isfinite(ac) else 0.,dc if np.isfinite(dc) else 0.)

def cf_features(ir,red):
    ai,di=cf_ac_dc(ir);ar,dr=cf_ac_dc(red);eps=1e-8
    r=(ar/(abs(dr)+eps))/(ai/(abs(di)+eps)+eps)
    return np.array([ai,di,ar,dr,r],dtype=np.float32)

def build_cf():
    source=ROOT/'data/raw/cf/data_5s.mat'
    d=loadmat(source)['data_5s_seg']
    ir=d['ir_w'][0,0].astype(np.float32);red=d['red_w'][0,0].astype(np.float32)
    force=d['CF'][0,0].ravel().astype(np.float32);y=d['SpO2'][0,0].ravel().astype(np.float32)
    subject=d['Sub'][0,0].ravel().astype(np.int64)
    assert ir.shape==red.shape and ir.shape[0]==len(y)==len(force)==len(subject)
    features=np.stack([cf_features(i,r) for i,r in zip(ir,red)])
    n,length=ir.shape
    arrays=dict(ir_segments=ir,red_segments=red,contact_force_segments=np.repeat(force[:,None],length,axis=1).astype(np.float32),
        SpO2_segments=np.repeat(y[:,None],length,axis=1).astype(np.float32),contact_force_mean=force,SpO2_mean=y,
        phys_feat_segments=features,Sub=subject,fs=np.array([250],dtype=np.int64),segment_len=np.array([length],dtype=np.int64))
    return arrays,[{'path':str(source.relative_to(ROOT)),'sha256':sha256(source)}],None

def build_wf(output):
    source=ROOT/'data/raw/wf';native=load_native('wf')
    fields=('ir_segments','red_segments','contact_force_segments','SpO2_segments','beat_start_segments','beat_end_segments')
    parts={k:[] for k in fields};forces=[];labels=[];people=[];features=[];provenance=[];files=[];rejected=[]
    subjects=sorted(p for p in source.iterdir() if p.is_dir() and p.name.isdigit())
    for sid,folder in enumerate(subjects,1):
        data_files=sorted(folder.glob('*_preprocessed_*.csv'))
        index_files=sorted(folder.glob('*_indices_*.csv'))
        if len(data_files)!=len(index_files):raise ValueError(f'Unpaired sessions: {folder}')
        for data_path,index_path in zip(data_files,index_files):
            if data_path.name.split('_')[0]!=index_path.name.split('_')[0]:raise ValueError('Session pairing mismatch')
            data=pd.read_csv(data_path);indices=pd.read_csv(index_path)
            ir=data['PPG_Wrist_IR'].to_numpy().astype(np.float32);red=data['PPG_Wrist_R'].to_numpy().astype(np.float32)
            force=data['Pressure'].to_numpy().astype(np.float32)*0.00980665
            label=data['SpO2'].to_numpy().astype(np.float32)
            starts=indices['wrist_s'].to_numpy().astype(np.int64);ends=indices['wrist_e'].to_numpy().astype(np.int64)
            for group in range(min(len(starts),len(ends))//4):
                s=np.maximum(starts[4*group:4*group+4],0)
                e=np.minimum(ends[4*group:4*group+4],len(ir)-1)
                if np.any(e<=s):
                    rejected.append([folder.name,data_path.name,group,'invalid_source_boundary']);continue
                a,b=int(s[0]),int(e[-1]);iv=ir[a:b+1];rv=red[a:b+1];fv=force[a:b+1];yv=label[a:b+1]
                if len(iv)<8 or len(rv)<8:
                    rejected.append([folder.name,data_path.name,group,'source_too_short']);continue
                values=(iv,rv,fv,yv,s,e)
                for k,v in zip(fields,values):parts[k].append(v)
                forces.append(np.mean(fv));labels.append(np.mean(yv));people.append(sid)
                features.append(native.compute_phys_features_from_beats(iv,rv,s,e,fs=100,low=.5,high=5.,order=3))
                provenance.append({'row_id':len(people)-1,'subject':sid,'subject_folder':folder.name,'session':data_path.name.split('_')[0],
                    'data_file':data_path.relative_to(ROOT).as_posix(),'index_file':index_path.relative_to(ROOT).as_posix(),
                    'beat_group':group,'sample_start':a,'sample_end_inclusive':b,'n_beats':4,'n_points':len(iv)})
            for p in (data_path,index_path):files.append({'path':p.relative_to(ROOT).as_posix(),'sha256':sha256(p)})
        print(f'WF raw sessions processed: subject {sid:02d}',flush=True)
    segments={k:np.array(v,dtype=object) for k,v in parts.items()}
    segments.update(contact_force_mean=np.asarray(forces,dtype=np.float32),SpO2_mean=np.asarray(labels,dtype=np.float32),Sub=np.asarray(people,dtype=np.int64))
    arrays={k:segments[k].astype(np.float64) for k in ('contact_force_mean','SpO2_mean')}
    arrays['Sub']=segments['Sub']
    arrays['phys_feat_segments']=np.stack(features).astype(np.float32)
    # Segment arrays are checked in memory, not duplicated as a large NPZ file.
    pd.DataFrame(provenance).to_csv(output/'wf_sample_provenance.csv',index=False)
    return arrays,files,{'segments':segments,'invalid_groups':rejected,'beats_per_sample':4,
        'pressure_transform':'float32(Pressure) * 0.00980665, matching the supplied original loader gf-to-N conversion',
        'filter_fs_hz':100,'filter_fs_scope':'frozen native feature convention, not a new inference from timestamps'}

def compare_array(actual,expected,name):
    if actual.shape!=expected.shape or actual.dtype!=expected.dtype:
        raise AssertionError(f'Shape/dtype changed for {name}: {actual.shape}/{actual.dtype} != {expected.shape}/{expected.dtype}')
    if actual.dtype==object:
        for i,(a,b) in enumerate(zip(actual,expected)):np.testing.assert_array_equal(a,b,err_msg=f'{name}[{i}]')
    else:np.testing.assert_array_equal(actual,expected,err_msg=name)

def preprocess(dataset,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    arrays,source_files,extra=build_cf() if dataset=='cf' else build_wf(output)
    reference=ROOT/'reference'/f'{dataset}_legacy_features.npz'
    manifest=json.loads((ROOT/'reference/inputs.json').read_text(encoding='utf-8'))
    for key,expected in manifest['prepared'][dataset].items():
        if array_fingerprint(arrays[key],key)!=expected:
            raise AssertionError('Rebuilt model input changed: '+key)
    legacy_differences={}
    with np.load(reference,allow_pickle=False) as old:
        for key in old.files:
            if dataset=='cf' and key=='phys_feat_segments':
                # The archived cache cannot be regenerated bitwise by the supplied
                # original extraction source in either historical or clean envs.
                # Keep the cache as a reference; never silently substitute it for
                # the newly extracted inputs or fit preprocessing to its values.
                compare_array(arrays[key][:,[1,3]],old[key][:,[1,3]],'CF DC columns')
                legacy_differences={name:{'exact':bool(np.array_equal(arrays[key][:,j],old[key][:,j])),
                    'n_different':int(np.count_nonzero(arrays[key][:,j]!=old[key][:,j])),
                    'max_absolute_difference':float(np.max(np.abs(arrays[key][:,j].astype(float)-old[key][:,j].astype(float))))}
                    for j,name in enumerate(['ACir','DCir','ACred','DCred','R'])}
            else:compare_array(arrays[key],old[key],key)
    segments_equal=None
    if dataset=='wf':
        for key,expected in manifest['wf_source_segments'].items():
            if array_fingerprint(extra['segments'][key],key)!=expected:
                raise AssertionError('Source segment reconstruction changed: '+key)
        segments_equal=True;extra.pop('segments')
    destination=output/f'{dataset}_features.npz'
    # Reference key order makes the data container reproducible as well as its arrays.
    np.savez(destination,**{k:arrays[k] for k in manifest['feature_order'][dataset]})
    if dataset=='cf':
        pd.DataFrame({'row_id':np.arange(len(arrays['Sub'])),'MAT_row_1based':np.arange(1,len(arrays['Sub'])+1),
            'subject':arrays['Sub'],'force_N':arrays['contact_force_mean'],'SpO2':arrays['SpO2_mean'],
            'source':'data/raw/cf/data_5s.mat','n_points':1250}).to_csv(output/'cf_sample_provenance.csv',index=False)
    report={'dataset':dataset,'n_samples':len(arrays['Sub']),'n_subjects':len(np.unique(arrays['Sub'])),
        'all_input_arrays_bitwise_equal':not legacy_differences or all(v['exact'] for v in legacy_differences.values()),
        'legacy_feature_differences':legacy_differences,'all_source_segment_arrays_bitwise_equal':segments_equal,
        'source_files':source_files,'feature_file':str(destination),'feature_sha256':sha256(destination),
        'reference_feature_sha256':sha256(reference),'new_sample_screening':False,'details':extra,
        'scope':'CF starts at supplied five-second MATLAB slices; WF starts at released preprocessed session CSV and beat annotations'}
    save_json(output/f'{dataset}_preprocessing.json',report)
    print(f'PASS {dataset}: {len(arrays["Sub"])} samples rebuilt; legacy feature differences={legacy_differences}',flush=True)
    return destination

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['cf','wf'],required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();preprocess(a.dataset,a.out)
