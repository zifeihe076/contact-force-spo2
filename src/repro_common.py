"""Portable orchestration helpers. Frozen model code lives in sibling folders."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2026, 2027, 2028)
MODELS = {'full':'branch_full','ppg':'branch_no_force','force':'force_mlp'}

def configure_imports():
    for name in ('force_only','chapter5'):
        sys.path.insert(0,str(ROOT/'src'/name))

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def load_native(dataset):
    name='native_repro_'+dataset
    spec=importlib.util.spec_from_file_location(name,ROOT/'native'/f'{dataset}.py')
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod

def subprocess_env():
    env=os.environ.copy()
    env.update(PYTHONPATH=os.pathsep.join([str(ROOT/'src'),str(ROOT/'src/chapter5'),str(ROOT/'src/force_only')]),
        PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    return env

def environment():
    import importlib.metadata as md
    packages=('numpy','scipy','pandas','scikit-learn','torch','matplotlib','threadpoolctl')
    return {'python':sys.version,'executable':sys.executable,'prefix':sys.prefix,'base_prefix':sys.base_prefix,
        'platform':platform.platform(),'packages':{p:md.version(p) for p in packages},
        'package_locations':{p:str(md.distribution(p).locate_file('')) for p in packages}}

def verify_protocol():
    protocol=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    for filename,expected in protocol['frozen_core_sha256'].items():
        if sha256(ROOT/filename)!=expected:
            raise RuntimeError('Frozen model/training implementation changed: '+filename)
    return protocol

def validate_environment():
    import importlib.metadata as md
    info=environment()
    if sys.version_info[:2]!=(3,11):raise RuntimeError('Use the locked Python 3.11 environment')
    if sys.prefix==sys.base_prefix:raise RuntimeError('Run bootstrap.py and use its virtual-environment Python')
    for package,location in info['package_locations'].items():
        if not Path(location).resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise RuntimeError('Shared system package detected: '+package)
    for line in (ROOT/'requirements.lock.txt').read_text(encoding='utf-8-sig').splitlines():
        if '==' not in line:continue
        name,version=line.strip().split('==',1)
        if md.version(name)!=version:raise RuntimeError('Locked package version differs: '+name)
    info['all_core_packages_in_environment']=True
    info['locked_versions_match']=True
    return info

def array_fingerprint(array,name):
    import numpy as np
    a=np.asarray(array);h=hashlib.sha256()
    h.update(str(a.shape).encode());h.update(a.dtype.str.encode())
    if a.dtype==object:
        dtype=np.int64 if name in ['beat_start_segments','beat_end_segments'] else np.float32
        for row in a:
            v=np.ascontiguousarray(np.asarray(row,dtype=dtype));h.update(str(v.shape).encode());h.update(v.tobytes())
    else:h.update(np.ascontiguousarray(a).tobytes())
    return {'shape':list(a.shape),'dtype':a.dtype.str,'sha256':h.hexdigest()}
