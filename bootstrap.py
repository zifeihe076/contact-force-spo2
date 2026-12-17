"""Create an isolated Python 3.11 environment and install the locked dependencies.

Windows x64 example: py -3.11 bootstrap.py
Other supported pip platforms may use online wheels, but only Windows x64 was
validated for this archive. No system packages are inherited.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env',type=Path,default=ROOT/'.venv')
    a=p.parse_args()
    if sys.version_info[:2]!=(3,11):raise SystemExit('Use Python 3.11, e.g. py -3.11 bootstrap.py')
    target=a.env.resolve()
    if target.exists():raise SystemExit('Environment path already exists; choose a new --env directory')
    venv.EnvBuilder(with_pip=True,system_site_packages=False).create(target)
    python=target/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    command=[str(python),'-m','pip','install','--disable-pip-version-check']
    command+=['--extra-index-url','https://download.pytorch.org/whl/cpu']
    subprocess.run(command+['-r',str(ROOT/'requirements.lock.txt')],check=True)
    subprocess.run([str(python),'-m','pip','check'],check=True)
    print('Environment ready:',python)
    print("Next: python -m src.run --config config/smoke.yaml --device cpu")

if __name__=='__main__':main()
