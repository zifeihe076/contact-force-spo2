# Copied from the existing Chrome ChatGPT coding conversation.
import argparse
import re
from pathlib import Path
PATTERNS={'fontsize':rb'(?<!\w)fontsize=10(?![\w.])','labelsize':rb'(?<!\w)labelsize=10(?![\w.])'}
def patch(data):
    counts={}
    for name,pattern in PATTERNS.items():
        data,count=re.subn(pattern,name.encode('ascii')+b'=7',data)
        if count==0:raise ValueError(f'No matches for {name}=10')
        counts[name]=count
    return data,counts
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--src',type=Path,required=True);parser.add_argument('--dst',type=Path,required=True);args=parser.parse_args()
    if args.src.resolve()==args.dst.resolve():raise ValueError('Source and destination must differ')
    original=args.src.read_bytes();patched,counts=patch(original)
    assert len(original)-len(patched)==sum(counts.values())
    args.dst.parent.mkdir(parents=True,exist_ok=True)
    with args.dst.open('xb') as f:f.write(patched)
    for name,count in counts.items():print(f'{name}=10 -> {name}=7: {count} replacements')
    print(f'Saved: {args.dst}')
if __name__=='__main__':main()
