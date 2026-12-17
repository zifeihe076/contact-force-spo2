import subprocess
import sys
from pathlib import Path

def run_science(root, out, npz):
    root = Path(root).resolve()
    out = (root / out).resolve()
    npz = (root / npz).resolve()
    plain = root / "artifacts" / "plain"
    baseline = out / "baseline"
    commands = [
        [sys.executable, str(root / "reproduce_results.py"), "--dataset", "cf", "--out", str(baseline)],
        [sys.executable, str(root / "src" / "replay_plain.py"), "--npz", str(npz), "--source", str(plain), "--out", str(out / "plain_replay")],
        [sys.executable, str(root / "src" / "compare_plain.py"), "--baseline", str(baseline / "evaluation"), "--plain", str(plain), "--out", str(out / "comparison")],
    ]
    for cmd in commands:
        subprocess.run(cmd, cwd=root, check=True)
