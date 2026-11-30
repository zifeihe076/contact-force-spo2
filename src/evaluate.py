import subprocess
import sys
from pathlib import Path

def main():
    args = sys.argv[1:]
    src_dir = Path(__file__).resolve().parent
    if any(arg == "--config" or arg.startswith("--config=") for arg in args):
        if not __package__:
            sys.path.insert(0, str(src_dir.parent))
        from src.run import main as run_main
        run_main()
        return 0
    return subprocess.call([sys.executable, str(src_dir / "evaluate_baseline.py"), *args])

if __name__ == "__main__":
    sys.exit(main())
