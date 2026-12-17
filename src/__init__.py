import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "project"
for name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
if not PROJECT.is_dir():
    raise FileNotFoundError(f"Missing project directory: {PROJECT}")
SKIP_DIRS = {
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".git", ".venv", "venv", "build", "dist", ".ipynb_checkpoints",
}
source_dirs = {PROJECT.resolve()}
for current, dirs, files in os.walk(PROJECT, followlinks=False):
    dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
    if any(name.endswith(".py") for name in files):
        path = Path(current).resolve()
        if not path.is_relative_to(PROJECT.resolve()):
            raise ValueError(f"Source directory escapes project: {path}")
        source_dirs.add(path)
SOURCE_DIRS = sorted(source_dirs, key=lambda p: (len(p.relative_to(PROJECT.resolve()).parts), str(p)))
for path in reversed(SOURCE_DIRS):
    value = str(path)
    if value in sys.path:
        sys.path.remove(value)
    sys.path.insert(0, value)
