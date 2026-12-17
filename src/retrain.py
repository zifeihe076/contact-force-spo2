from src import ROOT
import runpy
import sys

TRAINER = ROOT/"project"/"force_core_optimization_2026-12-07"/"run_mae_physics.py"

def main():
    trainer = TRAINER.resolve(strict=True)
    if not trainer.is_relative_to(ROOT) or not trainer.is_file():
        raise ValueError(f"Invalid trainer path: {trainer}")
    original_argv = sys.argv[:]
    original_path = sys.path[:]
    try:
        sys.argv[0] = str(trainer)
        sys.path.insert(0, str(trainer.parent))
        runpy.run_path(str(trainer), run_name="__main__")
    finally:
        sys.argv[:] = original_argv
        sys.path[:] = original_path

if __name__ == "__main__":
    main()
