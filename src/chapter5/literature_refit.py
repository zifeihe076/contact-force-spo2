# literature_refit.py
from contextlib import contextmanager


import branch_refit as refit
import literature_grid as lg


from literature_run import patched_runner




@contextmanager
def patched_refit():
    original_grid = refit.grid


    with patched_runner():
        try:
            refit.grid = lg.grid
            yield


        finally:
            refit.grid = original_grid

def main():
    with patched_refit():
        refit.main()




if __name__ == "__main__":
    main()




# Same CLI and output schema as branch_refit.py.
# Reuses saved literature parameters, epochs and splits.
# Patches both branch_run.grid and branch_refit.grid.
# Reuses literature_fit through branch_run.fit_once.
# Seeds 2027/2028 are refitted without additional tuning.
# No permanent changes to existing modules.
# Temporary patches are not thread-safe.
# Code has not been execution-tested.
