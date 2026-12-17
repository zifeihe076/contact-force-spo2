# literature_run.py
from contextlib import contextmanager


import branch_run as br
import branch_fit as bf
import literature_fit as lf
import literature_grid as lg




@contextmanager
def patched_runner():
    patches = [
        (br, "fit_once", lf.fit_once),
        (bf, "fit_once", lf.fit_once),
        (br, "grid", lg.grid)
    ]


    previous = []

    # Preserve the original fit implementation to avoid recursion.
    original_fit = bf.fit_once
    patches = [(m, k, v) for m, k, v in patches if m is not bf]


    try:
        for module, name, replacement in patches:
            previous.append((module, name, getattr(module, name)))
            setattr(module, name, replacement)


        yield


    finally:
        for module, name, original in reversed(previous):
            setattr(module, name, original)


        assert bf.fit_once is original_fit

def main():
    with patched_runner():
        br.main()




if __name__ == "__main__":
    main()




# Same CLI and output schema as branch_run.py.
# Uses literature_grid for nested hyperparameter selection.
# Patches the runner's imported fit_once, not branch_fit.fit_once,
# because literature_fit delegates to branch_fit.fit_once.
# Assumes branch_run imports fit_once and grid directly.
# Original functions are restored after exceptions.
# Controller checkpoint serialization is not added here.
# Code has not been execution-tested.
