# CF-controlled ablation and literature comparison

This study adds selected published optical-method adaptations to the current reproducible CF progress-review comparison. It preserves all existing model settings and measured runs. Read `RESULTS.md` for the scientific interpretation.

## Files

- `PROTOCOL.md`: protocol frozen before the new fits.
- `prepare_cf.py`: Chrome-generated adapter from the frozen CF NPZ to FFT/RMS features. All 1,620 rows remain valid.
- `adapt_cf.py`: Chrome-generated, byte-preserving derivation of the earlier trainer and auditor. It changes only standalone `85.` bounds to CF's native `90.`. Seven trainer occurrences and one auditor occurrence are replaced.
- `code/`: derived trainer/auditor and source/output hashes.
- `prepared/`: literature features, person coverage and extraction summary.
- `literature_runs/`: 45 estimators, raw/bounded predictions, frozen split assignments, inner scores and replay hashes.
- `comparison/`: eleven-model tables, paired-person intervals and English figures.
- `audit/`: row/subject/label parity, clipping, pooled and centered-error diagnostics.
- `tests_*.log`, `provenance.json`, `frozen_verification.csv`, `code_manifest.json`, `COMPLETE.json`: checks and traceability.

Existing neural weights and predictions remain in `../cf_progress_review/`. The new directory does not duplicate or retrain them. Shared Chrome-authored feature, comparison and test modules remain in `../wf_literature_comparison_2026-12-08/` and are covered by the frozen manifest. This folder alone is not a standalone raw-data reproduction archive.

## Reproduction in this workspace

Run from `D:/COURSE WORK/MML`. The validated interpreter is `project/repro_lite_env/Scripts/python.exe`. No additional package installation is needed. Use fresh output directories, and do not overwrite measured outputs.

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$py='project/repro_lite_env/Scripts/python.exe'
$study='project/cf_literature_comparison_2026-12-08'
$prior='project/wf_literature_comparison_2026-12-08'
$cf='project/cf_progress_review'
$env:PYTHONPATH=(Resolve-Path $prior).Path

& $py "$study/prepare_cf.py" --npz "$cf/prepared/cf_features.npz" --out "$study/replay_prepared"
& $py "$study/adapt_cf.py" --prior $prior --out "$study/replay_code"
& $py "$study/replay_code/train_cf.py" --npz "$cf/prepared/cf_features.npz" --features "$study/replay_prepared/lit_features.csv" --splits "$cf/experiments/comparison/reference_fold_assignments.csv" --out "$study/replay_runs"
& $py "$prior/compare_lit.py" --runs "$study/replay_runs" --controls "$cf/experiments/comparison" --out "$study/replay_comparison"
& $py "$study/replay_code/audit_cf.py" --runs "$study/replay_runs" --controls "$cf/experiments/comparison" --npz "$cf/prepared/cf_features.npz" --out "$study/replay_audit"
```

Run the synthetic and adapter tests against the measured code:

```powershell
$env:PYTHONPATH=@((Resolve-Path $study).Path,(Resolve-Path "$study/code").Path,(Resolve-Path $prior).Path) -join ';'
& $py -m unittest discover -s $study -p 'test*.py' -v
& $py -m unittest discover -s $prior -p 'test*.py' -v
```

For the existing neural training, raw CF preprocessing and checkpoint replay, follow `../cf_progress_review/README.md`. This extension deliberately uses its exact prepared cache and measurements. It does not repeat neural fitting with newly selected settings.

## Published sources

1. M. Ogawa et al. *Attempt of a novel calibration method of pulse oximetry using support vector machines regression*. IEEE EMBC, 2009, pp. 1485-1488. [Primary record](https://pubmed.ncbi.nlm.nih.gov/19963505/).
2. I. Badiola Aguirregomezcorta et al. *Learning about reflective PPG for SpO2 determination using Machine Learning*. Current Directions in Biomedical Engineering, 7(2), 2021, pp. 33-36. [Primary paper](https://publications.rwth-aachen.de/record/839696/files/839696.pdf).

Implementation differences and study limitations are explicit in `PROTOCOL.md` and `RESULTS.md`. New measured results must not be presented as exact original-paper reproductions.
