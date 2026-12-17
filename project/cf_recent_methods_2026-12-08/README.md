# Recent published-method adaptations on CF-controlled data

This extension compares the frozen Chapter 5 Full model against two compact neural waveform models and a feature/GPR model. The preceding classic literature comparison remains unchanged in `../cf_literature_comparison_2026-12-08/`.

Read `PROTOCOL.md` for settings and implementation differences. The final `RESULTS.md` and `comparison/` describe the measured outcome after all runs complete. This workspace extension is not a standalone raw-data release.

## Inputs and methods

- Same 1,620 five-second windows from nine people, frozen NPZ, nine outer LOSO folds and three participant-separated inner folds. No new sample screening.
- FCN and DCT: the published compact network strategy, with layer configurations checked against the authors' linked MEDVSE predecessor code. Adapted to red/IR, five-second windows at 30 Hz and PyTorch. FCN has 8,969 trainable parameters in this implementation. Do not substitute the paper's nominal parameter count for this measured count.
- GPR: 82 declared optical statistics, derivatives, spectral and timing features. Training-only scaling and F-score selection. Four candidates combine 11/all features and RBF/Matern-1.5 kernels. Kernel parameters fit training marginal likelihood. This is a strategy adaptation, not the paper's exact 107-feature, ReliefF, VMD and 32-second pipeline.
- Each new method has four candidates. Neural hyperparameters are selected at seed 2026, followed by three outer refits at seeds 2026-2028. GPR is deterministic. Equal-person MAE/RMSE are the primary errors. Early stopping, feature selection, target normalization and hyperparameter selection never use held-out people.
- Existing Full controls use their frozen architecture, objectives and seed-specific settings. Common candidate allowance, splits and epoch cap do not imply identical objectives, seeds used for selection, optimizer steps or compute between model families. Differences are explicit in the protocol.

## Reproduction

Run from `D:/COURSE WORK/MML` using the existing locked environment. No package installation or network access is needed by the experiments. Use new output directories. The commands below train the new methods from scratch and replay each saved model during the run.

```powershell
$py='project/repro_lite_env/Scripts/python.exe'
$study='project/cf_recent_methods_2026-12-08'
$cf='project/cf_progress_review'
$prior='project/wf_literature_comparison_2026-12-08'
$adapter='project/cf_literature_comparison_2026-12-08/code'
$npz="$cf/prepared/cf_features.npz"
$splits="$cf/experiments/comparison/reference_fold_assignments.csv"
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH=@((Resolve-Path $study).Path,(Resolve-Path $adapter).Path,(Resolve-Path $prior).Path) -join ';'

& $py -m unittest discover -s $study -p 'test*.py' -v
& $py "$study/smoke_recent.py" --npz $npz
& $py "$study/recent_run.py" --npz $npz --splits $splits --model FCN --out "$study/replay/FCN"
& $py "$study/recent_run.py" --npz $npz --splits $splits --model DCT --out "$study/replay/DCT"
& $py "$study/run_gpr.py" --npz $npz --splits $splits --out "$study/replay/GPR"
& $py "$study/merge_recent.py" --fcn "$study/replay/FCN" --dct "$study/replay/DCT" --gpr "$study/replay/GPR" --controls "$cf/experiments/comparison" --npz $npz --out "$study/replay/comparison"
& $py "$study/plot_recent.py" --csv "$study/replay/comparison/model_comparison.csv" --out "$study/replay/figures"
```

To regenerate only the figures/summary, point the last two commands at the measured `runs/FCN`, `runs/DCT` and `runs/GPR`, and choose fresh comparison/figure destinations. No neural retraining is performed by merging or plotting.

## Files and checks

- `recent_data.py`, `recent_features.py`, `recent_models.py`, `recent_fit.py`: shared loader, declared features, two neural architectures and training safeguards.
- `recent_run.py`, `recent_gpr.py`, `run_gpr.py`: exact-split experiment runners.
- `test_recent.py`, `test_merge_recent.py`, `smoke_recent.py`: transform, normalization, leakage, seed aggregation, serialization, label/subject parity and synthetic GPR checks.
- `runs/`: saved models, predictions before/after clipping, training/test metrics, inner validation scores, selected settings and optimized kernels/features.
- `comparison/`, `figures/`: matched-support metrics and English scientific figures. The same colors represent MAE and RMSE across methods.
- `frozen_inputs.csv`, `frozen_verification.csv`, `provenance.json`, `code_manifest.json`, `environment.txt`, `COMPLETE.json`: preservation and execution evidence.

All new experimental Python was generated inline in the existing Chrome ChatGPT conversation. Prompts were short English messages typed character by character. No local files were uploaded and no code files were downloaded. Shared prior comparator, split validator and auditor modules are reused unchanged.

Process exception: four of the eighteen submitted prompts exceed the three-sentence limit. All satisfy the 200-character limit. Exact prompts and the exception are retained in `provenance.json`, with the same disclosure in `RESULTS.md` and `COMPLETE.json`.

## References

1. T. Samavati, M. Farvardin and A. Ghaffari. *Parameter-Efficient Deep Learning Models for Vital Sign Estimation From PPG*. Healthcare Technology Letters 13:e70083, 2026. [Published paper](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/htl2.70083).
2. Authors' linked [MEDVSE architecture source](https://github.com/MahdiFarvardin/MEDVSE/blob/cdab0a926021338b37a58f18d6f84adeb845a4ea/Code/models/models.py), MIT-licensed predecessor implementation. Its 2022 commit and the 2026 publication are distinguished in this study.
3. M. N. I. Shuzan et al. *Machine Learning-Based Respiration Rate and Blood Oxygen Saturation Estimation Using Photoplethysmogram Signals*. Bioengineering 10(2):167, 2023. [Published paper](https://www.mdpi.com/2306-5354/10/2/167).
