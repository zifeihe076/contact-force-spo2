# Optical adaptations and contribution controls

The primary tables are `results/accuracy.csv` and `results/controls.csv`. They identify the current proposed model and its declared comparisons. Full measured-study folders preserve original training/selection evidence, and some historical comparison files refer to an earlier Full model. Those historical Full rows are not the current proposed-model scores.

## Optical-only adaptations

| Adaptation | Inputs and implementation | Saved run |
|---|---|---|
| Ogawa-style SVR | Four red/IR AC/DC features, train-only scaling, four candidates | `project/cf_literature_comparison_2026-12-08/literature_runs` |
| Badiola-style kNN | FFT/RMS optical ratios, distance weighting, four candidates | same |
| Shuzan-style GPR | 82 optical descriptors, training-only selection/scaling, four candidates | `project/cf_recent_methods_2026-12-08/runs/GPR` |
| Samavati-style DCT/FCN | Two-channel five-second inputs resampled to 30 Hz, compact adapted networks | `project/cf_recent_methods_2026-12-08/runs/DCT` and `runs/FCN` |

All use the same 1,620 windows and participant-disjoint outer/inner partitions. The neural adaptations use three refit seeds. Candidate grids and selection/training objectives differ across method families. The report does not claim identical optimization or exact reproduction of the original publications.

The complete release contains saved optical models, test predictions, per-person metrics, training records and settings. The bounded course command replays the current main/no-force model and its policy. Optical-baseline results are supplied as frozen cached artifacts. The following optional commands repeat their original fitting, using fresh outputs. Run from the extracted root after activating the environment:

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONPATH=@((Resolve-Path 'project/cf_recent_methods_2026-12-08').Path,(Resolve-Path 'project/cf_literature_comparison_2026-12-08/code').Path,(Resolve-Path 'project/wf_literature_comparison_2026-12-08').Path) -join [IO.Path]::PathSeparator
$npz='project/repro_lite_full_validation/prepared/cf_features.npz'
$splits='project/repro_lite_full_validation/runs/cf/full/seed_2026/fold_assignments.csv'
python project/cf_literature_comparison_2026-12-08/code/train_cf.py --npz $npz --features project/cf_literature_comparison_2026-12-08/prepared/lit_features.csv --splits $splits --out experiments/classical_refit
python project/cf_recent_methods_2026-12-08/recent_run.py --npz $npz --splits $splits --model FCN --out experiments/fcn_refit
python project/cf_recent_methods_2026-12-08/recent_run.py --npz $npz --splits $splits --model DCT --out experiments/dct_refit
python project/cf_recent_methods_2026-12-08/run_gpr.py --npz $npz --splits $splits --out experiments/gpr_refit
```

The classical runner also retains auxiliary OLS calibration comparisons. These are not extra independent studies in the final paper. Current packaging validation verifies preserved evidence and the current main-model replay. It does not rerun optional baseline or nested training.

## Contribution controls

The matched no-force model retains the 339-parameter architecture and training protocol, substituting outer/inner training-mean force. Both models are independently restored and evaluated by `src/current_replay.py`. The standalone force-only MLP, constants and their archived metrics remain fixed. Force-only MLP uses no optical inputs or R/physical branch and is not capacity- or objective-matched. Its weights are under `project/cf_progress_review/weights/cf/force`.

## Rebuild the six scientific plots

```powershell
python project/final_report_cf_2026-12-14/code/readable_plots_7pt.py --accuracy results/accuracy.csv --ablation results/controls.csv --person project/final_report_outline_cf_2026-12-14/figures/diagnostics/per_person_metrics.csv --force project/final_report_outline_cf_2026-12-14/figures/diagnostics/force_macro_metrics.csv --cdf project/final_report_outline_cf_2026-12-14/figures/diagnostics/weighted_error_cdf.csv --gate project/final_report_outline_cf_2026-12-14/figures/gate/gate_plot_data.csv --out experiments/rebuilt_figures
```

This changes no model, sample selection or scores. Diagram sources and acquisition imagery are in the LaTeX directory. Reference entries in `report_references.tex` give the published sources and implementation context.
