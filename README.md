# Physics-guided contact-force correction for static SpO2 estimation

> **Release upload pending:** Current source, report and aggregate results are published. The complete final ZIP has passed local validation but is not attached yet. The November 30 release is historical and does not reproduce the adopted final model.

Zifei He, Department of Electrical and Computer Engineering, Rutgers University. ECE 532 final project, December 2026.

**Current model:** 339 parameters, measured force enters optical-ratio correction only, and no output residual branch. This release supersedes the November 30 progress-review implementation. The historical release remains available, but its weights and scores describe a different model.

## Results and scope

Nine participants, 1,620 five-second windows, 15 controlled force levels from 0.2 to 3.0 N, nine outer leave-one-subject-out folds and three neural seeds. Metrics are computed per seed and participant, averaged over seeds within participant, then equally over participants. Predictions are not ensembled before scoring. Errors are SpO2 percentage points.

| Method | MAE | RMSE |
|---|---:|---:|
| Proposed R correction | **0.4229** | 0.6005 |
| Matched no-force architecture | 0.5134 | 0.6217 |
| Force-only MLP | 0.4901 | 0.5301 |
| Training-mean constant | 0.5281 | 0.5527 |
| Training-median constant | 0.5111 | 0.7528 |
| AC/DC SVR adaptation | 0.4963 | 0.5965 |
| Optical-feature GPR adaptation | 0.5001 | 0.5395 |
| FFT/RMS kNN adaptation | 0.5158 | 0.5517 |
| DCT adaptation | 0.5218 | 0.5528 |
| FCN adaptation | 0.5236 | 0.5525 |

The proposed model lowers MAE by 17.6% versus matched no-force and 13.7% versus force-only MLP. All nine participants improve seed-averaged MAE against both controls. RMSE is not uniformly improved. The evidence concerns **static, highly stable controlled contact** with reference saturation concentrated at 95–97%. It does not establish dynamic-wear performance, physiological causal identification, or clinical accuracy. Optical methods are adaptations on this dataset, not scores quoted from their publications. The unconstrained R+F MLP and older residual model are not current report comparisons.

## Download the complete reproduction package

Download `Contact_Force_SpO2_Final_2026-12-17.zip` and its SHA-256 file from the [final-report release](https://github.com/zifeihe076/contact-force-spo2/releases/tag/final-report-2026-12-17). The ZIP contains all source, raw CF MAT data, prepared inputs, checkpoints, saved baseline artifacts, final report, plot inputs, tests, measured runs and deterministic fault/repair traces. Extract it and enter `Contact_Force_SpO2_Final_2026-12-17`.

The Git source tree provides code, documentation, configurations, report and aggregate results. **Git clone alone does not include the large data/checkpoint/trace payload.** Run evaluation inside the complete ZIP, or overlay its contents on a source checkout. No thesis, WF-PPG data, offline wheelhouse or conversation evidence bundle is included.

## Setup and the four course commands

Windows x64 and Python 3.11 are the validated platform. Install locked dependencies once, then run from the package root. Network is required only for installation/download, not evaluation. No GPU or paid API is needed.

```powershell
py -3.11 bootstrap.py
.\.venv\Scripts\Activate.ps1
python -m pip check
pytest -q
python -m src.run --config config/smoke.yaml --device cpu
python -m src.evaluate --config config/cpu.yaml --device cpu
python -m utilities.verification.validate --strict experiments/receipt.json
```

Each invocation creates a fresh run folder. The CPU configuration replays all 54 proposed/matched-no-force checkpoints and 9,720 test predictions, verifies saved labels, splits, normalization and predictions, then runs the proposed model through clean input and eight injected faults in gate-only and authenticated-cache-repair modes. Receipt validation checks the selected checkpoint hashes and recorded policy invariants. `experiments/receipt.json` and `experiments/compute.json` always identify the latest completed run.

The saved complete CPU evaluation took **18.98 seconds** and **507.09 MiB** sampled peak process-tree RSS on four CPU slots. It used cached features and saved weights. Raw preprocessing and optional retraining are separate. Timing depends on hardware. Tests passed **142 cases**, with one Windows symlink-permission skip.

## Rebuild features from raw CF data

```powershell
python project/ppg_repro_lite/src/preprocess.py --dataset cf --out experiments/raw_rebuild
```

This rebuilds every original five-second segment without screening. Sampling is 250 Hz. A 0.5–5 Hz bandpass is applied within each segment, AC is peak-mean minus valley-mean with a peak-to-peak fallback, DC is the raw mean, and R is the ratio of normalized red/IR amplitudes. The rebuilt feature container was verified to match the adopted `project/repro_lite_full_validation/prepared/cf_features.npz` SHA-256 exactly. Historical pre-rebuild AC/R caches are retained only where needed as preprocessing references and are not substituted into the current model.

## Optional unchanged training

The graded CPU path uses verified replay, not retraining. To repeat the adopted nested training, use a fresh destination:

```powershell
python -m src.retrain --config config/training.json --core project/force_core_optimization_2026-12-07/native_core.py --out experiments/retrained_current
```

The original runner retains 339 parameters, the four-candidate grid, participant-separated inner selection, seed-2026 tuning, fixed settings/epoch refits for seeds 2027/2028, SmoothL1 objective and optional normalized force-change penalty. No scientific implementation or tuning budget was changed for this release. The stored training reproduction previously matched the historical adopted-model predictions. This packaging validation reruns inference, not nested training.

## Report, figures and optical baselines

- Final PDF: `report/Physics-guided contact-force correction for static SpO2 estimation - Zifei He.pdf`.
- LaTeX and all figure assets: `project/final_report_cf_2026-12-14/overleaf/`, main file `report.tex`.
- Primary comparison tables: `results/accuracy.csv` and `results/controls.csv`.
- Participant/force/CDF plot data: `results/` and `project/final_report_outline_cf_2026-12-14/figures/`.
- Exact optical-adaptation source, trained models, predictions, split validators and settings: `project/cf_literature_comparison_2026-12-08/` and `project/cf_recent_methods_2026-12-08/`. Read `BASELINES.md` for portable commands and implementation differences.

Some helper modules retain legacy names starting with `wf_`. They are shared Python model/feature utilities used by the CF code. Their names do not mean that WF-PPG data or results are part of this release. Original measured-study metadata is kept for provenance and may contain old workspace paths. The portable loader remaps these paths under the extracted root while enforcing the original hashes.

## Verification, decisions and limitations

Two independent executable checks verify input/source evidence and model identity, with a finite 90–100% output requirement. Failure causes deferral. Authenticated-cache restoration may recover known original evidence and must pass all checks again. It does not infer a genuinely missing measurement. The invariant is that every released value passed all final checks, and deferred cases contain no prediction.

Fault traces separate policy behavior from scientific MAE/RMSE. Under missing force, all 4,860 gate-only attempts defer. Clean attempts all release. Verified restoration releases all missing-force attempts, while model-hash mismatch remains deferred. Attempts reuse 1,620 windows across three seeds and are not independent acquisitions.

`evidence/`, the receipt, compute record, source manifests and `VALIDATION.md` identify measured executions. The small cohort, narrow saturation range, repeated exported force-label profiles and prior model exploration limit interpretation. Subject-separated validation does not remove force-correlated label structure. A1–A3 interface concepts are documented in `COURSE_INTERFACE.md`. This is an individual project, so a team contributions file is not applicable.
