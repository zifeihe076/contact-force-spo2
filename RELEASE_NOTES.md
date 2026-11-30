# CF-controlled progress review — November 30, 2026

Complete self-contained reproduction archive for the ECE 532 progress review. The author has explicitly authorized public distribution of the self-collected CF data and weights.

## Downloads

- `CF_Progress_Review_2026-11-30.zip`: source, original CF MAT export, prepared features, 108 checkpoints, reference artifacts, six-model results, figures, executable checks, fault/repair traces, receipts, locked dependencies and Chinese instructions.
- `CF_Progress_Review_2026-11-30.zip.sha256`: archive integrity checksum.
- `Project_Progress_Review_Zifei_He.pdf`: three-page English progress report.

Extract the ZIP and enter `CF_Progress_Review_Submission_2026-11-30`. Follow `README.md` or `复现说明.md` to install the Python 3.11 environment and run the four course commands. No GPU, paid API or network is required after downloading materials and installing dependencies. The original thesis and WF-PPG dataset are excluded.

## Validation and results

128 tests and all four course reproduction commands passed, including a separate extracted path containing Chinese characters and spaces. The full CPU path took approximately 66 seconds and 714 MiB sampled peak process-tree RSS on the validated Windows environment.

| Model | Subject-macro MAE (pp) | Subject-macro RMSE (pp) |
|---|---:|---:|
| Full physics-guided | 0.4263 | 0.5122 |
| Same-input direct-fusion MLP | 0.5052 | 0.5477 |
| PPG only | 0.5165 | 0.5495 |
| Force-only MLP | 0.4901 | 0.5301 |
| Training-mean constant | 0.5281 | 0.5527 |
| Training-median constant | 0.5111 | 0.7528 |

The structured model improves average error and force-related drift in this nine-subject cohort. Worst force-bin MAE does not improve. The narrow 95–97% saturation range and prior exploratory model selection limit the claim; these results do not isolate every physical component or establish a population causal effect or clinical accuracy.

No model settings or experimental results were changed for publication. Documentation was updated to reflect the author's public-release authorization. `MANIFEST.sha256`, `protocol.json` and the offline source bundle record the tested artifacts and frozen model implementation.
