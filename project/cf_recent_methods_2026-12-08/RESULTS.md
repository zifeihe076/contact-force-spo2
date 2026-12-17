# Recent optical-method adaptations versus the frozen CF Full model

The unchanged Full model has lower average MAE and RMSE than the three newly evaluated optical-method adaptations. This extends the classic-method comparison with compact neural waveform models and a richer feature/GPR baseline. It supports the Full model in this static cohort, without establishing superiority over every implementation of the source methods.

## Measured results

All models are evaluated on the same 1,620 five-second windows from nine people using the exact frozen outer LOSO and three inner participant folds. No row is newly excluded. Errors are SpO2 percentage points. Neural metrics are averaged across seeds within person and then equally across people. GPR is deterministic.

| Model | Force used | MAE | RMSE | Full MAE reduction |
|---|---|---:|---:|---:|
| **Frozen Full physics-guided model** | Yes | **0.426293** | **0.512245** | - |
| Matched No-force | Training-mean force only | 0.516495 | 0.549499 | 17.46% |
| FCN adaptation, 2026 paper | No | 0.523556 | 0.552488 | 18.58% |
| DCT adaptation, 2026 paper | No | 0.521811 | 0.552836 | 18.31% |
| Feature/GPR strategy adaptation, 2023 paper | No | 0.500056 | 0.539467 | 14.75% |
| Same-input direct-fusion MLP | Yes | 0.505151 | 0.547720 | 15.61% |
| Standalone force-only MLP | Force only | 0.490094 | 0.530109 | 13.02% |
| Training-mean constant | No | 0.528148 | 0.552659 | 19.29% |
| Training-median constant | No | 0.511111 | 0.752773 | 16.59% |

Relative reduction is 100 x (comparator MAE - Full MAE) / comparator MAE. It is a relative error reduction, not a change in physiological saturation. The mean absolute reduction relative to the three new methods is 0.074-0.097 percentage points.

![Compact recent-method comparison](figures/recent_comparison.png)

## Paired-person evidence

Positive values below favor Full. These intervals use 10,000 paired-person bootstrap draws, seed 2026, conditional on the evaluated training seeds. They are exploratory, unadjusted for multiple comparisons and prior development, and do not replace independent validation.

| Comparator | Comparator MAE minus Full MAE | 95% interval | People favoring Full |
|---|---:|---:|---:|
| FCN | 0.097263 | [0.088173, 0.106003] | 9/9 |
| DCT | 0.095518 | [0.087361, 0.103298] | 9/9 |
| Feature/GPR | 0.073763 | [0.065304, 0.082646] | 9/9 |
| Matched No-force | 0.090202 | [0.083548, 0.096616] | 9/9 |

The Full-versus-No-force contrast addresses the use of measured force more directly. Comparisons against FCN, DCT and GPR also change features, architecture, normalization and objectives. They cannot attribute the difference solely to force or to a particular physical loss. The existing direct-fusion comparison tests the combined structure/training package. Separate branch/loss ablations are not newly performed here.

## What was implemented

The neural comparison follows the compact FCN/DCT strategy in Samavati et al. (2026). Layer configurations were checked against the authors' linked MEDVSE predecessor implementation. The port has 8,969 FCN parameters and 3,279 DCT parameters. It uses red/IR rather than camera RGB, five rather than ten seconds, 30 Hz resampling, and an explicit temporal DCT. This is a declared adaptation of the architecture version and framework, not an exact reproduction of the paper's nominal parameter counts or evaluation. [Published paper](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/htl2.70083), [author architecture code](https://github.com/MahdiFarvardin/MEDVSE/blob/cdab0a926021338b37a58f18d6f84adeb845a4ea/Code/models/models.py).

Both networks standardize each channel over time, which removes absolute DC and per-channel amplitude scale. The DCT model retains temporal bins 3:100, corresponding to 0.3-9.9 Hz here. Neither receives force or handcrafted R. The source-inspired normalization is part of these comparator definitions and is not applied to Full.

The feature/GPR comparison follows Shuzan et al.'s feature-selection/GPR strategy, with 82 declared waveform, derivative, cardiac-spectrum and timing features across red and IR. It uses training-only F-score selection rather than claiming equivalence to the paper's MATLAB ReliefF, and does not reproduce its 107-feature, VMD or 32-second pipeline. All nine folds selected the all-82-feature Matern-1.5 candidate. [Published paper](https://www.mdpi.com/2306-5354/10/2/167).

Each new method has four inner candidates. Neural learning rates are 0.001/0.003, weight decays 0.001/0.01, batch size 128, MSE training, a 240-epoch cap, first eligible checkpoint at epoch 31 and patience 25. Candidate selection uses equal-person MAE+RMSE. Epoch selection uses inner RMSE. Selected epochs range from 41-67 for FCN and 42-100 for DCT. Hyperparameters are selected at seed 2026, followed by outer refits at seeds 2026-2028, as with the existing direct-fusion control. The frozen Full model has its original objectives and seed-specific settings. Candidate allowance and subject splits are shared, while objectives, optimizer updates and selection-seed policies across model families are explicitly different.

GPR evaluates 11/all features with RBF/Matern-1.5 kernels. Initial length scale is the square root of the selected dimension to avoid near-diagonal starting kernels. Training marginal-likelihood fitting uses no random restarts. All transformations and feature ranks are learned using training rows only.

## Interpretation

The new neural models remain close to the training-mean constant in both MAE and RMSE. Increasing model sophistication therefore does not automatically produce useful predictive information in this small, narrow-range cohort. Their short-window adaptation and channel standardization can also limit transferable optical information. These results do not show that the original published networks generally perform poorly.

GPR improves over the mean constant, with training MAE 0.475980 and test MAE 0.500056. Its modest gap of 0.024076 gives no indication of extreme training memorization in this run. Full remains better on the primary averages. This does not establish optimality of either method over all feature pipelines, kernels or tuning budgets.

The defensible project conclusion is: **under the evaluated static CF-controlled protocol, the physics-guided force model improves average SpO2 estimation over its matched No-force model and the evaluated conventional and recent optical-method adaptations.**

The dataset contains only nine people, predominantly 95-97% reference saturation, and similar force-label profiles across subjects. Independently collected labels have been confirmed by the author. Shared protocols still limit the interpretation of LOSO. These results do not establish hypoxia accuracy, a population causal effect, clinical accuracy, or daily-wear generalization. They do not change the weaker force-specific WF-PPG evidence.

The preserved force-drift analysis also remains relevant. Full reduces force-bin bias range, but its worst-bin MAE is 0.955051 versus No-force's 0.927904. Average improvement does not imply improvement at every force level.

## Verification and audit correction

- 54 new neural checkpoints and nine GPR estimators, with 324 inner fits and 63 outer refits.
- Neural saved-weight replay passes for all 108 training/test partitions. GPR serialization replay checks raw and clipped predictions on its 18 partitions.
- All nine compared methods have identical row, subject and float32-restored reference-label coverage on all 1,620 windows.
- Twenty-two unit tests pass. The real-data loading/feature smoke check and all four synthetic GPR candidates also pass, including poisoned held-out label checks.
- No new model's test prediction is changed by the 90-100 clipping bounds.
- All 478 recorded pre-existing files remain unchanged. No existing model was retrained or retuned.

The inherited control table contains inconsistent auxiliary raw predictions for the two constants: the column holds Full's values instead of the constant outputs. The new merger rejects those 9,720 finite auxiliary entries and records them in `comparison/rejected_control_raw.csv`. Their saved bounded predictions, labels and all primary metrics are retained. Missing raw values are not reconstructed. New literature-model clipping inconsistencies still fail the audit. The preliminary aggregation before this diagnostic correction is retained under `audit_history/`, and its primary metrics agree with the corrected comparison.

See `README.md` for commands, `PROTOCOL.md` for fixed choices, `comparison/` for the final tables, `figures/` for PNG/PDF figures, and `runs/` for models, predictions, tuning and replay evidence. The earlier classic-method comparison is preserved separately in `../cf_literature_comparison_2026-12-08/`.

## Coding-process deviation

All 18 submitted prompts were English, at most 200 characters, and typed character by character. Prompts 5, 6, 8 and 16 contain four sentence-like units and exceed the requested three-sentence limit. This format deviation is explicitly recorded in `provenance.json` and `COMPLETE.json`. It does not change the numerical results or their scientific checks. The experiment is complete with this process exception, rather than fully compliant with every requested prompt-format constraint.
