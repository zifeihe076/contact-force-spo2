# CF-controlled: ablation controls and published-method adaptations

The current reproducible Full model has the lowest person-macro MAE and RMSE among the eleven evaluated methods. Its matched No-force comparison supports a contribution from contact force in this cohort. The direct-fusion comparison supports the combined physics-guided architecture and training design. Neither contrast identifies every physical mechanism individually.

## Shared evaluation

All methods use the same 1,620 five-second windows from nine subjects, with no new screening. The nine outer leave-one-subject-out folds and three subject-separated inner folds are frozen. Tunable new methods use four candidates selected only on inner validation. Fixed OLS controls use one candidate. Scaling is fitted on training rows only. There is no held-out subject calibration.

Errors below are SpO2 percentage points, averaged equally across people. Existing neural metrics average seeds 2026-2028 within person. Classical estimators are deterministic and fitted once per outer fold. All methods retain the native CF numerical output range of 90-100. Unclipped new predictions are also saved.

## Existing ablation and diagnostic controls

| Model | What the comparison tests | MAE | RMSE | Full MAE reduction |
|---|---|---:|---:|---:|
| Full physics-guided | Reference model | **0.426293** | **0.512245** | - |
| Matched No-force | Contribution of measured force | 0.516495 | 0.549499 | 17.46% |
| Direct-fusion PPG+force MLP | Combined physical structure/training versus ordinary fusion | 0.505151 | 0.547720 | 15.61% |
| Standalone force-only MLP | Increment beyond force-only prediction | 0.490094 | 0.530109 | 13.02% |
| Training-mean constant | Increment beyond a label-location baseline | 0.528148 | 0.552659 | 19.29% |
| Training-median constant | Constant optimized for absolute error | 0.511111 | 0.752773 | 16.59% |

The matched No-force model fixes force at its training mean while retaining the shared model family. It does not receive the held-out measured force. The standalone force-only MLP has no PPG inputs or R-correction/physical branches.

The direct-fusion MLP uses the same five optical summaries plus force. It has 13,553 parameters versus Full's 13,556, the same numerical bounds, subject partitions, four-candidate budget and maximum epoch allowance. Candidate families, objectives and actual update counts differ. This comparison tests the architecture/training package rather than isolating a single physical loss. Separate removals of the R-correction branch, residual branch and individual losses are not newly measured here.

## New published-method comparisons

These five methods were fitted in this study. The first three are adaptations of two published studies. The last two are additional conventional calibration controls. None uses force.

| Method | Optical inputs | MAE | RMSE | Full MAE reduction |
|---|---|---:|---:|---:|
| Ogawa-inspired RBF SVR | Frozen red/IR AC and DC | 0.496282 | 0.596548 | 14.10% |
| Badiola-style kNN | FFT-R and red/IR AC RMS ratio | 0.515804 | 0.551711 | 17.35% |
| Badiola-style OLS | FFT-R and red/IR AC RMS ratio | 0.528029 | 0.553108 | 19.27% |
| Linear R calibration | FFT-R | 0.526526 | 0.551715 | 19.04% |
| Quadratic R calibration | FFT-R and its square | 0.524195 | 0.551109 | 18.68% |

Ogawa et al. proposed SVR calibration from red/IR beat features. Four AC/DC summaries are a condensed adaptation here. The declared kernel/grid is an implementation choice, not a verified reconstruction of their exact software. [Primary source](https://pubmed.ncbi.nlm.nih.gov/19963505/).

Badiola Aguirregomezcorta et al. used FFT-derived R and red/IR AC RMS ratio with regression and kNN. Their ear/hypoxia design used 20-second windows. Here the supplied CF wrist windows are five seconds. This is a declared adaptation, not an exact original-paper reproduction. OLS and kNN are two learners from the same study. [Primary source](https://publications.rwth-aachen.de/record/839696/files/839696.pdf).

The new FFT/RMS features are available for all 1,620 rows. AC uses fourth-order 0.67-4.5 Hz filtering. DC uses sixth-order 0.67 Hz low-pass filtering. FFT amplitudes share the dominant IR cardiac frequency. Each original five-second window is processed independently. The frozen native AC/DC/R summaries used by Full and SVR are unchanged. A comparison against a different literature learner combines feature and model differences, so it cannot independently identify the force effect.

![All measured methods](comparison/model_comparison.png)

## Paired-person evidence and force drift

Positive differences below mean comparator MAE minus Full MAE. Intervals use 10,000 paired-person bootstrap draws, seed 2026. They are exploratory, conditional on the evaluated seeds, and unadjusted for multiple comparisons or prior model development.

| Comparator | Full MAE advantage | 95% interval | People favoring Full |
|---|---:|---:|---:|
| Matched No-force | 0.090202 | [0.083548, 0.096616] | 9/9 |
| Direct-fusion MLP | 0.078858 | [0.072135, 0.084674] | 9/9 |
| Force-only MLP | 0.063801 | [0.054943, 0.072819] | 9/9 |
| AC/DC SVR | 0.069989 | [0.056057, 0.082337] | 9/9 |
| FFT/RMS kNN | 0.089511 | [0.077083, 0.101132] | 9/9 |
| FFT/RMS OLS | 0.101736 | [0.091012, 0.113111] | 9/9 |

![Paired comparisons](comparison/paired_bootstrap.png)

The force-bin bias range decreases from 0.896307 for No-force to 0.492223 for Full. The direct-fusion MLP has a range of 0.909077. However, Full's worst-bin MAE is **0.955051**, above No-force's 0.927904 and direct fusion's 0.913900. Thus average accuracy and average force-related bias drift improve, but uniform improvement over every force condition is not supported. The RMSE advantage over force-only MLP also has a paired-person interval crossing zero.

Person-macro centered RMSE is 0.507336 for Full and 0.548673 for No-force. This diagnostic removes each test person's mean error only for analysis. It is not an available test-person calibration.

## Interpretation and limits

These results support the statement: **in the evaluated static CF-controlled cohort and LOSO protocol, the physics-guided contact-force model improves average SpO2 estimation error over its matched No-force model, ordinary feature fusion and the selected optical-method adaptations.**

The cohort contains only nine subjects and a narrow, mostly 95-97% reference range. Force-label profiles are similar across subjects. The author has confirmed independently collected labels, but LOSO alone cannot resolve effects of shared protocols or extend these findings to hypoxia, new devices or daily wear. These results do not establish a population causal effect, superiority to all published methods, or the efficacy of each physical term separately. They do not change the weaker force-specific evidence on WF-PPG.

The current Full MAE of 0.426293 uses the deterministic source-rebuilt CF cache adopted for the progress review. The archived-cache value of 0.430571 belongs to a different preserved numerical feature version and is not mixed into this table.

## Verification

- 45 newly saved estimators, 99 candidate evaluations and 297 inner fits.
- Saved-model replay reproduces raw and bounded training/test predictions exactly.
- The eleven methods have identical row IDs, subject IDs and float32-restored labels on all 1,620 windows.
- Seven new adapter/bounds tests and 33 reused synthetic feature, leakage, weighting, replay and comparison tests pass.
- All 406 pre-recorded existing input/source/result files remain unchanged.
- New Python was generated inline in the existing Chrome coding chat. All four prompts were English, typed character by character, at most 200 characters and three sentences. No local files were uploaded.

See `README.md` for commands and `comparison/`, `audit/` and `literature_runs/` for tables, figures, predictions, tuning logs and models.
