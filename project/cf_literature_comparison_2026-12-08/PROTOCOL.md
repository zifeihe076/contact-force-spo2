# CF-controlled ablation and literature-method comparison

Freeze this protocol before new literature fits. Use the current reproducible project/progress-review CF version, not the archived feature cache. The current Full MAE is approximately 0.426293. The older cached-input Full MAE of 0.430571 is a separate preserved version.

## Inputs and existing controls

- Data: `../cf_progress_review/prepared/cf_features.npz`. All 1,620 five-second windows from all nine subjects. Red and IR arrays have 1,250 points at the declared 250 Hz. No new selection, normalization of raw waveforms, stitching or label changes.
- Existing six-model comparison: `../cf_progress_review/experiments/comparison/`. Preserve Full, matched No-force, standalone force MLP, same-input capacity-matched direct-fusion MLP, training mean and training median measurements.
- Full has 13,556 parameters. Direct-fusion MLP has 13,553, the same six inputs and output range, without the R-correction/physical structure. This tests the combined structure/training package. It does not isolate every component or loss.
- Exact grouped reference: `../cf_progress_review/experiments/comparison/reference_fold_assignments.csv`, which contains one seed-2026 set of nine outer LOSO folds and three inner participant folds. Use these rows verbatim.

## New literature estimators

Reuse the preceding Chrome-generated implementations from `../wf_literature_comparison_2026-12-08/`:

1. Ogawa-inspired SVR on frozen ACir/DCir/ACred/DCred. RBF kernel, C={1,10}, gamma={scale,0.1}, epsilon=0.05, four candidates.
2. Badiola-style OLS and kNN on FFT-R plus red/IR AC RMS ratio. k={15,31,63,127}, distance weighting, four candidates. OLS has one fixed candidate.
3. FFT-R-only linear and quadratic calibration, one fixed candidate each, as additional contextual controls.

The FFT/RMS implementation is unchanged: order-four 0.67-4.5 Hz AC, order-six 0.67 Hz DC, common IR-dominant FFT bin. Apply it to the supplied original five-second arrays. This is an adaptation of the original ear/20-second BGA design to CF wrist segments. No arbitrary reconstruction of missing absolute session timestamps or raw continuity is attempted. The four SVR inputs and Full inputs remain the current frozen native CF summaries.

Only change the generic trainer and auditor's output lower bound from WF's 85 to CF's native 90. Upper bound remains 100. Save these derived modules in the new experiment directory, preserving their source hashes and confirming that bound literals are the only changes. No other feature, loss, learner, candidate-grid or selection changes are allowed after viewing outcomes.

## Evaluation

- Same 1,620 held-out windows, nine people and exact outer/inner roles for all methods.
- Fit scalers and regression weights from training rows only. OLS/SVR use equal total weight per person. kNN keeps its ordinary distance weighting.
- Select by equal-person inner MAE + RMSE. At most four candidates per estimator, matching the fixed budget. Fixed OLS variants do not consume artificial repeats.
- Deterministic estimators fit once per outer fold. Existing controls average metrics across seeds 2026-2028 within person, then weight people equally. Do not ensemble predictions or count repeated deterministic outputs as independent trials.
- Primary measures: equal-person MAE/RMSE in SpO2 percentage points. Also retain bias, centered RMSE, pooled metrics, clipping, train/test errors and paired-person bootstrap intervals (10,000 draws, seed 2026).
- No held-out reference calibration, subject-ID prediction inputs, new screening or outer-test tuning.
- Require all literature features and all model predictions on all rows. Any extraction issue is reported rather than silently changing the cohort.

## Scope and integrity

These are implementations/adaptations of selected published ideas, not exact original-paper reproductions or a comprehensive state-of-the-art benchmark. Nine people, narrow 95-97% reference labels and repeated force-label profiles limit generalization. The user has confirmed independently collected reference labels. Similar force-label distributions do not demonstrate otherwise, but constrain what LOSO can test. Confidence intervals are exploratory and unadjusted after extensive prior development.

Full-versus-No-force and Full-versus-direct-fusion address different questions. Winning against a different literature learner cannot independently identify a force effect. Worst-force-bin MAE is retained even if it does not favor Full. Existing CF/WF data, measured runs, model settings and reports remain unchanged.

All new experimental Python is generated inline in the existing Chrome ChatGPT coding conversation. Prompts are English, at most 200 characters and three sentences, typed character by character. No local files are uploaded. Root saves code, runs it, verifies outputs and writes documentation/integrity metadata.
