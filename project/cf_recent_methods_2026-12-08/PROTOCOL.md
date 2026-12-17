# CF-controlled recent published-method adaptations

Freeze the following settings before fitting. This is an extension of `../cf_literature_comparison_2026-12-08/`. Preserve all previous data, models, controls and results. Do not use WF-PPG in this extension.

## Population and validation

Use the exact `../cf_progress_review/prepared/cf_features.npz` (SHA256 `9fb6c5e14f2479c073df32ab3eb1ccaef2fa9d19174f6657e6f6b7a993424c87`), all 1,620 five-second windows, nine people, 250 Hz, 1,250 points per channel. No sample exclusion or cross-subject stitching. Read the exact outer and three inner participant-separated roles from `../cf_progress_review/experiments/comparison/reference_fold_assignments.csv`. Do not regenerate splits.

Existing Full, No-force, force-only MLP, direct-fusion MLP, mean and median metrics remain unchanged. Existing Full MAE/RMSE are 0.426293/0.512245. Use the same four-candidate allowance, selection on inner equal-person MAE+RMSE and maximum 240 neural epochs. Equal-person metrics are primary. Neural hyperparameters are selected with seed 2026, then outer refits use seeds 2026-2028, matching the standalone direct-fusion control's selection-seed policy. GPR is deterministic and fitted once per outer fold. No held-out calibration or outer-test selection.

## Neural methods

Source: Samavati, Farvardin and Ghaffari, *Parameter-Efficient Deep Learning Models for Vital Sign Estimation From PPG*, Healthcare Technology Letters 13:e70083, 2026. https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/htl2.70083 . Architecture details are checked against the authors' linked MIT-licensed MEDVSE repository, `Code/models/models.py`, observed commit `cdab0a926021338b37a58f18d6f84adeb845a4ea` (2022 predecessor implementation).

Use original supplied five-second windows, independently resampled 250 to 30 Hz with `resample_poly(3,25,padtype='line')`. This prevents a large DC discontinuity at the resampling boundary. Inputs are red and IR, not camera RGB. Retain all rows. Temporal per-channel standardization is part of each model, as in the published design, with a numerical standard-deviation floor. This removes absolute per-channel amplitude information and is a property of this comparator, not a change to Full.

- FCN: valid kernel-three convolutions, widths 2-8-8-16-24-32-48-1, ReLU except the last layer, max pooling after the first two convolutions, global temporal averaging. No batch normalization or dense head.
- DCT: explicit temporal orthonormal DCT-II, retain bins 3:100 (0.3-9.9 Hz for a five-second input), no inverse. Separable kernel-three convolutions 2-4-6 with same padding/ReLU, regular 6-8 kernel-three same/ELU, then 8-8-12-16-24-1 with kernels 3,7,5,3,1 and valid padding, ELU except final linear layer, global averaging. Explicit temporal transform corrects the axis ambiguity in the older channels-last repository snippet.

Train from scratch on CPU, AdamW and MSE. Four candidates: lr={0.001,0.003} x weight_decay={0.001,0.01}. Train-only target mean/scale initializes native-value regression. Early stopping uses inner subjects only, with first eligible epoch 31 and patience 25. Outer refit uses the median selected inner best epoch without reading the test labels. Gradient norm clipping is 5. No result-driven architecture or grid changes.

These are declared PyTorch/two-channel/five-second adaptations. The source study used ten-second inputs and a different evaluation protocol. The 240-epoch common allowance and weight decay grid are comparison choices. Do not describe this as an exact original-paper reproduction.

## Feature/GPR method

Source: Shuzan et al., *Machine Learning-Based Respiration Rate and Blood Oxygen Saturation Estimation Using Photoplethysmogram Signals*, Bioengineering 10(2):167, 2023. https://www.mdpi.com/2306-5354/10/2/167 . Preserve its general feature-selection/GPR strategy, adapted to two-channel five-second wrist data.

Use 82 declared optical features: 41 per channel, combining waveform statistics, first/second derivatives, cardiac spectrum and peak timing. The definitions are in `recent_features.py`. Missing peak intervals have explicit availability/count indicators and zero descriptors. No signal-quality screening, force or subject-ID predictors. This is not the source study's exact 107-feature/32-second/VMD preprocessing pipeline. Its supplementary feature definitions could not be retrieved through the current source endpoints, so no exact-feature reproduction is claimed.

Feature scaling and feature selection are fitted within each training partition. Four GPR candidates combine selected-feature counts {11, all} and kernels {RBF, Matern-1.5}. Use deterministic training-only ranking, declared in code, rather than claiming exact MATLAB ReliefF equivalence. Kernel/noise parameters may be fitted by training marginal likelihood with no random restarts. No candidate expansion after viewing outcomes.

## Outputs and checks

Save predictions before and after the common native CF clipping bounds 90-100, per-person/seed and macro MAE/RMSE, bias, centered errors, tuning/epochs, split identities, selected features and kernel parameters, weights and replay records. Use exploratory 10,000 paired-person bootstrap draws, seed 2026. All methods must predict every original held-out row. Preserve training-only normalization/selection and disjoint subject roles. Check unchanged input/source hashes, serialization replay, transform axes and no force dependence.

All new experimental code, tests and plot scripts are generated inline in the existing Chrome ChatGPT coding conversation. English prompts have at most 200 characters and three sentences, typed character by character. No local files are uploaded and no code files are downloaded. Root saves generated code and runs checks. Documentation and integrity metadata may be written locally.
