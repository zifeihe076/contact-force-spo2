# Fresh reproduction of two historical CF physical-only models

December 13, 2026. Reproduce the two annotated historical results without changing their model settings or tuning budgets. Fresh destinations are used and original runs are preserved. This is full retraining, including inner selection, not a saved-weight-only replay.

Both families retain the same 339-parameter architecture: R and force enter a 2-16-16-1 correction MLP, corrected R enters the bounded sigmoid physical mapping, and there is no output residual. All 1,620 frozen source-rebuilt CF windows from nine participants are used. Outer participant LOSO, three inner participant folds and seeds 2026-2028 are preserved. Seed 2026 tunes and later seeds reuse that family's own selected settings and refit epochs. Train both force-enabled and matched no-force variants for each family.

Family A reuses wf_physics_only_2026-12-07/physics_runner.py with the frozen chapter5 literature training engine. Its historical force-model MAE/RMSE is 0.460680341/0.520479675. It uses training-mean intercept initialization, beta-1 SmoothL1, the original ordinary/PCGrad/MinRes candidate family, validation RMSE for epoch selection, and validation MAE+RMSE for candidate selection.

Family B reuses force_core_optimization_2026-12-07/run_mae_physics.py and its unchanged helpers. Its historical force-model MAE/RMSE is 0.422925302/0.600524526. The configuration includes CF only; all CF paths and settings are copied unchanged from the historical config. It uses participant-balanced median initialization, SmoothL1 beta 0.1 or 0.5, force-correction regularization 0 or 0.1, and MAE-based epoch/candidate selection. The no-force regularization options are effective duplicates, which is retained rather than described as four distinct effective candidates.

Learning rate 0.003, AdamW weight decay 0.001, maximum 240 epochs, patience 25, gradient clipping 5 and the original one-then-two optimizer update schedule are preserved. Family A and B differ in objectives and model selection, so this is reproduction of two historical training packages, not an isolated loss ablation.

Use existing Chrome-authored code without edits. No new experimental Python is written locally. Any necessary new code or fixes must still be generated inline in Chrome with English prompts of at most three sentences and 200 characters, typed sequentially, without local-file uploads.

Verify saved checkpoint replay and no residual, train-only normalization, source hashes, sample/fold parity, selected settings, and numerical agreement with each family's historical metrics and predictions. Report discrepancies instead of adjusting settings to force agreement.
