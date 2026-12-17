# Final-release validation

The current 339-parameter correction-only model and matched no-force model were restored from all 54 checkpoints. Their 9,720 held-out predictions reproduced the stored outputs within the declared 1e-5 tolerance. The resulting equal-participant, seed-averaged scores match the final report: proposed MAE/RMSE 0.4229253/0.6005245 pp and matched no-force 0.5133646/0.6216689 pp.

Raw MAT preprocessing rebuilt all 1,620 windows. Its NPZ SHA-256 is `9fb6c5e14f2479c073df32ab3eb1ccaef2fa9d19174f6657e6f6b7a993424c87`, identical to the adopted feature container. The tiny discrepancies versus an older historical feature cache are explicitly recorded by the unchanged preprocessing implementation. That older cache is not the adopted input.

The four course commands passed on CPU. The recorded complete evaluation used four CPU slots, 18.98 seconds and 507.09 MiB sampled peak process-tree RSS, with cached features and checkpoints. Raw preprocessing and retraining are separate. The receipt has no faults and strict verification passed. Tests report 142 passed and one skipped Windows symlink-permission case.

Scientific predictions remain separate from task-pooled gate scores. The complete gate replay contains clean inputs and eight injected failures in gate-only and verified-cache-repair modes. For missing force, gate-only defers every attempt. Verified restoration may release only after all checks pass. Wrong model hashes remain deferred. Each scenario reuses 1,620 windows and three seeds.

The final PDF has six pages including references, nine figures, one table and 19 published references. Its scientific inputs, figures, citations and formulas were reviewed. The scientific source hashes are unchanged. The final-release code only adds portable path handling and executable reproduction adapters.

See `evidence/current_release_validation.json`, `experiments/compute.json`, `experiments/receipt.json`, the timestamped run folders and `MANIFEST.sha256.json`. `evidence/portable_validation.json` records the separate extracted-directory check. Timing describes these measured executions and is not a new training benchmark.
