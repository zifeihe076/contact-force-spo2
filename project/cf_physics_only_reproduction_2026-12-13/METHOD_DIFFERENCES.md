# What differs between the two physical-only models

Both models have the same inference architecture and 339 learnable parameters. They use only the original R and contact force for prediction. Other AC/DC columns are retained in the shared five-column input interface but have no separate prediction branch.

R and F -> training-fold input normalization -> 2-16-16-1 correction MLP -> R_corrected = R + delta_R -> monotonic physical calibration -> SpO2.

The physical calibration is identical:

`SpO2 = 90 + 10 * sigmoid(-(alpha * R_corrected + beta))`, with `alpha = softplus(alpha_raw) + 1e-6`.

There is no output residual, PPG residual encoder, residual force encoder or residual fusion network in either model. The output equals the physical prediction. This is different from the recently evaluated 11,204-parameter model, which retains a PPG-only output residual.

| Training choice | A: historical 0.4607 / 0.5205 | B: historical 0.4229 / 0.6005 |
|---|---|---|
| Intercept initialization | Match the training-label mean at the training mean R | Match the participant-balanced training-label median at the weighted median corrected R |
| Prediction loss | Original participant-balanced SmoothL1, beta 1 | Participant-balanced SmoothL1, beta 0.1 or 0.5 |
| Additional design | Original ordinary/PCGrad/MinRes training package, including the existing scaling and optional raw-R monotonicity probes | Optional penalty on actual-force versus training-reference-force corrected R, normalized by training R SD |
| Four nominal candidates | PCGrad off/on x MinRes off/on | SmoothL1 beta 0.1/0.5 x force-correction penalty 0/0.1 |
| Epoch selection and early stopping | Inner participant-macro RMSE | Inner participant-macro MAE |
| Candidate selection | Inner participant-macro MAE + RMSE | Inner participant-macro MAE |
| Common maximum budget | 240 epochs, first 30 epochs one optimizer update, later epochs two, patience 25 | Same maximum epoch/update schedule and patience |
| Common optimizer | CPU full-batch AdamW, lr 0.003, weight decay 0.001, gradient clipping 5 | Same |
| Common evaluation | All 1,620 windows, nine-person LOSO, three inner person folds, three seeds | Same |

SmoothL1 is quadratic for absolute error below its beta and linear beyond it. Reducing beta makes it behave more like absolute error over a larger part of the observed error range. B also chooses checkpoints/candidates by MAE. Its training and model selection therefore favor reducing typical absolute error more directly. Lower MAE can coexist with higher RMSE when larger errors remain or become worse. That tradeoff must be reported, not described as universal improvement.

The original historical B force-enabled model selected beta 0.1 in all nine outer folds. Eight selected zero force-correction penalty and one selected 0.1. This does not support attributing B's advantage in MAE primarily to the added force penalty. Multiple training choices change simultaneously.

In A, final and physical predictions are identical and the output residual is exactly zero. Consequently the original final/physical supervised terms operate on the same prediction, and the residual-square term is identically zero. The MinRes option still changes supervision scaling/dual weighting and adds its existing raw-R monotonicity probe penalty. It should not be described as learning a hidden output residual.

B's first 30 epochs use one update and later epochs two. Since its only learnable modules are physical, this is an update schedule, not a warmup of a separate residual branch. Positive alpha ensures decreasing calibration as corrected R increases, but by itself does not prove that the entire learned model is decreasing in raw R or identifies an unperturbed physiological R.

These are two training-package alternatives, not an experiment isolating one individual factor. Reproduction preserves each package rather than mixing its settings with the other's.
