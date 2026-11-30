# Independent setup and executed checks

On November 30, 2026, a new non-system Python 3.11 environment was installed at the sibling `cf_progress_env` directory using the inherited bootstrap workflow. All locked dependencies were installed, including CPU PyTorch, psutil 7.0.0 and pytest 8.4.2; `pip check` passed. The environment directory and installation wheels are not included in the submission.

The baseline verifier records executable/package locations and confirms that all core packages belong to this virtual environment and match the lockfile. The full source-to-feature, 81-checkpoint baseline, 27-checkpoint new MLP, six-model evaluation/plotting and gate pipeline ran in that environment. No GPU, paid API or network is called during evaluation.

`cpu_execution.log` is the actual completed CPU command output. `pytest.log` and the per-run `compute.json`, `receipt.json` and gate CSVs are measured/executed evidence rather than proposed values. `clean_extract_validation.log` records the final check from a separate extracted path with Chinese characters and spaces. The extracted-path check reuses the already clean-installed locked environment; it is not a second installation claim.

Peak memory is sampled process-tree RSS at 50 ms intervals; it is not continuous hardware profiling. Replay timing includes raw preprocessing, restored-model inference, evaluation and figures, but excludes retraining and final receipt serialization. Whole-cohort predictions and task-conditioned gate errors use different aggregations and are not interchangeable.
