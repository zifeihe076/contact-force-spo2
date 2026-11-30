# CF-controlled contact-force compensation — progress review

ECE 532, Zifei He, Rutgers University. Current scope: **self-collected CF-controlled data only**. The previous WF-PPG reproduction archive is separate and unchanged.

The frozen Chapter 5 model is compared with compact force-only and PPG-only controls and a new capacity-matched direct-fusion PPG+force MLP. CPU replay includes evidence checks and a fail-closed release policy. This is a research prototype.

## Results

Nine subjects, 1,620 windows, leave-one-subject-out testing, subject-separated inner tuning, three seeds. Errors are percentage points, averaged within subject across seeds and then across subjects.

| Model | MAE | RMSE | Force-bin bias range |
|---|---:|---:|---:|
| Full physics-guided | 0.4263 | 0.5122 | 0.4922 |
| Direct-fusion PPG+force MLP | 0.5052 | 0.5477 | 0.9091 |
| PPG only | 0.5165 | 0.5495 | 0.8963 |
| Force-only MLP | 0.4901 | 0.5301 | 0.8718 |
| Training-mean constant | 0.5281 | 0.5527 | 0.8333 |
| Training-median constant | 0.5111 | 0.7528 | 0.8333 |

The new MLP has 13,553 parameters versus 13,556 in the full model, the same six inputs and numerical output bounds, and the same subject splits, four-candidate budget, maximum epochs and selection protocol. Candidate families and actual update counts differ. Full versus direct fusion reduces MAE by 0.0789 pp (exploratory subject-bootstrap 95% interval 0.0721–0.0847). This supports the current architecture/training package in this cohort, not each physical component or a population causal effect. **Worst force-bin MAE does not improve** (full 0.9551, direct fusion 0.9139).

## Access and setup

On November 30, 2026, the author explicitly confirmed the right to publish the self-collected CF data and weights. The source tree contains code, configuration, reports and aggregate results; the complete reproduction archive is distributed as an attachment to the [progress-review release](https://github.com/zifeihe076/contact-force-spo2/releases/tag/progress-review-2026-11-30). It includes the CF MAT export, prepared features, all 108 checkpoints and evaluation traces. The thesis and WF-PPG dataset are excluded.

Download `CF_Progress_Review_2026-11-30.zip` from the release and extract it. Run the commands below **inside its `CF_Progress_Review_Submission_2026-11-30` folder**. Alternatively, copy the extracted folders `data`, `prepared`, `weights`, `reference`, `artifacts` and `experiments` into a source checkout, keeping their paths. Git alone does not download the large reproduction payload. The release also provides the report PDF and archive SHA-256 checksum.

Windows x64 with Python 3.11 is the validated platform. Install dependencies once (network required):

```powershell
py -3.11 bootstrap.py
.\.venv\Scripts\python.exe -m pip check
```

The lockfile includes CPU PyTorch, psutil and pytest. No GPU, paid API or network is used by evaluation after setup. Activate the environment or replace `python` below with `.\.venv\Scripts\python.exe`. Run from this folder:

```powershell
pytest -q
python -m src.run --config config/smoke.yaml --device cpu
python -m src.evaluate --config config/cpu.yaml --device cpu
python -m utilities.verification.validate --strict experiments/receipt.json
```

The `.yaml` configurations use the JSON subset of YAML. Relative paths resolve at the project root; each invocation creates a fresh timestamped folder. Scientific metrics include every original window and remain separate from gate-conditioned task metrics.

## Rebuild and retrain

Saved-weight replay rebuilds features from the supplied MAT slices and checks predictions, partitions, training-only normalization and frozen source hashes:

```powershell
python reproduce_results.py --dataset cf --out experiments/manual_baseline
python src/replay_plain.py --npz prepared/cf_features.npz --source artifacts/plain --out experiments/manual_plain_replay
python src/compare_plain.py --baseline experiments/manual_baseline/evaluation --plain artifacts/plain --out experiments/manual_comparison
```

Choose new output paths. Plain replay does not copy weights; comparison reads `artifacts/plain` after replay verifies predictions.

Optional training from scratch uses unchanged original settings:

```powershell
python pipeline.py --dataset cf --jobs 2 --out experiments/retrained_cf
python src/run_plain.py --npz experiments/retrained_cf/prepared/cf_features.npz --out experiments/retrained_plain
python src/compare_plain.py --baseline experiments/retrained_cf/evaluation --plain experiments/retrained_plain --out experiments/retrained_comparison
```

Scientific replay is the bounded CPU baseline; its runtime excludes retraining. The 33 core files are checked by `protocol.json`. Historical CF AC/R caches could not be rebuilt bit-for-bit from the supplied source. Current deterministic preprocessing is used consistently; `results/legacy_result_comparison.csv` retains the audit.

## Evidence and limits

Input/source and checkpoint/dataset/split checks are independent. Release additionally requires a valid policy and finite output in 90–100%. Unsupported force, missing/corrupt input, mismatched identities or checker exceptions cause deferral. One repair may restore authenticated cached input and must pass all checks again. The offline source registry does not establish signal quality or recover a genuinely broken sensor.

Receipts distinguish observational comparisons from deferred physiological, causal, extrapolation and clinical claims. A1–A3 concepts are extended through representation hashes/provenance, obligations/action policy and typed bounded claims. Original student artifacts and an official starter schema were not supplied; their consumption/compatibility is not claimed. No calibrated confidence probability is invented.

Nine subjects, reference saturation of 95–97%, repeated exported force–label profiles and prior exploration limit generalization. Windows and seeds are not independent participants. Intervals are exploratory and do not correct for selection history. See `report/`, `results/`, `config/`, `evidence/` and the Chinese guide.
