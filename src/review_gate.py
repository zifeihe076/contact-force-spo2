# review_gate.py
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from decision import decide, verified_repair
from record_runtime import make_context

FAULTS = (
    "nonfinite_feature", "nonpositive_feature", "force_out_of_bounds",
    "source_hash_mismatch", "model_hash_mismatch", "unknown_id",
    "force_dropout", "checker_exception"
)
MODES = ("gate_only", "verified_cache_repair")


def raising_verifier(*args, **kwargs):
    raise RuntimeError("Injected verifier exception")


def inject(record, policy, fault):
    r = deepcopy(record)
    if fault == "nonfinite_feature":
        r["x"][0] = float("nan")
    elif fault == "nonpositive_feature":
        r["x"][2] = 0.0
    elif fault == "force_out_of_bounds":
        r["force"] = policy["force_bounds"][1] + 1.0
    elif fault == "source_hash_mismatch":
        r["source_hash"] = "0" * 64
    elif fault == "model_hash_mismatch":
        r["model_hash"] = "0" * 64
    elif fault == "unknown_id":
        r["id"] = f"unknown:{r['id']}"
    elif fault == "force_dropout":
        r.pop("force", None)
    elif fault == "checker_exception":
        pass
    else:
        raise ValueError(f"Unknown fault: {fault}")
    return r


def evaluate(record, ctx, allow_repair, fault="clean"):
    policy = ctx["policy"]
    source_check = (
        raising_verifier if fault == "checker_exception"
        else ctx["verify_source"]
    )
    checks = (source_check, ctx["verify_model"], ctx["verify_policy"])
    before = decide(record, policy, *checks)
    after, candidate = before, record
    attempted, repaired = False, False

    if allow_repair and before["decision"] != "accept":
        result = verified_repair(
            record, policy, ctx["repair"], *checks, ctx["verify_repair"]
        )
        attempted = result["repair_attempted"]
        repaired = result["repair_verified"]
        if repaired:
            candidate = result["record"]
            after = decide(candidate, policy, *checks)

    pred, error = None, None
    action = "defer"
    if after["decision"] == "accept":
        try:
            pred = float(ctx["predict"](candidate))
            if not np.isfinite(pred) or not 90 <= pred <= 100:
                raise ValueError("Invalid prediction")
            action = "act"
        except Exception as exc:
            pred, error = None, type(exc).__name__

    return dict(
        action=action, prediction=pred, runtime_error=error,
        initial_decision=before["decision"],
        final_decision=after["decision"],
        initial_input_ok=before["checks"]["input"],
        initial_model_ok=before["checks"]["model"],
        initial_policy_ok=before["checks"]["policy"],
        final_input_ok=after["checks"]["input"],
        final_model_ok=after["checks"]["model"],
        final_policy_ok=after["checks"]["policy"],
        initial_failed=json.dumps(before["failed_checks"]),
        final_failed=json.dumps(after["failed_checks"]),
        repair_attempted=attempted, repair_verified=repaired,
        checker_exception_injected=fault == "checker_exception",
        effective_source_hash=candidate.get("source_hash"),
        effective_model_hash=candidate.get("model_hash")
    )


def summarize(g):
    acted = g.action.eq("act")
    faulty = g.fault.ne("clean")
    clean = ~faulty
    unsafe = acted & faulty & ~g.repair_verified
    attempted = g.repair_attempted
    errors = g.loc[acted, "error"].to_numpy(dtype=float)

    def rate(mask, population):
        return float((mask & population).sum() / population.sum()) \
            if population.any() else np.nan

    return pd.Series(dict(
        n_tasks=len(g), n_acted=int(acted.sum()),
        n_deferred=int((~acted).sum()), coverage=float(acted.mean()),
        MAE=float(np.abs(errors).mean()) if len(errors) else np.nan,
        RMSE=float(np.sqrt(np.square(errors).mean())) if len(errors) else np.nan,
        bias=float(errors.mean()) if len(errors) else np.nan,
        clean_act_rate=rate(acted, clean),
        clean_defer_rate=rate(~acted, clean),
        fault_detection_rate=rate(g.initial_decision.eq("defer"), faulty),
        fault_defer_rate=rate(~acted, faulty),
        unsafe_act_rate=rate(unsafe, faulty),
        n_unsafe_acts=int(unsafe.sum()),
        n_repair_attempted=int(attempted.sum()),
        n_repair_verified=int(g.repair_verified.sum()),
        repair_success_rate=rate(g.repair_verified, attempted),
        verified_repair_act_rate=rate(acted, g.repair_verified)
    ))


def run_gate(npz, index, seeds, folds, limit, out):
    out = Path(out)
    seeds, folds = list(map(int, seeds)), list(map(int, folds))
    if not seeds or not folds or (limit is not None and limit <= 0):
        raise ValueError("Invalid evaluation scope")
    if len(set(seeds)) != len(seeds) or len(set(folds)) != len(folds):
        raise ValueError("Duplicate seeds or folds")
    if isinstance(index, (str, Path)):
        index = pd.read_csv(index)
    index = pd.DataFrame(index)
    traces, policies = [], []

    for seed in seeds:
        for fold in folds:
            rows = index.loc[index.seed.eq(seed) & index.Fold.eq(fold)]
            if len(rows) != 1:
                raise ValueError(f"Checkpoint index mismatch: {seed}/{fold}")
            entry = rows.iloc[0]
            ctx = make_context(npz, entry.model_path, seed, fold, entry.sha256)
            records = ctx["records"][:limit]
            if not records:
                raise ValueError("Empty held-out record set")

            policy = ctx["policy"]
            lo, hi = policy["force_bounds"]
            policies.append(dict(seed=seed, Fold=fold, policy_hash=policy["hash"],
                                 force_min=lo, force_max=hi,
                                 model_hash=ctx["model_hash"], n_records=len(records)))

            for original in records:
                rid = original["id"]
                target = float(ctx["targets"][rid])
                if not np.isfinite(target):
                    raise ValueError("Nonfinite evaluation target")
                for fault in ("clean", *FAULTS):
                    record = deepcopy(original) if fault == "clean" else \
                        inject(original, policy, fault)
                    for mode in MODES:
                        result = evaluate(
                            deepcopy(record), ctx,
                            mode == "verified_cache_repair", fault
                        )
                        pred = result["prediction"]
                        traces.append(dict(
                            seed=seed, Fold=fold, id=rid, fault=fault, mode=mode,
                            policy_hash=policy["hash"], target=target,
                            original_source_hash=original["source_hash"],
                            submitted_source_hash=record["source_hash"],
                            submitted_model_hash=record["model_hash"],
                            submitted_id=record["id"],
                            submitted_force=record.get("force"),
                            force_missing="force" not in record,
                            error=pred-target if pred is not None else np.nan,
                            **result
                        ))

    trace = pd.DataFrame(traces)
    keys = ["seed", "Fold", "id", "fault", "mode"]
    if trace.duplicated(keys).any():
        raise ValueError("Duplicate evaluation tasks")
    expected = sum(p["n_records"] for p in policies) * (1+len(FAULTS))*len(MODES)
    if len(trace) != expected:
        raise ValueError("Incomplete evaluation coverage")
    task = trace.groupby(["mode", "fault"])[trace.columns.tolist()].apply(
        summarize).reset_index()
    metrics = trace.groupby("mode")[trace.columns.tolist()].apply(
        summarize).reset_index()
    per_fold = trace.groupby(["seed", "Fold", "mode"])[
        trace.columns.tolist()].apply(summarize).reset_index()

    out.mkdir(parents=True, exist_ok=False)
    for name, frame in dict(
        act_defer_traces=trace, task_metrics=task, policy_metrics=metrics,
        fold_metrics=per_fold, policy_metadata=pd.DataFrame(policies)
    ).items():
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.17g")
    settings = dict(seeds=seeds, folds=folds, limit=limit, faults=FAULTS,
                    modes=MODES, force_bounds="outer_training_min_max",
                    repair="authenticated_source_cache",
                    checker_exception_target="verify_source",
                    checker_exception_persistent=True,
                    targets_used_for_decisions=False,
                    metric_aggregation="task_level", model_retraining=False)
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    print(metrics.to_string(index=False))
    return metrics, trace
