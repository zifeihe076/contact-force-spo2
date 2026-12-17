# decision.py
import math
import re
from collections.abc import Mapping
from copy import deepcopy
from numbers import Real


def valid_hash(value):
    return isinstance(value, str) and bool(
        re.fullmatch(r"[0-9a-fA-F]{64}", value)
    )


def finite_number(value):
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def check_policy(policy):
    try:
        lo, hi = policy["force_bounds"]
        return (
            valid_hash(policy["hash"])
            and finite_number(lo)
            and finite_number(hi)
            and 0 <= lo < hi
        )
    except Exception:
        return False


def check_input(record, policy, verify_source):
    try:
        x = record["x"]
        force = record["force"]
        lo, hi = policy["force_bounds"]
        return (
            isinstance(record["id"], str)
            and bool(record["id"].strip())
            and len(x) == 5
            and all(finite_number(v) and v > 0 for v in x)
            and finite_number(force)
            and lo <= force <= hi
            and valid_hash(record["source_hash"])
            and verify_source(deepcopy(record)) is True
        )
    except Exception:
        return False


def check_model(record, policy, verify_model):
    try:
        return (
            valid_hash(record["model_hash"])
            and verify_model(
                record["model_hash"], policy["hash"]
            ) is True
        )
    except Exception:
        return False


def decide(record, policy, verify_source, verify_model, verify_policy):
    try:
        record = deepcopy(record)
        policy = deepcopy(policy)
        if not isinstance(record, Mapping):
            raise ValueError("Invalid record.")
        policy_ok = (
            check_policy(policy)
            and verify_policy(deepcopy(policy)) is True
        )
    except Exception:
        policy_ok = False
    # Independent checks: neither can authorize the other.
    input_ok = check_input(record, policy, verify_source)
    model_ok = check_model(record, policy, verify_model)
    checks = {"policy": policy_ok, "input": input_ok, "model": model_ok}
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "id": record.get("id") if isinstance(record, Mapping) else None,
        "decision": "accept" if not failed else "defer",
        "checks": checks,
        "failed_checks": failed
    }


def verified_repair(record, policy, repair, verify_source,
                    verify_model, verify_policy, verify_repair):
    original = deepcopy(record)
    before = decide(
        original, policy, verify_source, verify_model, verify_policy
    )
    result = {
        "original": original,
        "record": original,
        "before": before,
        "after": before,
        "repair_attempted": False,
        "repair_verified": False
    }
    if before["decision"] == "accept":
        return result
    # Input repair cannot bypass failed policy or model verification.
    if not before["checks"]["policy"] or not before["checks"]["model"]:
        return result
    result["repair_attempted"] = True
    try:
        candidate = repair(deepcopy(original), deepcopy(policy))
        if not isinstance(candidate, Mapping):
            raise ValueError("Invalid repair result.")
        candidate = deepcopy(candidate)
        # Preserve record identity and approved model identity.
        for key in ("id", "model_hash"):
            if candidate[key] != original[key]:
                raise ValueError(f"Repair changed protected field: {key}")
        # Independently verify the repair against trusted evidence.
        if verify_repair(
            deepcopy(original), deepcopy(candidate), deepcopy(policy)
        ) is not True:
            raise ValueError("Repair evidence verification failed.")
        # Repeat every check; never inherit previous acceptance state.
        after = decide(
            candidate, policy, verify_source, verify_model, verify_policy
        )
        result["after"] = after
        if after["decision"] != "accept":
            return result
        result["record"] = candidate
        result["repair_verified"] = True
    except Exception as exc:
        result["repair_error"] = type(exc).__name__
    return result
