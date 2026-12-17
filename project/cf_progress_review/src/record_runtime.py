def open_fold(npz, pt, seed, fold, sha):
    from repro_common import configure_imports
    configure_imports()

    import hashlib
    import hmac
    import io
    from pathlib import Path

    import torch
    from branch_run import outer_splits
    from model_runtime import load_data, restore

    payload = Path(pt).read_bytes()
    actual = hashlib.sha256(payload).hexdigest()

    if not hmac.compare_digest(actual, sha.lower()):
        raise ValueError("Checkpoint SHA256 mismatch.")

    # Deserialize only the exact verified checkpoint bytes.
    ckpt = torch.load(
        io.BytesIO(payload), map_location="cpu", weights_only=True
    )
    npz_hash = hashlib.sha256(Path(npz).read_bytes()).hexdigest()
    if ckpt["npz_sha256"] != npz_hash:
        raise ValueError("NPZ SHA256 mismatch.")
    data = load_data(npz)
    if hashlib.sha256(Path(npz).read_bytes()).hexdigest() != npz_hash:
        raise ValueError("NPZ changed during loading.")
    matches = [
        (tr, te) for k, tr, te in outer_splits(data)
        if k == fold
    ]
    if len(matches) != 1:
        raise ValueError(f"Missing or duplicate outer fold: {fold}")
    tr, te = matches[0]
    model = restore(
        ckpt, data, "cf", "full", seed, fold, tr, te
    )
    model.eval()
    return data, model, tr, te


def make_context(npz, pt, seed, fold, sha):
    import hashlib
    import hmac
    import json
    from copy import deepcopy

    import numpy as np
    import torch

    data, model, tr, te = open_fold(npz, pt, seed, fold, sha)
    raw, F, y, s, ids = data
    model_hash = sha.lower()

    def digest(obj):
        payload = json.dumps(
            obj, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    # Force bounds derived exclusively from outer-training rows.
    train_force = np.asarray(F[tr], dtype=np.float64).ravel()
    if not len(train_force) or not np.isfinite(train_force).all():
        raise ValueError("Invalid training force.")
    lo, hi = float(train_force.min()), float(train_force.max())
    if not 0 <= lo < hi:
        raise ValueError("Invalid training force bounds.")
    policy = {"force_bounds": [lo, hi]}
    policy["hash"] = digest(policy)
    trusted_policy = deepcopy(policy)

    # Trusted source registry and separate evaluation targets.
    trusted, targets = {}, {}
    for i in te:
        rid = str(int(np.asarray(ids[i]).item()))
        if rid in trusted:
            raise ValueError("Duplicate record ID.")
        source = {
            "id": rid,
            "x": np.asarray(raw[i], dtype=np.float32).ravel().tolist(),
            "force": float(np.asarray(F[i], dtype=np.float32).item())
        }
        trusted[rid] = {
            **source,
            "source_hash": digest(source),
            "model_hash": model_hash
        }
        targets[rid] = float(np.asarray(y[i]).item())
    records = deepcopy(list(trusted.values()))

    def verify_source(record):
        try:
            expected = trusted[record["id"]]
            source = {k: record[k] for k in ("id", "x", "force")}
            actual = digest(source)
            return (
                hmac.compare_digest(actual, expected["source_hash"])
                and hmac.compare_digest(
                    record["source_hash"], expected["source_hash"]
                )
            )
        except Exception:
            return False

    def verify_policy(candidate):
        try:
            body = {k: v for k, v in candidate.items() if k != "hash"}
            return (
                candidate == trusted_policy
                and hmac.compare_digest(digest(body), candidate["hash"])
            )
        except Exception:
            return False

    def verify_model(candidate_hash, policy_hash):
        try:
            return (
                hmac.compare_digest(candidate_hash, model_hash)
                and hmac.compare_digest(policy_hash, trusted_policy["hash"])
            )
        except Exception:
            return False

    def verify_repair(original, candidate, candidate_policy):
        try:
            return (
                verify_policy(candidate_policy)
                and original["id"] == candidate["id"]
                and original["model_hash"] == candidate["model_hash"]
                and verify_source(candidate)
                and verify_model(candidate["model_hash"], candidate_policy["hash"])
            )
        except Exception:
            return False

    def repair(record, candidate_policy):
        if not verify_policy(candidate_policy):
            raise ValueError("Untrusted repair policy.")
        expected = trusted[record["id"]]
        if record["model_hash"] != expected["model_hash"]:
            raise ValueError("Model identity mismatch.")
        # Restore authenticated source values, never clip or impute.
        return deepcopy(expected)

    @torch.inference_mode()
    def predict(record):
        from decision import decide
        result = decide(
            record, trusted_policy,
            verify_source, verify_model, verify_policy
        )
        if result["decision"] != "accept":
            raise ValueError(f"Prediction deferred: {result['failed_checks']}")
        x = torch.tensor([record["x"]], dtype=torch.float32)
        force = torch.tensor([[record["force"]]], dtype=torch.float32)
        model.eval()
        output = model(x, force)
        pred = float(output["y"].reshape(-1).item())
        if not np.isfinite(pred) or not 90. <= pred <= 100.:
            raise ValueError("Invalid model prediction.")
        return pred

    return {
        "records": records,
        "policy": policy,
        "targets": targets,
        "verify_source": verify_source,
        "verify_model": verify_model,
        "verify_policy": verify_policy,
        "verify_repair": verify_repair,
        "repair": repair,
        "predict": predict,
        "seed": seed,
        "fold": fold,
        "model_hash": model_hash
    }
