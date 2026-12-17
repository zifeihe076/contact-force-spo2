# build_lit_features.py
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import lit_features as lf


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False),
        encoding="utf-8")


def recording_key(value):
    require(pd.notna(value), "Missing data_file")
    parts = str(value).replace("\\", "/").split("/")
    parts = [p for p in parts if p]

    require(len(parts) >= 2, "Expected two recording path components")
    require(all(p not in (".", "..") for p in parts[-2:]),
            "Invalid recording path")

    return "/".join(parts[-2:])


def exact_index(value):
    x = float(value)
    require(np.isfinite(x) and x.is_integer(), "Invalid sample index")
    return int(x)


def load_mapping(prov_path, spans_path):
    prov = read_csv(prov_path)
    spans = read_csv(spans_path)

    required_prov = {
        "row_id", "data_file", "beat_group",
        "sample_start", "sample_end_inclusive",
    }

    required_spans = {
        "data_file", "block_id",
        "filter_sample_start", "filter_sample_end_inclusive",
    }

    require(required_prov <= set(prov.columns),
            "Missing provenance columns")
    require(required_spans <= set(spans.columns),
            "Missing span columns")

    require(len(prov) > 0, "Empty provenance")
    require(prov["row_id"].notna().all(), "Missing row IDs")
    require(prov["row_id"].is_unique, "Duplicate provenance IDs")

    prov = prov.copy()
    spans = spans.copy()

    prov["recording_key"] = prov["data_file"].map(recording_key)
    spans["recording_key"] = spans["data_file"].map(recording_key)

    groups = prov["beat_group"].map(exact_index)
    require(groups.ge(0).all(), "Negative beat_group")

    prov["block_id"] = groups*4//60
    spans["block_id"] = spans["block_id"].map(exact_index)

    require(spans["block_id"].ge(0).all(), "Negative span block_id")

    keys = ["recording_key", "block_id"]
    columns = [
        *keys,
        "filter_sample_start",
        "filter_sample_end_inclusive",
    ]

    require(not spans.duplicated(keys).any(),
            "Duplicate recording/block span keys")

    require(not set(columns[2:]) & set(prov.columns),
            "Unexpected filter span columns in provenance")

    mapping = prov.merge(
        spans[columns], on=keys, how="left",
        validate="many_to_one", sort=False,
        indicator="_span_merge")

    mapping["span_matched"] = mapping["_span_merge"].eq("both")
    mapping = mapping.drop(columns="_span_merge")

    np.testing.assert_array_equal(mapping["row_id"], prov["row_id"])
    require(len(mapping) == len(prov), "Mapping coverage changed")

    return mapping


def load_recording(raw_root, key):
    path = (raw_root/key).resolve()

    require(path.is_relative_to(raw_root), "Escaping recording path")
    require(path.is_file(), f"Missing recording: {path}")

    digest = sha256(path)
    columns = ["Time", "PPG_Wrist_R", "PPG_Wrist_IR"]

    d = pd.read_csv(
        path, usecols=columns, float_precision="round_trip")

    t, red, ir = [
        d[col].to_numpy(dtype=np.float64) for col in columns]

    require(len(t) >= 3, "Insufficient recording samples")
    require(np.isfinite(t).all(), "Nonfinite timestamps")
    require(np.all(np.diff(t) > 0.), "Nonincreasing timestamps")

    require(sha256(path) == digest, "Recording changed during loading")

    return path, digest, t, red, ir


def get_bounds(row, n):
    require(bool(row["span_matched"]), "Missing recording/block span")

    a, b, s, e = [
        exact_index(row[col]) for col in (
            "sample_start",
            "sample_end_inclusive",
            "filter_sample_start",
            "filter_sample_end_inclusive",
        )]

    require(0 <= s <= a < b <= e < n,
            "Invalid target/filter span containment")

    return a, b, s, e


def uniform_span(t, red, ir, s, e):
    ts = t[s:e+1]
    rs = red[s:e+1]
    ins = ir[s:e+1]

    require(len(ts) >= 3, "Insufficient span samples")
    require(np.isfinite(ts).all(), "Nonfinite span timestamps")
    require(np.isfinite(rs).all(), "Nonfinite span red signal")
    require(np.isfinite(ins).all(), "Nonfinite span IR signal")
    require(np.all(np.diff(ts) > 0.), "Invalid span timestamps")

    # Preserve both endpoints and the original span sample count.
    u = np.linspace(ts[0], ts[-1], len(ts), dtype=np.float64)

    require(len(u) == e-s+1, "Uniform sample count changed")
    require(u[0] == ts[0] and u[-1] == ts[-1],
            "Uniform span endpoints changed")

    ru = np.interp(u, ts, rs)
    iu = np.interp(u, ts, ins)

    return lf.validate_inputs(u, ru, iu)


def filter_span(t, red, ir, s, e):
    u, ru, iu, fs = uniform_span(t, red, ir, s, e)

    require(np.ptp(ru) > lf.EPS, "Constant red span")
    require(np.ptp(iu) > lf.EPS, "Constant IR span")

    red_ac, red_dc = lf.filter_components(ru, fs)
    ir_ac, ir_dc = lf.filter_components(iu, fs)

    return u, red_ac, ir_ac, red_dc, ir_dc, fs


def window_features(filtered, left, right):
    u, red_ac, ir_ac, red_dc, ir_dc, fs = filtered

    require(u[0] <= left < right <= u[-1],
            "Target window outside filtered support")

    mask = (u >= left) & (u <= right)
    require(mask.sum() >= 3, "Insufficient target samples")

    ra, ia = red_ac[mask], ir_ac[mask]
    rd, idc = red_dc[mask], ir_dc[mask]

    r_fft = lf.fft_R(ra, ia, rd, idc, fs)
    red_rms, ir_rms = lf.rms(ra), lf.rms(ia)

    ratio = lf.positive_ratio(
        red_rms, ir_rms, "AC RMS red/IR ratio")

    return dict(
        R_fft=r_fft,
        AC_RMS_ratio=ratio,
        red_AC_RMS=red_rms,
        ir_AC_RMS=ir_rms,
        red_DC_mean=float(np.mean(rd)),
        ir_DC_mean=float(np.mean(idc)),
        fs=fs,
        n_uniform_samples=int(mask.sum()),
        uniform_start_time=float(u[mask][0]),
        uniform_end_time=float(u[mask][-1]))


def empty_features():
    return dict(
        R_fft=np.nan,
        AC_RMS_ratio=np.nan,
        red_AC_RMS=np.nan,
        ir_AC_RMS=np.nan,
        red_DC_mean=np.nan,
        ir_DC_mean=np.nan,
        fs=np.nan,
        n_uniform_samples=np.nan,
        uniform_start_time=np.nan,
        uniform_end_time=np.nan,
        window_start_time=np.nan,
        window_end_time=np.nan,
        n_raw_samples=np.nan,
        n_filter_raw_samples=np.nan,
        n_filter_uniform_samples=np.nan)


def base_record(row):
    return dict(
        row_id=row["row_id"],
        data_file=row["data_file"],
        recording_key=row["recording_key"],
        beat_group=row["beat_group"],
        block_id=row["block_id"],
        sample_start=row["sample_start"],
        sample_end_inclusive=row["sample_end_inclusive"],
        filter_sample_start=row["filter_sample_start"],
        filter_sample_end_inclusive=row["filter_sample_end_inclusive"],
        span_matched=bool(row["span_matched"]),
        valid=False,
        status="invalid",
        error_type="",
        error="",
        **empty_features())


def invalid_record(row, exc):
    record = base_record(row)
    record["error_type"] = type(exc).__name__
    record["error"] = str(exc)
    return record


def extract_row(row, t, red, ir, cache):
    record = base_record(row)

    try:
        a, b, s, e = get_bounds(row, len(t))
        key = (s, e)

        if key not in cache:
            try:
                cache[key] = (filter_span(t, red, ir, s, e), None)
            except (ValueError, FloatingPointError) as exc:
                cache[key] = (None, exc)

        filtered, error = cache[key]

        if error is not None:
            raise error

        values = window_features(filtered, t[a], t[b])

        record.update(
            n_raw_samples=b-a+1,
            n_filter_raw_samples=e-s+1,
            n_filter_uniform_samples=len(filtered[0]),
            window_start_time=float(t[a]),
            window_end_time=float(t[b]),
            **values)

        record.update(valid=True, status="valid")

    except (ValueError, FloatingPointError) as exc:
        return invalid_record(row, exc)

    return record


def process_recording(raw_root, key, group):
    path = (raw_root/key).resolve()
    require(path.is_relative_to(raw_root), "Escaping recording path")

    try:
        path, digest, t, red, ir = load_recording(raw_root, key)

    except (OSError, ValueError) as exc:
        rows = [
            invalid_record(row, exc)
            for _, row in group.iterrows()
        ]

        audit = dict(
            recording_key=key,
            path=str(path),
            sha256=sha256(path) if path.is_file() else None,
            status="invalid",
            error=str(exc),
            n_raw_samples=np.nan,
            n_windows=len(group),
            n_valid=0,
            n_invalid=len(group),
            n_filter_spans=0,
            n_failed_filter_spans=0)

        return rows, audit

    cache = {}

    rows = [
        extract_row(row, t, red, ir, cache)
        for _, row in group.iterrows()
    ]

    require(sha256(path) == digest,
            "Recording changed during extraction")

    n_valid = sum(r["valid"] for r in rows)

    audit = dict(
        recording_key=key,
        path=str(path),
        sha256=digest,
        status="loaded",
        error="",
        n_raw_samples=len(t),
        n_windows=len(group),
        n_valid=n_valid,
        n_invalid=len(group)-n_valid,
        n_filter_spans=len(cache),
        n_failed_filter_spans=sum(
            error is not None for _, error in cache.values()))

    return rows, audit


def verify_output(result, mapping):
    require(len(result) == len(mapping), "Output row count changed")
    require(result["row_id"].is_unique, "Duplicate output IDs")

    np.testing.assert_array_equal(
        result["row_id"], mapping["row_id"])

    np.testing.assert_array_equal(
        result["recording_key"], mapping["recording_key"])

    np.testing.assert_array_equal(
        result["block_id"], mapping["block_id"])

    valid = result["valid"].to_numpy(dtype=bool)
    columns = ["R_fft", "AC_RMS_ratio"]

    require(np.isfinite(result.loc[valid, columns]).all().all(),
            "Nonfinite valid features")

    require(result.loc[valid, columns].gt(0.).all().all(),
            "Nonpositive valid features")

    require(result.loc[~valid, columns].isna().all().all(),
            "Invalid row contains computed features")

    require(result.loc[~valid, "error"].ne("").all(),
            "Invalid row missing failure reason")

    require(result.loc[valid, "span_matched"].all(),
            "Valid row has no matching filter span")

    np.testing.assert_array_equal(
        result.loc[valid, "n_filter_raw_samples"],
        result.loc[valid, "n_filter_uniform_samples"])


def build(raw_root, mapping):
    rows, recordings = [], []

    for key, group in mapping.groupby("recording_key", sort=False):
        records, audit = process_recording(raw_root, key, group)

        rows.extend(records)
        recordings.append(audit)

        print(
            f"{key}: {audit['n_valid']}/{len(group)} valid",
            flush=True)

    require(len(rows) == len(mapping), "Extraction coverage mismatch")

    result = pd.DataFrame(rows)
    require(result["row_id"].is_unique, "Duplicate extracted IDs")

    result = result.set_index("row_id").loc[
        mapping["row_id"]].reset_index()

    verify_output(result, mapping)

    return result, pd.DataFrame(recordings)


def summarize_failures(result):
    invalid = result.loc[~result["valid"]]

    return (
        invalid.groupby(["error_type", "error"], dropna=False)
        .size()
        .rename("n_rows")
        .reset_index()
        .sort_values("n_rows", ascending=False)
        .reset_index(drop=True))


def verify_csv_roundtrip(path, result):
    restored = read_csv(path)

    np.testing.assert_array_equal(
        restored["row_id"], result["row_id"])

    np.testing.assert_array_equal(
        restored["valid"], result["valid"])

    np.testing.assert_array_equal(
        restored["block_id"], result["block_id"])

    np.testing.assert_array_equal(
        restored[["R_fft", "AC_RMS_ratio"]].to_numpy(dtype=float),
        result[["R_fft", "AC_RMS_ratio"]].to_numpy(dtype=float))


def main():
    parser = argparse.ArgumentParser()

    for name in ("raw", "prov", "spans", "out"):
        parser.add_argument("--"+name, type=Path, required=True)

    args = parser.parse_args()
    raw_root = args.raw.resolve()
    out = args.out.resolve()

    require(raw_root.is_dir(), "Missing raw recording directory")
    require(not out.exists() or not any(out.iterdir()),
            "Output directory must be fresh")

    out.mkdir(parents=True, exist_ok=True)

    inputs = dict(
        provenance=args.prov.resolve(),
        spans=args.spans.resolve(),
        lit_features=Path(lf.__file__).resolve(),
        builder=Path(__file__).resolve())

    try:
        hashes = {k: sha256(p) for k, p in inputs.items()}

        mapping = load_mapping(args.prov, args.spans)
        result, recordings = build(raw_root, mapping)

        failures = summarize_failures(result)

        result.to_csv(out/"lit_features.csv", index=False)
        recordings.to_csv(out/"recording_audit.csv", index=False)
        failures.to_csv(out/"failure_summary.csv", index=False)

        verify_csv_roundtrip(out/"lit_features.csv", result)

        require(hashes == {k: sha256(p) for k, p in inputs.items()},
                "Inputs changed during extraction")

        for row in recordings.itertuples(index=False):
            if pd.notna(row.sha256):
                require(sha256(Path(row.path)) == row.sha256,
                        f"Raw recording changed: {row.recording_key}")

        n_valid = int(result["valid"].sum())
        n_invalid = len(result)-n_valid

        summary = dict(
            status="pass",
            n_input_rows=len(mapping),
            n_output_rows=len(result),
            n_valid_rows=n_valid,
            n_invalid_rows=n_invalid,
            valid_fraction=n_valid/len(result),
            n_unmatched_span_rows=int((~mapping["span_matched"]).sum()),
            n_recordings=len(recordings),
            n_filter_spans=int(recordings["n_filter_spans"].sum()),
            n_failed_filter_spans=int(
                recordings["n_failed_filter_spans"].sum()),
            n_rows_removed=0,
            all_row_ids_preserved=True,
            original_row_order_preserved=True,
            invalid_rows_preserved=True,
            invalid_feature_representation="NaN",
            invalid_rows_imputed=False,
            span_join_keys=["recording_key", "block_id"],
            span_join_cardinality="many_to_one",
            block_id_definition="beat_group*4//60",
            recording_key_definition="last_two_data_file_path_parts",
            inclusive_sample_bounds=True,
            uniform_resampling="linear_interpolation",
            uniform_grid_size="original_raw_span_sample_count",
            uniform_grid_endpoints_preserved=True,
            resampling_extrapolation=False,
            filtering_scope="saved_filter_span",
            feature_scope="original_target_window",
            AC_band_Hz=[lf.AC_LOW, lf.AC_HIGH],
            AC_order=lf.AC_ORDER,
            DC_cutoff_Hz=lf.DC_CUTOFF,
            DC_order=lf.DC_ORDER,
            zero_phase_filtering=True,
            FFT_frequency_selection="dominant_IR_cardiac_bin",
            FFT_DC_normalization="absolute_mean_filtered_DC",
            RMS_ratio_DC_normalized=False,
            csv_roundtrip_verified=True,
            predictive_model_training_performed=False,
            inputs={
                k: dict(path=str(p), sha256=hashes[k])
                for k, p in inputs.items()},
            outputs={
                p.name: sha256(p)
                for p in sorted(out.iterdir()) if p.is_file()})

        write_json(out/"summary.json", summary)

        print(f"\nTotal rows: {len(result)}")
        print(f"Valid rows: {n_valid}")
        print(f"Invalid rows: {n_invalid}")
        print(f"Valid fraction: {n_valid/len(result):.4%}")

        if n_invalid:
            print("\nFailure summary:")
            print(failures.to_string(index=False))

    except Exception as exc:
        write_json(out/"failure.json", dict(
            status="failed",
            error_type=type(exc).__name__,
            error=str(exc)))
        raise


if __name__ == "__main__":
    main()


# Run:
# python build_lit_features.py \
#     --raw raw_recordings \
#     --prov provenance.csv \
#     --spans filter_spans.csv \
#     --out literature_features
#
# Join:
#   provenance.data_file -> last two path components
#   provenance.beat_group -> beat_group*4//60
#   spans.data_file -> last two path components
#   spans.block_id -> integer block ID
#
# Uniform grid:
#   u = linspace(t[s], t[e], e-s+1)
#   fs = (e-s)/(t[e]-t[s])
#
# Outputs:
#   lit_features.csv
#   recording_audit.csv
#   failure_summary.csv
#   summary.json
#
# Implementation decisions and limitations:
# - Supports both Windows and Unix data_file path separators.
# - Assumes beat_group is zero-based.
# - Uses normalized data_file paths for both joining and raw loading.
# - Missing span matches, missing recordings, invalid bounds,
#   nonfinite optical spans and numerical feature failures retain
#   their original rows with NaN features and explicit error reasons.
# - Duplicate span keys, malformed identity fields and integrity
#   failures remain fatal because they prevent unambiguous mapping.
# - Failed filter spans are cached to avoid repeated failed filtering.
# - Nonfinite optical samples outside a requested span do not
#   invalidate that span.
# - Nonfinite or nonmonotonic recording timestamps invalidate
#   the recording.
# - A passing manifest indicates successful audited processing,
#   not necessarily that every row has valid features.
# - NaN features are serialized as empty CSV fields and restored
#   as NaN by pandas.
# - No dependency on extract_r or modification of lit_features.py.
# - No row removal, imputation, label use or predictive training.
# - Not execution-tested against the local CSVs.
