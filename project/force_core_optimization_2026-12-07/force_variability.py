# force_variability.py
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from extract_r import require, evidence, sha256, write_json

PRESSURE_FACTOR = 0.0044482216152605
SD_KEY = "contact_force_sd"
KEYS = ["row_id", "subject", "data_file",
        "sample_start", "sample_end_inclusive"]


def register(inputs, key, path):
    path = Path(path).resolve()
    require(path.is_file(), f"Missing input: {path}")
    ev = evidence(path)
    require(key not in inputs or inputs[key]==ev, f"Changed input: {key}")
    inputs[key] = ev
    return path


def verify_hashes(inputs):
    for k,v in inputs.items():
        require(sha256(v["path"])==v["sha256"], f"Changed input: {k}")


def resolve_raw(root, source):
    # Same last-two-path-components convention as the WF preparation.
    parts = str(source).replace("\\","/").split("/")
    path = root.joinpath(*parts[-2:]).resolve()
    require(path.is_relative_to(root.resolve()), "Escaping raw path")
    require(path.is_file(), f"Missing raw file: {path}")
    return path

def load_npz(path):
    with np.load(path,allow_pickle=False) as z:
        arrays = {k:z[k].copy() for k in z.files}

    required = {"Sub","SpO2_mean","contact_force_mean"}
    require(required<=set(arrays), "Missing NPZ arrays")
    require(SD_KEY not in arrays, f"Existing array: {SD_KEY}")

    y = arrays["SpO2_mean"].reshape(-1)
    F = arrays["contact_force_mean"].reshape(-1)
    s = arrays["Sub"].reshape(-1)
    ids = arrays.get("row_id",np.arange(len(y))).reshape(-1)

    require(len(y)==len(F)==len(s)==len(ids)>0, "NPZ length mismatch")
    require(all(np.isfinite(x).all() for x in (y,F,s,ids)), "Nonfinite NPZ")
    require(np.equal(ids,np.floor(ids)).all(), "Invalid row IDs")
    require(len(np.unique(ids))==len(ids), "Duplicate row IDs")

    ref = pd.DataFrame(dict(row_id=ids.astype(np.int64),
                            subject=s,y_true=y,force_mean=F))
    return arrays,ref

def load_provenance(path,ref):
    p = pd.read_csv(path,float_precision="round_trip")
    require(set(KEYS)<=set(p), "Missing provenance columns")
    require(not p[KEYS].isna().any().any(), "Missing provenance values")

    for k in ("row_id","subject","sample_start","sample_end_inclusive"):
        x = pd.to_numeric(p[k],errors="raise")
        require(np.isfinite(x).all() and x.mod(1).eq(0).all(), f"Invalid {k}")
        p[k] = x.astype(np.int64)

    require(not p.row_id.duplicated().any(), "Duplicate provenance IDs")
    require(p.sample_start.ge(0).all(), "Negative sample start")
    require(p.sample_end_inclusive.ge(p.sample_start).all(), "Invalid span")
    np.testing.assert_array_equal(np.sort(p.row_id),np.sort(ref.row_id))

    p = p.merge(ref,on="row_id",suffixes=("","_npz"),validate="one_to_one")
    np.testing.assert_array_equal(p.subject,p.subject_npz)
    return p.drop(columns="subject_npz")

def pressure_statistics(pressure,start,end):
    require(0<=start<=end<len(pressure), "Pressure span out of bounds")

    # Zero-based inclusive span; no filtering or interpolation.
    x = pressure[start:end+1]
    require(len(x)==end-start+1, "Span length mismatch")
    require(np.isfinite(x).all(), "Nonfinite pressure inside span")

    x = x.astype(np.float64)
    sd = 0.0 if np.ptp(x)==0 else float(np.std(x,ddof=0))
    return dict(
        n_samples=len(x),
        pressure_mean_N=float(x.mean()),
        pressure_sd_N=sd,
        pressure_variance_N2=sd**2,
        pressure_min_N=float(x.min()),
        pressure_max_N=float(x.max()),
        constant_pressure=bool(np.ptp(x)==0)
    )

def process_recording(g,root,inputs):
    source = g.data_file.iloc[0]
    path = resolve_raw(root,source)
    register(inputs,f"raw/{path}",path)

    d = pd.read_csv(path,usecols=["Pressure"],dtype={"Pressure":np.float32})
    pressure = d.Pressure.to_numpy()*np.float32(PRESSURE_FACTOR)

    records = []
    for r in g.itertuples(index=False):
        stats = pressure_statistics(
            pressure,r.sample_start,r.sample_end_inclusive)

        records.append(dict(
            row_id=int(r.row_id),subject=int(r.subject),
            data_file=str(r.data_file),
            sample_start=int(r.sample_start),
            sample_end_inclusive=int(r.sample_end_inclusive),
            y_true=float(r.y_true),force_mean=float(r.force_mean),
            **stats,
            mean_difference_N=stats["pressure_mean_N"]-float(r.force_mean)
        ))

    audit = dict(data_file=str(source),raw_path=str(path),
                 raw_sha256=sha256(path),n_raw_samples=len(pressure),
                 n_segments=len(records),inclusive_spans_verified=True)
    return records,audit

def extract_variability(p,root,inputs):
    records,audits = [],[]
    for source,g in p.groupby("data_file",sort=True):
        r,a = process_recording(g,root,inputs)
        records.extend(r)
        audits.append(a)

    rows = pd.DataFrame(records)
    audit = pd.DataFrame(audits)
    require(len(rows)==len(p), "Segment coverage")
    require(not rows.row_id.duplicated().any(), "Duplicate extracted IDs")
    require(audit.n_segments.sum()==len(p), "Recording coverage")
    require(np.isfinite(rows.pressure_sd_N).all(), "Nonfinite pressure SD")
    require(rows.pressure_sd_N.ge(0).all(), "Negative pressure SD")
    np.testing.assert_array_equal(
        rows.n_samples,rows.sample_end_inclusive-rows.sample_start+1)
    return rows,audit

def align_rows(rows,ref):
    # Restore original NPZ order, not sorted row-ID order.
    rows = rows.set_index("row_id").loc[ref.row_id].reset_index()

    for k in ("row_id","subject","y_true","force_mean"):
        np.testing.assert_array_equal(rows[k],ref[k])

    require(len(rows)==len(ref), "Final row coverage")
    return rows


def save_npz(path,arrays,rows):
    output = dict(arrays)
    shape = arrays["contact_force_mean"].shape
    output[SD_KEY] = rows.pressure_sd_N.to_numpy(np.float64).reshape(shape)
    np.savez_compressed(path,**output)

    with np.load(path,allow_pickle=False) as z:
        require(set(z.files)==set(arrays)|{SD_KEY}, "Output array coverage")
        for k,x in arrays.items():
            require(z[k].shape==x.shape and z[k].dtype==x.dtype,
                    f"Changed shape or dtype: {k}")
            require(z[k].tobytes()==x.tobytes(), f"Changed original array: {k}")
        np.testing.assert_array_equal(
            z[SD_KEY].reshape(-1),rows.pressure_sd_N.to_numpy())

def summarize(rows):
    records = []
    groups = [("pooled",rows)]
    groups.extend((str(s),g) for s,g in rows.groupby("subject"))

    for subject,g in groups:
        x = g.pressure_sd_N.to_numpy(float)
        records.append(dict(
            subject=subject,n_rows=len(g),
            mean_SD_N=float(x.mean()),
            median_SD_N=float(np.median(x)),
            min_SD_N=float(x.min()),max_SD_N=float(x.max()),
            q05_SD_N=float(np.quantile(x,.05)),
            q95_SD_N=float(np.quantile(x,.95)),
            n_zero_SD=int((x==0).sum()),
            n_positive_SD=int((x>0).sum())
        ))
    return pd.DataFrame(records)

def main():
    parser = argparse.ArgumentParser()
    for k in ("raw","provenance","npz","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    args = parser.parse_args()
    require(not args.out.exists(), "Output directory must be fresh")

    inputs = {}
    npz = register(inputs,"npz",args.npz)
    prov = register(inputs,"provenance",args.provenance)
    register(inputs,"source/force_variability",__file__)

    arrays,ref = load_npz(npz)
    p = load_provenance(prov,ref)
    rows,audit = extract_variability(p,args.raw.resolve(),inputs)
    rows = align_rows(rows,ref)
    stats = summarize(rows)

    verify_hashes(inputs)
    args.out.mkdir(parents=True,exist_ok=False)
    save_npz(args.out/npz.name,arrays,rows)

    tables = dict(
        force_variability=rows,
        recording_audit=audit,
        force_variability_statistics=stats)

    for name,t in tables.items():
        t.to_csv(args.out/f"{name}.csv",index=False,float_format="%.17g")

    saved = pd.read_csv(args.out/"force_variability.csv",
                        float_precision="round_trip")
    for k in ("row_id","subject","y_true","force_mean","pressure_sd_N"):
        np.testing.assert_array_equal(saved[k],rows[k])

    write_json(args.out/"summary.json",dict(
        status="pass",n_rows=len(rows),n_subjects=int(rows.subject.nunique()),
        n_recordings=len(audit),pressure_conversion_factor=PRESSURE_FACTOR,
        pressure_input_dtype="float32",SD_accumulation_dtype="float64",
        pressure_unit="N",SD_ddof=0,SD_key=SD_KEY,
        span_definition="zero_based_inclusive_sample_span",
        weighting="equal_sample",output_npz=npz.name,
        n_zero_SD=int(rows.pressure_sd_N.eq(0).sum()),
        n_rows_dropped=0,screening_applied=False,
        original_arrays_bytewise_preserved=True,
        original_mean_force_preserved=True,original_labels_preserved=True,
        original_row_order_preserved=True,row_ids_verified=True,
        mean_force_replaced=False,mean_force_independently_verified=False,
        pressure_unit_assumption_verified=False,
        table_counts={k:len(v) for k,v in tables.items()}))

    verify_hashes(inputs)
    write_json(args.out/"hashes.json",dict(inputs=inputs,outputs={
        f.name:sha256(f) for f in sorted(args.out.iterdir()) if f.is_file()}))
    print(stats.round(6).to_string(index=False))
    print(f"PASS: {len(rows)} segments; all original NPZ arrays preserved")


if __name__=="__main__":
    main()

# Output:
# wf_features.npz                 Original arrays + contact_force_sd
# force_variability.csv           Row-level pressure statistics
# recording_audit.csv             Recording coverage and raw hashes
# force_variability_statistics.csv
# summary.json
# hashes.json
#
# SD = population standard deviation of converted Pressure samples
#      from sample_start through sample_end_inclusive.
#
# Uses the specified conversion factor and existing float32 conversion
# convention, followed by float64 SD accumulation.
# Constant and singleton spans have exactly zero SD.
# Negative pressure values are retained.
# Original mean force, labels, features and row IDs remain unchanged.
# Recomputed pressure means are diagnostic only.
# This is sample-weighted SD, not time-weighted SD.
# Assumes zero-based inclusive provenance indices and mlbf input units.
# Missing/nonfinite pressure within a selected span aborts extraction.
# Not execution-tested.

