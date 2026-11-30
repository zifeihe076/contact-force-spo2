import argparse
import json
import math
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"src"))
from src.receipt import build_receipt
SCHEMA="cf-progress/1.0"
CPU_SLOTS=4
MAX_MEMORY_BYTES=16*1024**3
MAX_RUNTIME_SECONDS=2*60*60

def read_json(path):
    def reject_constant(value):raise ValueError(f"Invalid JSON constant: {value}")
    with Path(path).open(encoding="utf-8") as f:obj=json.load(f,parse_constant=reject_constant)
    if not isinstance(obj,dict):raise ValueError("Expected JSON object")
    return obj

def comparable(receipt):return {k:v for k,v in receipt.items() if k!="created_at"}

def numeric(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)):raise ValueError("Expected numeric resource measurement")
    if not math.isfinite(value) or value<0:raise ValueError("Invalid resource measurement")
    return value

def validate_resources(compute):
    errors=[];slots=compute.get("cpu_slots")
    if isinstance(slots,list):valid_slots=len(slots)==CPU_SLOTS and all(type(x)is int and x>=0 for x in slots) and len(set(slots))==CPU_SLOTS
    else:valid_slots=type(slots)is int and slots==CPU_SLOTS
    if not valid_slots:errors.append("Exactly four CPU slots are required")
    try:
        memory=numeric(compute["peak_rss_bytes"])
        if memory>MAX_MEMORY_BYTES:errors.append("Peak RSS exceeds 16 GiB")
    except (KeyError,TypeError,ValueError,OverflowError):errors.append("Missing or invalid peak_rss_bytes")
    try:
        elapsed=numeric(compute["elapsed_seconds"])
        if elapsed>MAX_RUNTIME_SECONDS:errors.append("Runtime exceeds two hours")
    except (KeyError,TypeError,ValueError,OverflowError):errors.append("Missing or invalid elapsed_seconds")
    threads=compute.get("torch_num_threads")
    if type(threads)is not int or not 1<=threads<=CPU_SLOTS:errors.append("torch_num_threads must be between 1 and 4")
    if str(compute.get("device","")).strip().lower()!="cpu":errors.append("Execution device must be CPU")
    if compute.get("cpu_only")is not True:errors.append("cpu_only must explicitly be true")
    if compute.get("cuda_initialized")is not False:errors.append("cuda_initialized must explicitly be false")
    return errors

def validate_claims(receipt):
    errors=[];claims=receipt.get("claims",{})
    if not isinstance(claims,dict):return ["Invalid claims object"]
    for claim_type,risk_tier,status in (("observational","low","supported"),("deferred","high","deferred")):
        items=claims.get(claim_type)
        if not isinstance(items,list):errors.append(f"Missing {claim_type} claims");continue
        for i,claim in enumerate(items):
            label=f"{claim_type}[{i}]"
            if not isinstance(claim,dict):errors.append(f"Invalid claim: {label}");continue
            if claim.get("claim_type")!=claim_type:errors.append(f"Incorrect claim_type: {label}")
            if claim.get("risk_tier")!=risk_tier:errors.append(f"Incorrect risk_tier: {label}")
            if claim.get("status")!=status:errors.append(f"Incorrect claim status: {label}")
    return errors

def validate_gate(receipt):
    errors=[];gate=receipt.get("summaries",{}).get("gate",{})
    def count(key):
        value=gate.get(key)
        if type(value)is not int or value<0:errors.append(f"Missing or invalid gate count: {key}");return 0
        return value
    rows=count("rows");acts=count("act");defers=count("defer");clean=count("clean");injected=count("fault")
    faulty_acts=count("faulty_act");repaired_acts=count("repaired_act");valid_acts=count("valid_act");valid_defers=count("valid_defer")
    if rows==0:errors.append("No trace rows observed")
    if acts==0:errors.append("ACT policy was not exercised")
    if injected==0:errors.append("No injected faults observed")
    if acts+defers!=rows:errors.append("Action counts do not match trace rows")
    if clean+injected!=rows:errors.append("Clean/fault counts do not match trace rows")
    if valid_acts!=acts:errors.append("Not all ACT events are valid")
    if valid_defers!=defers:errors.append("Not all DEFER events are valid")
    if faulty_acts>min(acts,injected):errors.append("Inconsistent faulty ACT count")
    if repaired_acts!=faulty_acts:errors.append("Faulty ACT without verified repair")
    for key in ("invalid_rows","invalid_act","invalid_defer"):
        if count(key)!=0:errors.append(f"Nonzero gate violation count: {key}")
    violations=gate.get("violation_counts")
    if not isinstance(violations,dict):errors.append("Missing or invalid violation_counts")
    elif any(type(v)is not int or v!=0 for v in violations.values()):errors.append("Trace policy violations detected")
    return errors

def validate(path,strict=False,root=ROOT):
    root=Path(root).resolve();path=(root/Path(path)).resolve()
    path=(path/"receipt.json").resolve() if path.is_dir() else path;errors=[]
    try:path.relative_to(root)
    except ValueError:return ["Receipt path escapes the project root"]
    try:saved=read_json(path)
    except (OSError,ValueError) as exc:return [f"Cannot read receipt: {exc}"]
    if saved.get("schema")!=SCHEMA:errors.append(f"Expected schema {SCHEMA}")
    run_dir=saved.get("run_dir")
    if not isinstance(run_dir,str) or not run_dir.strip():return errors+["Missing or invalid run_dir"]
    try:
        relative_dir=Path(run_dir)
        if relative_dir.is_absolute() or relative_dir.drive:raise ValueError("run_dir must be project-root-relative")
        if ".." in relative_dir.parts:raise ValueError("Parent traversal is forbidden")
        out=(root/relative_dir).resolve();normalized=out.relative_to(root).as_posix()
        if normalized!=run_dir:raise ValueError("run_dir must be canonical and relative")
        if out==root:raise ValueError("run_dir cannot be the project root")
        if not out.is_dir():raise ValueError("Run directory does not exist")
    except (OSError,ValueError,RuntimeError) as exc:return errors+[f"Invalid run_dir: {exc}"]
    try:rebuilt=build_receipt(out,root,write=False)
    except Exception as exc:return errors+[f"Receipt reconstruction failed: {type(exc).__name__}: {exc}"]
    original=comparable(saved);reconstructed=comparable(rebuilt)
    for key in sorted(original.keys()|reconstructed.keys()):
        if key not in original:errors.append(f"Missing receipt field: {key}")
        elif key not in reconstructed:errors.append(f"Unexpected receipt field: {key}")
        elif json.dumps(original[key],sort_keys=True,allow_nan=False)!=json.dumps(reconstructed[key],sort_keys=True,allow_nan=False):errors.append(f"Receipt mismatch: {key}")
    if strict:
        if rebuilt.get("faults")!=[]:errors.append("Receipt contains validation faults")
        status=rebuilt.get("status")
        if status in {"failed","unexercised"}:errors.append(f"Rejected receipt status: {status}")
        elif status!="observational_only":errors.append(f"Unknown receipt status: {status}")
        risk=rebuilt.get("risk",{})
        if risk.get("provenance_verified")is not True:errors.append("Input provenance is not verified")
        if risk.get("trace_validated")is not True:errors.append("Trace validation failed")
        for obligation in rebuilt.get("obligations",[]):
            if obligation.get("status")=="failed":errors.append(f"Failed obligation: {obligation.get('id')}")
        errors.extend(validate_claims(rebuilt));errors.extend(validate_gate(rebuilt))
        try:
            compute_path=(out/"compute.json").resolve();compute_path.relative_to(root)
            errors.extend(validate_resources(read_json(compute_path)))
        except (OSError,ValueError,RuntimeError) as exc:errors.append(f"Cannot validate compute resources: {exc}")
    return errors

def main():
    parser=argparse.ArgumentParser(description="Recompute and validate a CF progress receipt.")
    parser.add_argument("path",type=Path,help="Run directory or receipt.json path")
    parser.add_argument("--strict",action="store_true",help="Enforce provenance, trace, claim and resource policies")
    args=parser.parse_args();errors=validate(args.path,strict=args.strict)
    if errors:
        print("VALIDATION FAILED",file=sys.stderr)
        for error in errors:print(f"  - {error}",file=sys.stderr)
        return 1
    print("VALIDATION PASSED");return 0

if __name__=="__main__":sys.exit(main())
