import csv
import hashlib
import io
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

def build_receipt(out,root,write=True):
    root=Path(root).resolve();out=(root/Path(out)).resolve();run_dir=out.relative_to(root).as_posix()
    evidence,faults,observational,deferred=[],[],[],[]
    summaries,hashed={},{}
    checks=("final_input_ok","final_model_ok","final_policy_ok")
    required={"action","prediction","fault","repair_verified",*checks}
    def resolve(path):
        path=(root/Path(path)).resolve();path.relative_to(root);return path
    def relative(path):
        return resolve(path).relative_to(root).as_posix()
    def fail(file,reason,**extra):
        faults.append({"file":file,"reason":reason,**extra})
    def hash_file(path,kind):
        path=resolve(path);name=relative(path)
        if name not in hashed:
            digest,size=hashlib.sha256(),0
            with path.open("rb") as f:
                for chunk in iter(lambda:f.read(1024*1024),b""):
                    digest.update(chunk);size+=len(chunk)
            item={"path":name,"kind":kind,"sha256":digest.hexdigest(),"bytes":size}
            hashed[name]=item;evidence.append(item)
        return hashed[name]
    def register(path,kind):
        try:return hash_file(path,kind)
        except (OSError,ValueError,TypeError) as exc:
            fail(kind,"Missing or invalid evidence",error_type=type(exc).__name__);return None
    def read_json(path,kind):
        hash_file(path,kind);obj=json.loads(resolve(path).read_text(encoding="utf-8-sig"))
        if not isinstance(obj,dict):raise ValueError("Expected JSON object")
        return obj
    def boolean(value):
        value=str(value).strip().lower()
        if value in {"true","1","1.0","yes"}:return True
        if value in {"false","0","0.0","no"}:return False
        raise ValueError("Invalid boolean")
    def prediction_ok(value):
        try:
            x=float(value);return math.isfinite(x) and 90<=x<=100
        except (ValueError,TypeError):return False
    def sanitize(value):
        if isinstance(value,dict):return {k:sanitize(v) for k,v in value.items()}
        if isinstance(value,list):return [sanitize(v) for v in value]
        if isinstance(value,float) and not math.isfinite(value):return None
        if isinstance(value,str) and Path(value).is_absolute():
            try:return relative(value)
            except (OSError,ValueError):return "<external-path>"
        return value
    def integer_set(values):
        if not isinstance(values,(list,tuple)) or not values:raise ValueError("Expected nonempty selection list")
        if any(isinstance(v,bool) for v in values):raise ValueError("Boolean selection is invalid")
        result={int(str(v)) for v in values}
        if len(result)!=len(values):raise ValueError("Duplicate selection")
        return result
    compute_path=out/"compute.json";compute,config={},{};compute_ok=False;provenance_start=len(faults)
    try:
        compute=read_json(compute_path,"compute");summaries["compute"]=sanitize(compute);compute_ok=True
    except (OSError,ValueError) as exc:
        fail(relative(compute_path),"Invalid compute metadata",error_type=type(exc).__name__)
    config_path=compute.get("config_path");npz_path=compute.get("npz_path");index_path=compute.get("index_path")
    try:config=read_json(config_path,"config")
    except (OSError,ValueError,TypeError) as exc:fail("config","Invalid configuration evidence",error_type=type(exc).__name__)
    register(npz_path,"npz");index_evidence=register(index_path,"model_index")
    selected,matched,verified_pairs=set(),set(),set();checkpoint_hashes=set();hash_mismatches=0
    try:
        seeds=integer_set(config["seeds"]);folds=integer_set(config["folds"]);selected={(s,f) for s in seeds for f in folds}
    except (KeyError,ValueError,TypeError) as exc:fail("config","Invalid seed/fold selection",error_type=type(exc).__name__)
    if index_evidence and selected:
        index_name=index_evidence["path"]
        try:
            with resolve(index_path).open(encoding="utf-8-sig",newline="") as f:
                reader=csv.DictReader(f,strict=True);fields=reader.fieldnames or []
                if not {"seed","Fold","model_path","sha256"}.issubset(fields):raise ValueError("Missing index columns")
                if len(fields)!=len(set(fields)):raise ValueError("Duplicate index columns")
                for row in reader:
                    line=reader.line_num
                    if None in row or None in row.values():fail(index_name,"Malformed index row",line=line);continue
                    try:pair=(int(row["seed"]),int(row["Fold"]))
                    except (ValueError,TypeError):fail(index_name,"Invalid seed/fold",line=line);continue
                    if pair not in selected:continue
                    if pair in matched:fail(index_name,"Duplicate selected checkpoint",seed=pair[0],fold=pair[1],line=line);continue
                    matched.add(pair);model_path=row["model_path"].strip();expected=row["sha256"].strip().lower()
                    if not model_path:fail(index_name,"Empty model path",line=line);continue
                    if len(expected)!=64 or any(c not in "0123456789abcdef" for c in expected):fail(index_name,"Invalid indexed SHA-256",line=line);continue
                    item=register(model_path,"checkpoint")
                    if item is None:continue
                    checkpoint_hashes.add(item["path"])
                    if item["sha256"]!=expected:
                        hash_mismatches+=1;fail(item["path"],"Checkpoint SHA-256 mismatch",seed=pair[0],fold=pair[1])
                    else:verified_pairs.add(pair)
            for seed,fold in sorted(selected-matched):fail(index_name,"Missing selected checkpoint",seed=seed,fold=fold)
        except (OSError,ValueError,csv.Error) as exc:fail(index_name,"Invalid model index",error_type=type(exc).__name__)
    provenance_ok=len(faults)==provenance_start and bool(selected) and verified_pairs==selected
    summaries["provenance"]={"selected_pairs":len(selected),"matched_pairs":len(matched),"verified_pairs":len(verified_pairs),"unique_checkpoints_hashed":len(checkpoint_hashes),"missing_pairs":len(selected-matched),"hash_mismatches":hash_mismatches}
    gate_start=len(faults);gate_files=sorted((out/"gate").glob("*.csv"));trace_path=out/"gate"/"act_defer_traces.csv";trace_name=relative(trace_path)
    for path in gate_files:register(path,"trace" if path==trace_path else "gate")
    counts=Counter({k:0 for k in ("rows","act","defer","clean","fault","repair_verified","faulty_act","repaired_act","valid_act","invalid_act","valid_defer","invalid_defer","invalid_rows")})
    fault_counts=Counter();check_failures=Counter();violations=Counter()
    try:
        hash_file(trace_path,"trace");reader=csv.DictReader(io.StringIO(trace_path.read_text(encoding="utf-8-sig")),strict=True)
        fields=reader.fieldnames or []
        if not required.issubset(fields):raise ValueError("Missing trace columns")
        if len(fields)!=len(set(fields)):raise ValueError("Duplicate trace columns")
        for row in reader:
            counts["rows"]+=1;line=reader.line_num
            if None in row or None in row.values():counts["invalid_rows"]+=1;fail(trace_name,"Malformed trace row",line=line);continue
            action=row["action"].strip().lower();fault=row["fault"].strip().lower();prediction=row["prediction"].strip();faulty=fault!="clean"
            counts["fault" if faulty else "clean"]+=1
            if faulty:fault_counts[fault or "<empty>"]+=1
            if action not in {"act","defer"}:counts["invalid_rows"]+=1;fail(trace_name,"Unknown action",line=line);continue
            counts[action]+=1;counts["faulty_act"]+=int(action=="act" and faulty)
            try:flags={k:boolean(row[k]) for k in checks};repaired=boolean(row["repair_verified"])
            except ValueError:
                counts["invalid_rows"]+=1;counts[f"invalid_{action}"]+=1;violations["invalid_boolean"]+=1;fail(trace_name,"Invalid boolean",line=line);continue
            counts["repair_verified"]+=int(repaired);check_failures.update(k for k,v in flags.items() if not v);errors=[]
            if action=="act":
                errors.extend(k for k,v in flags.items() if not v)
                if not prediction_ok(prediction):errors.append("prediction_range")
                if faulty and not repaired:errors.append("unverified_repair")
                counts["repaired_act"]+=int(faulty and repaired)
            elif prediction:errors.append("nonempty_deferred_prediction")
            if errors:
                counts[f"invalid_{action}"]+=1;violations.update(errors);fail(trace_name,"Policy violation",line=line,violations=errors)
            else:counts[f"valid_{action}"]+=1
        if not counts["rows"]:fail(trace_name,"Empty trace")
    except (OSError,ValueError,csv.Error) as exc:fail(trace_name,"Invalid or unreadable trace",error_type=type(exc).__name__)
    gate_ok=len(faults)==gate_start and counts["rows"]>0 and counts["invalid_rows"]==0 and counts["invalid_act"]==0 and counts["invalid_defer"]==0 and counts["valid_act"]+counts["valid_defer"]==counts["rows"]
    def rate(a,b):return a/b if b else None
    summaries["gate"]={**dict(counts),"csv_files":len(gate_files),"validated_trace":trace_name,"fault_counts":dict(fault_counts),"check_failures":dict(check_failures),"violation_counts":dict(violations),"act_rate":rate(counts["act"],counts["rows"]),"defer_rate":rate(counts["defer"],counts["rows"]),"fault_rate":rate(counts["fault"],counts["rows"]),"invalid_act_rate":rate(counts["invalid_act"],counts["act"]),"invalid_defer_rate":rate(counts["invalid_defer"],counts["defer"]),"faulty_act_repair_rate":rate(counts["repaired_act"],counts["faulty_act"])}
    verified=compute_ok and provenance_ok and gate_ok
    obligations=[{"id":"O1","requirement":"Readable compute metadata","status":"satisfied" if compute_ok else "failed"},{"id":"O2","requirement":"Hashed configuration, NPZ and model index","status":"satisfied" if provenance_ok else "failed"},{"id":"O3","requirement":"Selected checkpoints match indexed SHA-256","status":"satisfied" if provenance_ok else "failed"},{"id":"O4","requirement":"Valid trace evidence","status":"satisfied" if gate_ok else "failed"}]
    for oid,claim,exercised in (("O5","Recorded ACT implies all final checks and finite prediction in [90, 100]",counts["act"]),("O6","Recorded DEFER implies empty prediction",counts["defer"]),("O7","Recorded faulty ACT implies verified repair",counts["faulty_act"])):
        status="failed" if not verified else "satisfied" if exercised else "unexercised"
        obligations.append({"id":oid,"requirement":claim,"status":status});item={"claim":claim,"evidence":[trace_name]}
        if status=="satisfied":observational.append({**item,"status":"supported"})
        else:deferred.append({**item,"status":"deferred","reason":status})
    for claim in ("Predictive superiority over baseline","Causal identification of contact force effects","Generalization to unseen subjects","Clinical validity","Universal safety beyond recorded executions"):
        deferred.append({"claim":claim,"status":"deferred","reason":"Not established by recorded evidence"})
    for claim in observational:
        claim["claim_type"] = "observational"
        claim["risk_tier"] = "low"
    for claim in deferred:
        claim["claim_type"] = "deferred"
        claim["risk_tier"] = "high"
    receipt={"schema":"cf-progress/1.0","created_at":datetime.now(timezone.utc).isoformat(),"run_dir":run_dir,"status":"failed" if not verified else "unexercised" if not counts["act"] else "observational_only","evidence":sorted(evidence,key=lambda e:e["path"]),"claims":{"observational":observational,"deferred":deferred},"risk":{"level":"high" if not verified else "undetermined","provenance_verified":provenance_ok,"trace_validated":gate_ok,"invalid_act_count":counts["invalid_act"],"invalid_defer_count":counts["invalid_defer"],"unverified_repair_count":violations["unverified_repair"],"checkpoint_hash_mismatches":hash_mismatches,"scientific_validity":"unverified","causal_validity":"unverified"},"obligations":obligations,"policy":{"default":"defer","allowed_actions":["act","defer"],"clean_fault_marker":"clean","act_requires":{**dict.fromkeys(checks,True),"finite_prediction":True,"prediction_range":[90,100],"inclusive_bounds":True,"repair_verified_if_faulty":True},"defer_requires":{"empty_prediction":True},"validated_trace":trace_name,"checkpoint_selection":"configured_seeds_and_folds","verify_indexed_sha256":True,"fail_closed_on_invalid_evidence":True,"embed_csv_rows":False,"path_base":"project_root","hash_algorithm":"sha256"},"faults":faults,"summaries":summaries}
    if write:
        out.mkdir(parents=True,exist_ok=True);tmp=out/"receipt.json.tmp"
        tmp.write_text(json.dumps(receipt,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8");tmp.replace(out/"receipt.json")
    return receipt
