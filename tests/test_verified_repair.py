from copy import deepcopy
from unittest.mock import Mock
import pytest
from src.decision import verified_repair

@pytest.fixture
def record():
    return {"id":"sample-001","x":[1.,2.,3.,4.,5.],"force":1.,"source_hash":"a"*64,"model_hash":"b"*64}

@pytest.fixture
def policy():
    return {"hash":"c"*64,"force_bounds":[0,2]}

@pytest.fixture
def verifiers():
    return {k:Mock(return_value=True) for k in ("verify_source","verify_model","verify_policy","verify_repair")}

def assert_decision(result,stage,expected):
    decision=result[stage]
    assert decision["decision"]==expected
    assert set(decision["checks"])=={"input","model","policy"}
    assert set(decision["failed_checks"])=={n for n,ok in decision["checks"].items() if not ok}
    if expected=="accept":
        assert all(decision["checks"].values())
    else:
        assert decision["failed_checks"]

def assert_rejected(result,attempted=True):
    assert_decision(result,"before","defer")
    assert_decision(result,"after","defer")
    assert result["repair_attempted"] is attempted
    assert result["repair_verified"] is False

def test_valid_record_needs_no_repair(record,policy,verifiers):
    repair=Mock();original=deepcopy(record)
    result=verified_repair(record,policy,repair,**verifiers)
    assert_decision(result,"before","accept");assert_decision(result,"after","accept")
    assert result["record"]==original
    assert result["repair_attempted"] is False
    assert result["repair_verified"] is False
    repair.assert_not_called();verifiers["verify_repair"].assert_not_called()

def test_successful_repair(record,policy,verifiers):
    record.pop("force");original=deepcopy(record);candidate={**record,"force":1.}
    repair=Mock(return_value=candidate)
    result=verified_repair(record,policy,repair,**verifiers)
    assert_decision(result,"before","defer");assert_decision(result,"after","accept")
    assert result["before"]["checks"]["input"] is False
    assert result["after"]["checks"]["input"] is True
    assert result["repair_attempted"] is True
    assert result["repair_verified"] is True
    assert result["record"]==candidate
    assert result["record"]["id"]==original["id"]
    assert result["record"]["model_hash"]==original["model_hash"]
    repair.assert_called_once();verifiers["verify_repair"].assert_called_once()

def test_only_one_repair_attempt(record,policy,verifiers):
    record.pop("force");repair=Mock(return_value=deepcopy(record))
    result=verified_repair(record,policy,repair,**verifiers)
    assert_decision(result,"before","defer");assert_decision(result,"after","defer")
    assert result["repair_attempted"] is True
    repair.assert_called_once()

@pytest.mark.parametrize("field,value",[("id","different-id"),("model_hash","d"*64)])
def test_repair_preserves_identity(record,policy,verifiers,field,value):
    record.pop("force");original=deepcopy(record);candidate={**record,"force":1.,field:value}
    repair=Mock(return_value=candidate)
    result=verified_repair(record,policy,repair,**verifiers)
    assert_rejected(result)
    assert result["record"]["id"]==original["id"]
    assert result["record"]["model_hash"]==original["model_hash"]
    repair.assert_called_once()

@pytest.mark.parametrize("field",["id","model_hash"])
def test_repair_cannot_remove_identity(record,policy,verifiers,field):
    record.pop("force");original=deepcopy(record);candidate={**record,"force":1.};candidate.pop(field)
    repair=Mock(return_value=candidate)
    result=verified_repair(record,policy,repair,**verifiers)
    assert_rejected(result)
    assert result["record"][field]==original[field]
    repair.assert_called_once()

@pytest.mark.parametrize("updates",[{"force":None},{"force":float("nan")},{"force":float("inf")},{"force":-1.},{"force":3.},{"force":1.,"source_hash":"invalid"},{"force":1.,"x":[1.,2.,3.,4.]},{"force":1.,"x":[1.,2.,3.,4.,-1.]}])
def test_repaired_input_is_revalidated(record,policy,verifiers,updates):
    record.pop("force");candidate={**record,**updates};repair=Mock(return_value=candidate)
    result=verified_repair(record,policy,repair,**verifiers)
    assert_decision(result,"before","defer");assert_decision(result,"after","defer")
    assert result["repair_attempted"] is True
    repair.assert_called_once()

def contains_candidate(args,kwargs,candidate):
    return any(isinstance(v,dict) and v==candidate for v in (*args,*kwargs.values()))

def test_source_verification_checks_candidate(record,policy,verifiers):
    original=deepcopy(record);candidate={**record,"source_hash":"d"*64};repair=Mock(return_value=candidate);observed=[]
    def verify_source(*args,**kwargs):
        if contains_candidate(args,kwargs,original):
            observed.append("original");return False
        if contains_candidate(args,kwargs,candidate):
            observed.append("candidate");return True
        return False
    verifiers["verify_source"].side_effect=verify_source
    result=verified_repair(record,policy,repair,**verifiers)
    assert_decision(result,"before","defer");assert_decision(result,"after","accept")
    assert result["after"]["checks"]["input"] is True
    assert result["record"]==candidate
    assert result["repair_attempted"] is True
    assert result["repair_verified"] is True
    assert "original" in observed and "candidate" in observed
    repair.assert_called_once()

def test_repaired_source_verification_fails(record,policy,verifiers):
    original=deepcopy(record);candidate={**record,"source_hash":"d"*64};repair=Mock(return_value=candidate);observed=[]
    def verify_source(*args,**kwargs):
        if contains_candidate(args,kwargs,original):observed.append("original")
        if contains_candidate(args,kwargs,candidate):observed.append("candidate")
        return False
    verifiers["verify_source"].side_effect=verify_source
    result=verified_repair(record,policy,repair,**verifiers)
    assert_decision(result,"before","defer");assert_decision(result,"after","defer")
    assert result["after"]["checks"]["input"] is False
    assert result["repair_attempted"] is True
    assert "original" in observed and "candidate" in observed
    repair.assert_called_once()

@pytest.mark.parametrize("check",["model","policy"])
@pytest.mark.parametrize("invalid_input",[False,True])
def test_failed_model_or_policy_blocks_repair(record,policy,verifiers,check,invalid_input):
    if invalid_input:record.pop("force")
    original=deepcopy(record);verifiers[f"verify_{check}"].return_value=False;repair=Mock()
    result=verified_repair(record,policy,repair,**verifiers)
    assert_rejected(result,attempted=False)
    assert result["before"]["checks"][check] is False
    assert result["after"]["checks"][check] is False
    assert check in result["after"]["failed_checks"]
    assert result["record"]==original
    repair.assert_not_called();verifiers["verify_repair"].assert_not_called()

@pytest.mark.parametrize("check",["model","policy"])
def test_verifier_exception_blocks_repair(record,policy,verifiers,check):
    record.pop("force");verifiers[f"verify_{check}"].side_effect=RuntimeError("verification unavailable");repair=Mock()
    result=verified_repair(record,policy,repair,**verifiers)
    assert_rejected(result,attempted=False)
    assert result["before"]["checks"][check] is False
    assert result["after"]["checks"][check] is False
    repair.assert_not_called();verifiers["verify_repair"].assert_not_called()

@pytest.mark.parametrize("verified",[False,None])
def test_unverified_repair_is_rejected(record,policy,verifiers,verified):
    record.pop("force");original=deepcopy(record);repair=Mock(return_value={**record,"force":1.});verifiers["verify_repair"].return_value=verified
    result=verified_repair(record,policy,repair,**verifiers)
    assert_rejected(result);assert result["record"]==original
    repair.assert_called_once();verifiers["verify_repair"].assert_called_once()

def test_repair_exception_fails_closed(record,policy,verifiers):
    record.pop("force");original=deepcopy(record);repair=Mock(side_effect=RuntimeError("repair failed"))
    result=verified_repair(record,policy,repair,**verifiers)
    assert_rejected(result);assert result["record"]==original
    repair.assert_called_once()

def test_repair_verification_exception_fails_closed(record,policy,verifiers):
    record.pop("force");original=deepcopy(record);repair=Mock(return_value={**record,"force":1.});verifiers["verify_repair"].side_effect=RuntimeError("repair verification failed")
    result=verified_repair(record,policy,repair,**verifiers)
    assert_rejected(result);assert result["record"]==original
    repair.assert_called_once();verifiers["verify_repair"].assert_called_once()

@pytest.mark.parametrize("candidate",[None,[],{},"invalid"])
def test_malformed_repair_result(record,policy,verifiers,candidate):
    record.pop("force");original=deepcopy(record);repair=Mock(return_value=candidate)
    result=verified_repair(record,policy,repair,**verifiers)
    assert_rejected(result);assert result["record"]==original
    repair.assert_called_once()
