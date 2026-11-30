from itertools import product
import pytest
from src.decision import decide

@pytest.fixture
def record():
    return {"id": "sample-001", "x": [1.,2.,3.,4.,5.], "force": 1., "source_hash": "a"*64, "model_hash": "b"*64}

@pytest.fixture
def policy():
    return {"hash": "c"*64, "force_bounds": [0,2]}

def passed(*args, **kwargs):
    return True

def failed(*args, **kwargs):
    return False

def raises(*args, **kwargs):
    raise RuntimeError("verification unavailable")

def assert_deferred(result, expected_check):
    assert result["decision"] == "defer"
    assert set(result["checks"]) == {"input", "model", "policy"}
    assert result["checks"][expected_check] is False
    assert expected_check in result["failed_checks"]

def test_all_checks_pass(record, policy):
    result = decide(record, policy, passed, passed, passed)
    assert result["decision"] == "accept"
    assert result["checks"] == {"input": True, "model": True, "policy": True}
    assert not result["failed_checks"]

@pytest.mark.parametrize("source_ok,model_ok,policy_ok", list(product([False,True], repeat=3)))
def test_require_all_checks(record, policy, source_ok, model_ok, policy_ok):
    verifiers = [passed if ok else failed for ok in (source_ok,model_ok,policy_ok)]
    result = decide(record, policy, *verifiers)
    expected = {"input":source_ok,"model":model_ok,"policy":policy_ok}
    assert result["checks"] == expected
    assert result["decision"] == ("accept" if all(expected.values()) else "defer")
    assert set(result["failed_checks"]) == {name for name,ok in expected.items() if not ok}

@pytest.mark.parametrize("index,check", [(0,"input"),(1,"model"),(2,"policy")])
def test_verifier_exception_fails_closed(record, policy, index, check):
    verifiers = [passed,passed,passed]
    verifiers[index] = raises
    assert_deferred(decide(record,policy,*verifiers), check)

def test_missing_force(record,policy):
    record.pop("force")
    assert_deferred(decide(record,policy,passed,passed,passed),"input")

@pytest.mark.parametrize("force", [None,float("nan"),float("inf"),float("-inf"),"invalid"])
def test_invalid_force(record,policy,force):
    record["force"] = force
    assert_deferred(decide(record,policy,passed,passed,passed),"input")

@pytest.mark.parametrize("force", [-.01,2.01])
def test_force_outside_bounds(record,policy,force):
    record["force"] = force
    result = decide(record,policy,passed,passed,passed)
    assert result["decision"] == "defer"
    assert result["failed_checks"]

@pytest.mark.parametrize("force", [0.,1.,2.])
def test_force_within_bounds(record,policy,force):
    record["force"] = force
    result = decide(record,policy,passed,passed,passed)
    assert result["decision"] == "accept"
    assert not result["failed_checks"]

@pytest.mark.parametrize("field,check", [("source_hash","input"),("model_hash","model")])
@pytest.mark.parametrize("value", [None,"","invalid","a"*63,"z"*64])
def test_bad_record_hash(record,policy,field,check,value):
    record[field] = value
    assert_deferred(decide(record,policy,passed,passed,passed),check)

@pytest.mark.parametrize("value", [None,"","invalid","c"*63,"z"*64])
def test_bad_policy_hash(record,policy,value):
    policy["hash"] = value
    assert_deferred(decide(record,policy,passed,passed,passed),"policy")

@pytest.mark.parametrize("field,check", [("source_hash","input"),("model_hash","model")])
def test_missing_record_hash(record,policy,field,check):
    record.pop(field)
    assert_deferred(decide(record,policy,passed,passed,passed),check)

def test_missing_policy_hash(record,policy):
    policy.pop("hash")
    assert_deferred(decide(record,policy,passed,passed,passed),"policy")

@pytest.mark.parametrize("index,check", [(0,"input"),(1,"model"),(2,"policy")])
def test_unconfirmed_verification(record,policy,index,check):
    verifiers = [passed,passed,passed]
    verifiers[index] = lambda *args,**kwargs: None
    assert_deferred(decide(record,policy,*verifiers),check)

def test_all_verifiers_invoked_before_acceptance(record,policy):
    calls = set()
    def verifier(name):
        def check(*args,**kwargs):
            calls.add(name)
            return True
        return check
    result = decide(record,policy,verifier("source"),verifier("model"),verifier("policy"))
    assert result["decision"] == "accept"
    assert calls == {"source","model","policy"}
    assert all(result["checks"].values())
    assert not result["failed_checks"]
