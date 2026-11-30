from unittest.mock import Mock
import pytest
from src.review_gate import evaluate

@pytest.fixture
def record():
    return {"id":"sample-001","x":[1.,2.,3.,4.,5.],"force":1.,"source_hash":"a"*64,"model_hash":"b"*64}

@pytest.fixture
def ctx():
    return {"policy":{"hash":"c"*64,"force_bounds":[0,2]},"predict":Mock(return_value=97.),"verify_source":Mock(return_value=True),"verify_model":Mock(return_value=True),"verify_policy":Mock(return_value=True),"verify_repair":Mock(return_value=True),"repair":Mock(side_effect=lambda record,*a,**kw:record)}

def assert_deferred(result):
    assert result["action"]=="defer"
    assert result["prediction"] is None

def assert_accepted(result,prediction):
    assert result["action"]=="act"
    assert result["prediction"]==pytest.approx(prediction)
    assert result["final_decision"]=="accept"

def test_clean_valid_record(record,ctx):
    assert_accepted(evaluate(record,ctx,allow_repair=False),97.)
    ctx["predict"].assert_called_once()

@pytest.mark.parametrize("field,value",[("force",None),("force",float("nan")),("force",float("inf")),("force",-.1),("force",2.1),("x",[1.,2.,3.,4.]),("x",[1.,2.,3.,4.,-1.]),("x",[1.,2.,3.,4.,float("nan")]),("source_hash","invalid")])
@pytest.mark.parametrize("allow_repair",[False,True])
def test_bad_input_never_predicts(record,ctx,field,value,allow_repair):
    record[field]=value
    assert_deferred(evaluate(record,ctx,allow_repair=allow_repair))
    ctx["predict"].assert_not_called()

@pytest.mark.parametrize("field",["force","x","source_hash"])
@pytest.mark.parametrize("allow_repair",[False,True])
def test_missing_input_never_predicts(record,ctx,field,allow_repair):
    record.pop(field)
    assert_deferred(evaluate(record,ctx,allow_repair=allow_repair))
    ctx["predict"].assert_not_called()

@pytest.mark.parametrize("prediction",[float("nan"),float("inf"),float("-inf"),89.99,100.01,0.,101.])
@pytest.mark.parametrize("allow_repair",[False,True])
def test_invalid_prediction_defers(record,ctx,prediction,allow_repair):
    ctx["predict"].return_value=prediction
    assert_deferred(evaluate(record,ctx,allow_repair=allow_repair))
    assert ctx["predict"].called

@pytest.mark.parametrize("prediction",[90.,95.,100.])
@pytest.mark.parametrize("allow_repair",[False,True])
def test_valid_prediction_accepted(record,ctx,prediction,allow_repair):
    ctx["predict"].return_value=prediction
    assert_accepted(evaluate(record,ctx,allow_repair=allow_repair),prediction)
    ctx["predict"].assert_called_once()

@pytest.mark.parametrize("allow_repair",[False,True])
def test_checker_exception_stays_deferred(record,ctx,allow_repair):
    assert_deferred(evaluate(record,ctx,allow_repair=allow_repair,fault="checker_exception"))
    ctx["predict"].assert_not_called()

@pytest.mark.parametrize("allow_repair",[False,True])
def test_predict_exception_fails_closed(record,ctx,allow_repair):
    ctx["predict"].side_effect=RuntimeError("prediction failed")
    assert_deferred(evaluate(record,ctx,allow_repair=allow_repair))
    assert ctx["predict"].called
