import json
import tempfile
import pytest
from utilities.verification.validate import ROOT,validate

@pytest.fixture
def receipt_copy():
    source=ROOT/"experiments"/"receipt.json"
    if not source.is_file():pytest.skip("Canonical receipt is absent")
    receipt=json.loads(source.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="test_receipt_",dir=ROOT/"experiments") as directory:
        path=ROOT/directory/"receipt.json"
        path.write_text(json.dumps(receipt),encoding="utf-8")
        yield path,receipt

def test_reject_tampered_act_count(receipt_copy):
    path,receipt=receipt_copy
    receipt["summaries"]["gate"]["act"]+=1
    path.write_text(json.dumps(receipt),encoding="utf-8")
    errors=validate(path,strict=True)
    assert errors
    assert "Receipt mismatch: summaries" in errors

def test_reject_escaping_run_dir(receipt_copy):
    path,receipt=receipt_copy
    receipt["run_dir"]="../escape"
    path.write_text(json.dumps(receipt),encoding="utf-8")
    errors=validate(path,strict=True)
    assert errors
    assert any(error.startswith("Invalid run_dir:") for error in errors)
