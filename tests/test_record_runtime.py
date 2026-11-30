import hashlib
from unittest.mock import Mock
import numpy as np
import pytest
import torch
from src.record_runtime import open_fold

def test_wrong_checkpoint_sha_rejected_before_torch_load(tmp_path,monkeypatch):
    npz=tmp_path/"synthetic.npz"
    np.savez(npz,x=np.ones((4,5),dtype=np.float32),force=np.ones(4,dtype=np.float32))
    pt=tmp_path/"invalid.pt";pt.write_bytes(b"invalid checkpoint bytes")
    wrong_sha=hashlib.sha256(b"different checkpoint").hexdigest()
    assert hashlib.sha256(pt.read_bytes()).hexdigest()!=wrong_sha
    load=Mock(side_effect=AssertionError("torch.load must not be called"))
    monkeypatch.setattr(torch,"load",load)
    with pytest.raises((ValueError,RuntimeError),match=r"(?i)sha|hash"):
        open_fold(npz,pt,2026,1,wrong_sha)
    load.assert_not_called()
