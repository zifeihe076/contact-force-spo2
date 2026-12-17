import hashlib
import json
import pytest
from src import ROOT
import portable

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

@pytest.fixture
def bundle(tmp_path):
    root = tmp_path/"root"
    study = root/"study"
    project = root/"project"
    study.mkdir(parents=True)
    project.mkdir()
    source = project/"input.bin"
    output = study/"output.bin"
    source.write_bytes(b"original input")
    output.write_bytes(b"original output")
    manifest = {"inputs": {"data": {"path": "D:/old/project/input.bin", "sha256": digest(source)}}, "outputs": {"output.bin": digest(output)}}
    (study/"hashes.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root, study, source, output, manifest

def write_manifest(study, manifest):
    (study/"hashes.json").write_text(json.dumps(manifest), encoding="utf-8")

def test_valid_manifest(bundle):
    root, study, _, _, manifest = bundle
    assert portable.verify_manifest(study, root) == manifest

def test_legacy_paths(bundle):
    root, _, source, _, _ = bundle
    for path in ("/project/input.bin", r"D:\old\project\input.bin"):
        assert portable.resolve_input(path, root) == source.resolve()

def test_input_escape(bundle):
    root, study, _, _, manifest = bundle
    outside = root.parent/"outside.bin"
    outside.write_bytes(b"outside")
    for path in ("../outside.bin", "/project/../../outside.bin", str(outside)):
        manifest["inputs"]["data"] = {"path": path, "sha256": digest(outside)}
        write_manifest(study, manifest)
        with pytest.raises(ValueError):
            portable.verify_manifest(study, root)

def test_output_escape(bundle):
    root, study, source, _, manifest = bundle
    manifest["outputs"] = {"../project/input.bin": digest(source)}
    write_manifest(study, manifest)
    with pytest.raises(ValueError):
        portable.verify_manifest(study, root)

def test_symlink_escape(bundle):
    root, study, _, _, manifest = bundle
    outside = root.parent/"outside.bin"
    outside.write_bytes(b"outside")
    link = root/"project"/"escape.bin"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation unavailable")
    manifest["inputs"]["data"] = {"path": "/project/escape.bin", "sha256": digest(outside)}
    write_manifest(study, manifest)
    with pytest.raises(ValueError):
        portable.verify_manifest(study, root)

@pytest.mark.parametrize("target", ["input", "output"])
def test_hash_tampering(bundle, target):
    root, study, source, output, _ = bundle
    portable.verify_manifest(study, root)
    path = source if target == "input" else output
    path.write_bytes(path.read_bytes()+b"tampered")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        portable.verify_manifest(study, root)

def test_invalid_digest(bundle):
    root, study, _, _, manifest = bundle
    manifest["outputs"]["output.bin"] = "invalid"
    write_manifest(study, manifest)
    with pytest.raises(ValueError, match="Invalid SHA256"):
        portable.verify_manifest(study, root)
