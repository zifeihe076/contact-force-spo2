import hashlib
import json
import re
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def contained(path, base):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(base):
        raise ValueError(f"Path escapes allowed directory: {path}")
    if not path.is_file():
        raise ValueError(f"Expected file: {path}")
    return path


def resolve_input(path, root):
    root = Path(root).resolve(strict=True)
    path = str(path).replace("\\", "/")
    marker = "/project/"
    if marker in path:
        suffix = path.split(marker, 1)[1]
        candidate = root/"project"/suffix
    else:
        candidate = root/Path(path)
    return contained(candidate, root)


def verify_hash(path, expected):
    if not isinstance(expected, str):
        raise ValueError(f"Invalid SHA256 type: {path}")
    if re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None:
        raise ValueError(f"Invalid SHA256 digest: {path}")
    actual = sha256(path)
    if actual != expected.lower():
        raise ValueError(f"SHA256 mismatch: {path}\nExpected: {expected}\nActual:   {actual}")


def verify_manifest(study, root):
    study = Path(study).resolve(strict=True)
    root = Path(root).resolve(strict=True)
    if not study.is_dir() or not root.is_dir():
        raise ValueError("Expected study and root directories")
    manifest_path = contained(study/"hashes.json", study)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("inputs", "outputs"):
        if not isinstance(manifest.get(key), dict) or not manifest[key]:
            raise ValueError(f"Missing or empty manifest section: {key}")
    for key, entry in manifest["inputs"].items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid input entry: {key}")
        if not {"path", "sha256"} <= entry.keys():
            raise ValueError(f"Incomplete input entry: {key}")
        path = resolve_input(entry["path"], root)
        verify_hash(path, entry["sha256"])
    for relative, expected in manifest["outputs"].items():
        relative = Path(relative)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid output path: {relative}")
        path = contained(study/relative, study)
        verify_hash(path, expected)
    return manifest
