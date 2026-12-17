# patch_audit_compare.py
from pathlib import Path

path = Path("audit_compare.py")
source = path.read_text(encoding="utf-8")


def replace(old, new):
    global source
    if source.count(old) != 1:
        raise RuntimeError(f"Expected exactly one match:\n{old}")
    source = source.replace(old, new, 1)


replace(
    '''        np.testing.assert_allclose(
            g["y"], expected["y"], atol=1e-7, rtol=0.)''',
    '''        require(np.isfinite(g["y"]).all(), "Nonfinite prediction labels")
        np.testing.assert_array_equal(
            g["y"].to_numpy(dtype=np.float32),
            expected["y"].to_numpy(dtype=np.float32),
            err_msg="Label mismatch after float32 restoration")'''
)

replace(
    '    ctrl = ctrl[ctrl["split"].eq("test")].copy()',
    '''    ctrl = ctrl[ctrl["split"].eq("test")].copy()
    if "y_hat_raw" in ctrl.columns:
        ctrl["y_raw"] = ctrl["y_hat_raw"]'''
)

replace(
    '        label_atol=1e-7,',
    '''        label_comparison="exact_after_float32_cast",
        control_raw_column_priority=["y_hat_raw", "y_raw"],'''
)

compile(source, str(path), "exec")

backup = path.with_suffix(".py.bak")
if backup.exists():
    raise FileExistsError(backup)

backup.write_bytes(path.read_bytes())
path.write_text(source, encoding="utf-8")

print(f"Patched: {path}")
print(f"Backup: {backup}")

# Run: python patch_audit_compare.py
# y_hat_raw takes precedence when present in controls.
# Label equality is exact at float32 precision.
# All other integrity, coverage and metric checks remain unchanged.
# Not execution-tested.
