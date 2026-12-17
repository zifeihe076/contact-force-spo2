"""Document evidence audit. Reuses frozen Chrome-authored diagnostic functions.

No feature extraction, fitting, inference or experimental settings are changed.
"""
from pathlib import Path
import importlib.util, json, re, hashlib
import numpy as np
import pandas as pd
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
OUTLINE = PROJECT / 'final_report_outline_cf_2026-12-14'

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def read(path):
    return pd.read_csv(path, float_precision='round_trip')

def same(a, b, keys, values):
    a = a.sort_values(keys).reset_index(drop=True)
    b = b.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[keys], b[keys], check_dtype=False)
    np.testing.assert_allclose(a[values], b[values], atol=1e-12, rtol=0)

diag = module('frozen_diagnostics', OUTLINE/'code/plot_cf_diagnostics.py')
gate = module('frozen_gate', OUTLINE/'code/plot_gate.py')
raw = diag.load_predictions(PROJECT/'cf_physics_only_reproduction_2026-12-13/mae_aligned/test_predictions.csv')
seed, person = diag.person_metrics(raw)
_, _, force = diag.force_metrics(raw)
cdf = diag.weighted_cdf(raw)
folder = OUTLINE/'figures/diagnostics'
same(person, read(folder/'per_person_metrics.csv'), ['model','subject'], ['MAE','RMSE','bias'])
same(force, read(folder/'force_macro_metrics.csv'), ['model','force_level'], ['MAE','bias'])
same(cdf, read(folder/'weighted_error_cdf.csv'), ['model','abs_error'], ['CDF'])
macro = person.groupby('model')[['MAE','RMSE']].mean()
controls = read(OUTLINE/'tables/controls.csv').set_index('key')
np.testing.assert_allclose(macro.loc['full'], controls.loc['proposed',['MAE','RMSE']].astype(float), atol=1e-12, rtol=0)
np.testing.assert_allclose(macro.loc['no_force'], controls.loc['no_force',['MAE','RMSE']].astype(float), atol=1e-12, rtol=0)
control_source = read(PROJECT/'force_core_optimization_2026-12-07/all_comparison/macro_metrics.csv')
for key in ('force_mlp','constant_mean','constant_median'):
    source = control_source[(control_source.dataset=='cf') & (control_source.condition=='natural') & (control_source.model_id=='control/'+key)]
    assert len(source)==1
    np.testing.assert_allclose(controls.loc[key,['MAE','RMSE']].astype(float), source[['MAE','RMSE']].iloc[0], atol=1e-12, rtol=0)
accuracy = read(OUTLINE/'tables/accuracy.csv')
for row in accuracy.itertuples():
    if row.key=='proposed':
        value = macro.loc['full']
    else:
        source = read(PROJECT/row.source)
        value = source.loc[source.model.eq(row.key),['MAE','RMSE']]
        assert len(value)==1
        value = value.iloc[0]
    np.testing.assert_allclose([row.MAE,row.RMSE], value, atol=1e-12, rtol=0)
wide = person.pivot(index='subject',columns='model',values=['MAE','RMSE'])
assert (wide['MAE','full'] < wide['MAE','no_force']).sum()==9
assert (wide['RMSE','full'] < wide['RMSE','no_force']).sum()==7
fw = force.pivot(index='force_level', columns='model', values='MAE')
assert (fw['full'] < fw['no_force']).sum()==10
force_reductions = {str(f):round(100*(1-fw.loc[f,'full']/fw.loc[f,'no_force']),1) for f in (2.0,2.2,2.4)}
assert list(force_reductions.values())==[53.5,64.4,65.0]
selected = gate.select_scenarios(gate.load_gate(PROJECT/'cf_main_model_2026-12-13/gate/task_metrics.csv'))
same(selected, read(OUTLINE/'figures/gate/gate_plot_data.csv'), ['mode','fault'], ['n_tasks','n_released','n_deferred'])
assert selected.n_tasks.eq(4860).all()
assert list(selected.n_released)==[4860,0,4860,0]
replay = read(PROJECT/'cf_physics_only_reproduction_2026-12-13/mae_aligned/replay_audit.csv')
assert len(replay)==54
assert replay[[c for c in replay if c.endswith('_verified')]].all().all()
paired = read(PROJECT/'cf_main_model_2026-12-13/tables/paired_comparisons.csv')
x = paired[(paired.baseline=='round3/full') & (paired.candidate=='round3/no_force') & (paired.metric=='MAE')].iloc[0]
assert round(-x.mean_gain,4)==.0904 and round(-x.ci_high,4)==.0663 and round(-x.ci_low,4)==.1078
x = paired[(paired.baseline=='control/force_mlp') & (paired.candidate=='round3/full') & (paired.metric=='MAE')].iloc[0]
assert round(x.mean_gain,4)==.0672 and round(x.ci_low,4)==.0572 and round(x.ci_high,4)==.0745
identical = []
for f in sorted((ROOT/'tmp/submission_audit_plots').glob('*.png')):
    a, b = Image.open(f).convert('RGB'), Image.open(ROOT/'figures_readable'/f.name).convert('RGB')
    assert a.size==b.size and ImageChops.difference(a,b).getbbox() is None, f.name
    identical.append(f.name)
assert len(identical)==6
tex = (ROOT/'overleaf/report.tex').read_text(encoding='utf-8')
refs = (ROOT/'overleaf/report_references.tex').read_text(encoding='utf-8')
used = {k for group in re.findall(r'\\cite\{([^}]+)\}',tex) for k in group.split(',')}
bib = re.findall(r'\\bibitem\{([^}]+)\}',refs)
assert len(bib)==len(set(bib))==19 and used==set(bib)
all_tex = tex + (ROOT/'overleaf/report_model.tex').read_text() + (ROOT/'overleaf/ppg_principle.tex').read_text()
labels = re.findall(r'\\label\{([^}]+)\}',all_tex)
labels += re.findall(r'(?m)^\\chart.*\{(fig:[^}]+)\}$',tex)
assert len(labels)==len(set(labels))
assert set(re.findall(r'\\ref\{([^}]+)\}',tex))<=set(labels)
manifest=json.loads((ROOT/'source_sha256.json').read_text())
assert all(hashlib.sha256((PROJECT/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
result = dict(status='pass', prediction_rows=len(raw),subjects=9,seeds=[2026,2027,2028],
    paired_test_coverage_verified=True, subject_MAE_improvements=9, subject_RMSE_improvements=7,
    force_levels_improved=10, higher_force_MAE_reduction_percent=force_reductions,
    replay_checkpoints_verified=len(replay), identical_rebuilt_plots=identical,
    citations_resolve=19, cross_references_resolve=True, scientific_source_hashes_unchanged=True,
    numerical_tolerance=1e-12, no_training_or_feature_changes=True)
(ROOT/'submission_evidence_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
