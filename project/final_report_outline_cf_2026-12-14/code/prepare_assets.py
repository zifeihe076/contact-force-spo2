"""Document asset assembly only: copy frozen tables, artwork and provenance."""
from pathlib import Path
import csv, json, shutil, hashlib, zipfile
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent
(ROOT/'tables').mkdir(exist_ok=True)
(ROOT/'assets').mkdir(exist_ok=True)
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (ROOT/'tables'/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
poster=PROJECT/'poster_main_physics_2026-12-13'
acc=read(poster/'tables/accuracy_comparison.csv')
labels=['Proposed','AC/DC SVR','Feature GPR','FFT/RMS kNN','DCT','FCN']
for row,label in zip(acc,labels):row['label']=label
write('accuracy.csv',acc)
ab=read(poster/'tables/ablation_comparison.csv')
for row,label in zip(ab,['Proposed','No force','Force MLP']):row['label']=label
ab=[{k:r[k] for k in ['key','label','MAE','RMSE']} for r in ab]
for row in read(PROJECT/'force_core_optimization_2026-12-07/all_comparison/macro_metrics.csv'):
    if row['dataset']=='cf' and row['condition']=='natural' and row['model_id'] in ['control/constant_mean','control/constant_median']:
        ab.append(dict(key=row['model'],label='Mean constant' if row['model']=='constant_mean' else 'Median constant',MAE=row['MAE'],RMSE=row['RMSE']))
write('controls.csv',ab)
shutil.copy2(poster/'.build/final_method.png',ROOT/'assets/model_pipeline.png')
shutil.copy2(poster/'.build/equations/manifest.json',ROOT/'assets/equations.json')
ppt=poster/'output/Physics-guided contact-force correction for static SpO2 estimation - Zifei He.pptx'
with zipfile.ZipFile(ppt) as z:
    for name in z.namelist():
        if name.startswith('ppt/media/') and name.endswith('.png'):
            raw=z.read(name)
            import io
            im=Image.open(io.BytesIO(raw))
            if name=='ppt/media/image.png':
                (ROOT/'assets/acquisition.png').write_bytes(raw)
                print('Acquisition image:',im.size)
sources=[poster/'tables/accuracy_comparison.csv',poster/'tables/ablation_comparison.csv',PROJECT/'cf_physics_only_reproduction_2026-12-13/mae_aligned/test_predictions.csv',PROJECT/'cf_main_model_2026-12-13/gate/task_metrics.csv',PROJECT/'force_core_optimization_2026-12-07/all_comparison/macro_metrics.csv']
manifest={str(p.relative_to(PROJECT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
(ROOT/'source_sha256.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Document assets assembled without changing experiment sources.')
