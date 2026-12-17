"""Assemble existing artwork and published reference text for Overleaf."""
import ast,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'overleaf';out.mkdir(exist_ok=True)
files={'assets/acquisition_photo.png':'acquisition_photo.png','figures/comparisons/cf_accuracy.pdf':'cf_accuracy.pdf','figures/comparisons/cf_ablation.pdf':'cf_ablation.pdf','figures/diagnostics/cf_person_errors.pdf':'cf_person_errors.pdf','figures/diagnostics/cf_force_errors.pdf':'cf_force_errors.pdf','figures/diagnostics/cf_error_cdf.pdf':'cf_error_cdf.pdf','figures/gate/cf_gate_decisions.pdf':'cf_gate_decisions.pdf'}
for src,dst in files.items():shutil.copy2(root/src,out/dst)
tree=ast.parse((root/'code/build_outline.py').read_text(encoding='utf-8'))
refs=next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='refs' for t in n.targets))
keys=['allen','nitzan','lee','oshina','teng','sirkia','may','lambert','sim','berwal','charlton','he','ogawa','badiola','shuzan','samavati','karpatne','raissi','zhong']
text='\\begin{thebibliography}{19}\n\\small\\setlength{\\itemsep}{1pt}\\raggedright\n'
for key,ref in zip(keys,refs):text+='\\bibitem{'+key+'} '+ref.replace('&','\\&').replace('%','\\%')+'\n'
text+='\\end{thebibliography}\n'
(out/'outline_references.tex').write_text(text,encoding='utf-8')
print('Overleaf assets:',len(files),'Reference entries:',len(refs))
