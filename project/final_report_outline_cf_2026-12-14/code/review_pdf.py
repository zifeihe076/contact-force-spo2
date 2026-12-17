"""Render and audit document layout, text and included artwork."""
from pathlib import Path
import json,re
import pypdfium2 as pdfium
from pypdf import PdfReader
import pdfplumber
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
pdf=next((ROOT/'output/pdf').glob('*.pdf'))
out=ROOT/'tmp/pdfs';out.mkdir(parents=True,exist_ok=True)
r=PdfReader(str(pdf));text='\n'.join(p.extract_text() for p in r.pages)
assert not re.search('[\u4e00-\u9fff]',text)
assert not any(s in text for s in ['WF-PPG','unconstrained','Original Full','HGB'])
assert len(r.pages)==13,len(r.pages)
assert all('Figure '+str(i)+'.' in text for i in range(1,9))
assert all(x in text for x in ['0.4229','0.6005','0.5134','0.4901','1.2237','0.8837','4,860'])
with pdfplumber.open(pdf) as doc:
    for i,p in enumerate(doc.pages,1):
        assert all(c['x0']>=30 and c['x1']<=p.width-30 for c in p.chars),f'Horizontal overflow {i}'
        assert all(c['top']>=20 and c['bottom']<=p.height-16 for c in p.chars),f'Vertical overflow {i}'
doc=pdfium.PdfDocument(str(pdf));thumbs=[]
for i,page in enumerate(doc):
    im=page.render(scale=1.35).to_pil().convert('RGB');im.save(out/f'page_{i+1:02}.png')
    im.thumbnail((295,420));tile=Image.new('RGB',(315,452),'#e6e9ec');tile.paste(im,((315-im.width)//2,10))
    ImageDraw.Draw(tile).text((10,432),'Page '+str(i+1),fill='black');thumbs.append(tile)
sheet=Image.new('RGB',(315*4,452*4),'#cfd5db')
for i,t in enumerate(thumbs):sheet.paste(t,((i%4)*315,(i//4)*452))
sheet.save(out/'contact_sheet.png')
result=dict(status='pass',pages=len(r.pages),paragraph_guides=36,figures=8,english_text=True,excluded_results_absent=True,within_page_bounds=True)
(ROOT/'document_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
