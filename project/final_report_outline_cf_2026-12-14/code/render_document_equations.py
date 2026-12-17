"""Typeset existing mathematical expressions for the writing-guide PDF."""
from pathlib import Path
import json
from PIL import Image
import matplotlib
matplotlib.use('Agg')
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'assets/equations';out.mkdir(exist_ok=True)
for key,item in json.loads((ROOT/'assets/equations.json').read_text()).items():
    math_to_image('$'+item['latex']+'$',str(out/(key+'.png')),dpi=220,format='png',prop=FontProperties(size=18),color='black')
im=Image.open(ROOT/'assets/acquisition.png')
im.crop((645,117,1055,486)).save(ROOT/'assets/acquisition_photo.png')
print('Existing equations typeset and original acquisition photograph extracted.')
