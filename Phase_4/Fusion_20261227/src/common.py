from pathlib import Path
import numpy as np, csv,json,hashlib,os
BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[1]
OUT=Path(os.environ.get('P4_REPLAY_DIR',str(BASE))).resolve()
if OUT!=BASE:
    assert OUT.is_relative_to((BASE/'work').resolve()) and OUT.name.startswith('replay_')
    OUT.mkdir(exist_ok=True)
EXP=ROOT/'Phase_4/Dataset/试验方案设计'
LAB=EXP/'data/动测实验数据'
DS=EXP/'1_杆件级损伤反演/1_已知杆件损伤程度识别_DS'
FIELD=ROOT/'stage_4/Dataset'
R=OUT/'results'
W=OUT/'work'
FIG=OUT/'figures'
for p in [R,W,FIG]: p.mkdir(exist_ok=True)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**21),b''): h.update(b)
    return h.hexdigest()
def save(name,rows):
    with (R/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def read(p):
    with Path(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def report(name,x):
    (R/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.tolist()),encoding='utf-8')
def style():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'axes.titlelocation':'left','font.size':11,'axes.titleweight':'bold','axes.labelcolor':'#304860','text.color':'#17364a','axes.edgecolor':'#7891a2','xtick.color':'#304860','ytick.color':'#304860','axes.grid':False,'savefig.dpi':175})
    return plt
