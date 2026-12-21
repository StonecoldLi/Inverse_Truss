"""02.1 frozen keys. This module never materializes test geometry, X forces or responses."""
from pathlib import Path
import sys,os,io,json,csv,hashlib
from fractions import Fraction
from collections import Counter,defaultdict
from itertools import product
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from numpy.linalg import norm
OUT=Path(__file__).resolve().parent
P=OUT.parents[1]
OLD=P/'stage_2'/'02'
sys.path.insert(0,str(P.parent))
sys.path.insert(0,str(OLD/'learning'))
from reader import Library
if not __debug__:raise RuntimeError("assertions required")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hasharr(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads(Path(p).read_bytes())
def index(rs,*keys):
    d={}
    for r in rs:
        k=tuple(r[a] for a in keys)
        if len(keys)==1:k=k[0]
        assert k not in d,k
        d[k]=r
    return d
def write(p,b):
    p=OUT/p
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_bytes()!=b:raise ValueError('different existing artifact: '+str(p))
        return
    tmp=p.with_suffix(p.suffix+'.part')
    with tmp.open('xb') as f:f.write(b)
    tmp.rename(p)
def dump(p,obj):
    write(p,json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2,default=lambda x:x.tolist()).encode('utf8'))
def table(p,rs):
    rs=list(rs);assert rs
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in rs for k in r)))
    w.writeheader();w.writerows(rs)
    write(p,b.getvalue().encode('utf-8-sig'))
def store(p,**kw):
    b=io.BytesIO();np.savez_compressed(b,**kw);write(p,b.getvalue())
def unpack(p):
    with np.load(OUT/p,allow_pickle=False) as z:return dict(z)
def rel(a,b,floor=1e-12):return float(norm(a-b)/max(norm(b),floor))
def check(a,b,why,limit=1e-10,floor=1e-12):
    e=rel(a,b,floor)
    assert e<=limit,(why,e)
    return e

cfg=js(P/'configs/load_templates.json')
mech=js(P/'configs/mechanics.json')
split=read(OUT.parent/'00/split_plan.csv')
records=index([r for r in split if r['kind']=='parent' and r['role'] in ('train','select18','diagnose12')],'seat_id')
train=sorted([t for t in records if records[t]['role']=='train'],key=lambda t:int(records[t]['rank']))
dev=sorted(set(records)-set(train))
lib={r:Library(r) for r in ('train','dev')}
assert len(set(r['parent'] for r in records.values()))==160
assert len(train)==130 and set(train)==set(lib['train'].tags) and train[:25]==js(OLD/'roster.json')['nested']['25']
assert len(dev)==30 and set(dev)==set(lib['dev'].tags)
xhold=[r for r in split if r['kind']=='X_key']
assert len(xhold)==36 and Counter(r['seat_id'] for r in xhold)==Counter({t:4 for t in train if records[t]['X_parent']=='1'})
assert all(r['seat_id'] not in train[:25] for r in xhold)
pilot=train[:25]+[f'dev_F1_S{i}_01' for i in (1,3,5)]
order=pilot+[t for t in train+dev if t not in pilot]
cross=[f'dev_{f}_S{i}_01' for f,i in product(('F1','C1','C2'),(1,3,5))]
prior=defaultdict(list)
for r in read(OUT.parent/'01/point_keys.csv'):prior[r['tag']].append(r)
assert set(prior)==set(cross) and all(len(v)==24 for v in prior.values())
oldC={r['tag']:r['node_id'] for r in read(OLD/'new_loads.csv') if r['table']=='C'}
load_checks=index([r for r in read(OLD/'load_checks.csv') if r['tag'] in records],'tag')
ledger=index([r for r in read(OLD/'rejection_ledger.csv') if r['seat_id'] in records],'seat_id')
B=[r['id'] for r in cfg['templates']]
assert B==['D','Lr','W+X','W-X','W+Y','W-Y','S_half','S_full']
winds=B[2:6]
C=['C%02d'%i for i in range(1,31)]
coeff=read(OLD/'coefficients.csv')
assert C==[r['case'] for r in coeff]
M=np.array([[float(r[b]) for b in B] for r in coeff])
assert np.array_equal(M[:24],np.array([[float(r[b]) for b in B] for r in read(P/'configs/combos.csv')]))
assert np.array_equal(M[5],[1,.75,.45,0,0,0,0,0])
def source(k):return ('H__basis__' if k in B else 'H__reconstructed_combo__')+k
def role(t):
    assert t in records
    return 'train' if t in train else 'dev'
def meta(t):
    r=records[t]
    return dict(tag=t,parent=r['parent'],role=role(t),split=r['role'],family=r['family'],scale=r['scale'],state='H')
def geometry(t):
    L=lib[role(t)]
    r=records[t]
    assert all(r[q]==L.items[t][q] for q in ('parent','geometry_id','family','scale'))
    assert ledger[t]['geometry_id']==r['geometry_id'] and ledger[t]['spectral_status']=='pass'
    x=L.inputs(t)
    return {k:v for k,v in x.items() if '__' not in k or k.startswith('H__')}
def oldtargets(t):
    # Read only pre-existing H keys from the licensed train/dev view.
    L=lib[role(t)]
    p=L.folder/t/'main_y.npz'
    assert sha(p)==L.items[t]['labels_sha']
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files if k.startswith('H__')}

def specs(part):
    assert part in ('train','dev','test')
    rows={}
    def add(key,group,kind,**kw):
        assert key not in rows
        rows[key]=dict(key=key,group=group,kind=kind,**kw)
    if part=='train':
        for c in B:add(c,'basis','basis')
    for c in C:add(c,'template','combo')
    if part!='train':
        for w in winds:add('CP_'+w,'new_coeff','coeff',wind=w,coef=.52 if part=='dev' else .55)
    ratios={'train':[[.30,.40,.60,.70],[.15,.25,.35,.45]],'dev':[[.35,.65,.275,.725],[.20,.40,.125,.475]],
            'test':[[.325,.675,.25,.75],[.225,.375,.10,.50]]}
    for j,k in enumerate('SW'):
        for i,r in enumerate(ratios[part][j]):
            group='mixed' if part=='train' else ('inner' if i<2 else 'outer')
            add(f'{k}{round(r*1000):03d}',group,k,ratio=r,side=('low','high')[i-2] if group=='outer' else '',
                wind='W+X' if k=='W' else '')
    for kind in ('patch','point'):
        for i in (1,2):add(f'L_{kind}_{i}','local',kind,slot=i)
    if part!='train':
        for k,d in product('SW',(6,4) if part=='dev' else (8,5)):
            group='Y' if part=='dev' else 'X'
            add(f'{group}_{k}_{d}',group,k,ratio=1/d,wind=('W-Y' if group=='Y' else 'W+X') if k=='W' else '',
                region=('center_x' if k=='S' else 'center_y') if group=='Y' else ('both_x' if k=='S' else 'four_corners'))
    assert len(rows)==50
    return rows
tr=specs('train');dv=specs('dev')
addtrain=list(tr)[38:]
primary=[k for k,v in dv.items() if v['group']=='inner']
assert len(addtrain)==12 and len(primary)==4 and not set(addtrain[:8])&set(dv)
def group_of(x,y):
    b=f'3102|{x}|{y}'.encode()
    return ('train','dev','test')[int(hashlib.sha256(b).hexdigest(),16)%3]
def locations(t,part):
    assert part in ('train','dev')
    m,n=[int(records[t][k]) for k in ('m','n')]
    out={}
    for kind in ('patch','point'):
        candidates=[]
        for i,j in product(range(m),range(n)):
            if kind=='point' and (not i or not j):continue
            d=int(kind=='patch')
            x,y=Fraction(2*i+d,2*m),Fraction(2*j+d,2*n)
            if group_of(x,y)!=part:continue
            priority=hashlib.sha256(f'3102|{t}|{part}|{kind}|{x}|{y}'.encode()).hexdigest()
            candidates.append((priority,dict(i=i,j=j,x=str(x),y=str(y))))
        assert len(candidates)>=2,(t,kind,part)
        for h,(_,v) in enumerate(sorted(candidates)[:2],1):out[f'L_{kind}_{h}']=v
    return out
def configure():
    keys=[]
    for part in ('train','dev','test'):
        for i,(k,s) in enumerate(specs(part).items()):
            keys.append(dict(part=part,slot0=i,rule_only=int(part=='test'),primary=int(s['group']=='inner'),**s))
        if part!='train':
            for w in winds:keys.append(dict(part=part,key=w,rule_only=int(part=='test'),group='aux',kind='pure_wind',primary=0))
    table('load_plan.csv',keys)
    table('held_design.csv',xhold)
    loc=[]
    for t in order:
        for part in (['train'] if role(t)=='train' else ['train','dev']):
            for key,pos in locations(t,part).items():
                loc.append(dict(tag=t,position_group=part,key=key,reference_only=int(t in dev and part=='train'),**pos))
    assert not {(r['x'],r['y']) for r in loc if r['position_group']=='dev'}&{(r['x'],r['y']) for r in loc if r['position_group']=='train'}
    table('positions.csv',loc)
    dump('plan.json',dict(pilot=pilot,cross=cross,training=train,development=dev,primary=primary,aux=winds,
        cross_loads=['C06','S350','W200','L_patch_1'],threshold=1e-10,unit='SI',stage='02',
        test_geometry_rules=dict(families=['F1','C1','C2'],bands=[[150,500],[501,1000],[1001,2000],[2001,3000],[3001,5000]],
        original_grid_per_cell=2,new_grid_per_cell=2,assigned=0),positions='SHA256(3102|x|y) modulo 3, reduced fractions, 0 train 1 dev 2 test',
        split_sha=sha(OUT.parent/'00/split_plan.csv'),coeff_sha=sha(OLD/'coefficients.csv'),mechanics_sha=sha(P/'configs/mechanics.json'),
        load_sha=sha(P/'configs/load_templates.json')))
    print('frozen',len(keys),len(loc),len(xhold))
if __name__=='__main__':configure()
