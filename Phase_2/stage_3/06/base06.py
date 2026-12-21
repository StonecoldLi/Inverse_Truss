"""06.1A. Input-only registry first. All writes stay in 06."""
from pathlib import Path
import os,sys,csv,json,io,gzip,hashlib,platform
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
if not __debug__: raise SystemExit('Assertions required')
ROOT=Path(__file__).resolve().parent
ST=ROOT.parent
A=ST/'03'; D=ST/'04'
sys.path.insert(0,str(A))
import model03 as b
import numpy as np
import scipy
import scipy.sparse as sp
from numpy.linalg import norm
seeds=(11,29,47)
Q='uNR'
floors=(1.e-12,1.e-6,1.)
inner=['S350','S650','W200','W400']
templates=[f'C{i:02d}' for i in range(1,31)]
groups={'ID_inner':72,'large_inner':48,'dev_template':540,'train_template':270}
assert b.inner==inner and b.templates==templates and (b.H,b.K)==(4,16)
assert np.array_equal(b.o.FLOOR,floors)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    return b.rows(ROOT/p)
def js(p):
    return json.loads((ROOT/p).read_bytes())
def dest(p):
    p=(ROOT/p).resolve()
    assert p.is_relative_to(ROOT)
    return p
def save(p,buf):
    p=dest(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        assert p.read_bytes()==buf,p
        return
    with p.open('xb') as f: f.write(buf)
def dump(p,a):
    save(p,json.dumps(a,indent=2,allow_nan=False,ensure_ascii=False,default=lambda x:x.tolist()).encode())
def table(p,rs):
    assert len(rs)
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for a in rs for k in a)),lineterminator='\n')
    w.writeheader();w.writerows(rs)
    buf=f.getvalue().encode('utf-8-sig')
    save(p,gzip.compress(buf,compresslevel=5,mtime=0) if str(p).endswith('.gz') else buf)
def keyed(rows,*cols):
    rows=list(rows)
    ret={tuple(r[k] for k in cols):r for r in rows}
    assert len(ret)==len(rows),cols
    return ret
def heads():
    selected=[a for a in read(D/'direct_heads.csv') if a['preferred']=='1']
    assert len(selected)==3 and sorted(int(a['seed']) for a in selected)==list(seeds)
    rec=keyed((r for r in read(A/'runs.csv') if r['arm']=='B11'),'seed')
    result={};proof=[]
    for a in selected:
        s=int(a['seed']); r=rec[str(s),]
        assert [a[k] for k in ['distribution','model','state','slots','mode','step','index0','tag_field','position','order_key','score_arm']]==['S','B11','H','H+','fixed','20000','199','S_tag','position','Hplus_index','B11']
        assert (D/a['roster']).resolve()==D/'scale_split.csv' and (D/a['scores']).resolve()==A/'scores'
        assert (D/a['view']).resolve()==ST/'02/views/train' and r['steps']==r['fixed']==a['step']
        p=(D/a['weights']).resolve();o=(D/a['orders']).resolve()
        assert p==A/f'runs/B11_{s}.npz' and sha(p)==a['weights_sha']==r['weights_sha']
        assert o==A/f'orders/{s}.npz' and sha(o)==r['order_sha']
        with np.load(p,allow_pickle=False) as z:
            assert int(z['step'])==20000 and all(z[f'w{i}'].shape[0]==200 for i in range(9))
            W=[z[f'w{i}'][199] for i in range(9)]
            assert all(t.dtype==np.float64 and np.isfinite(t).all() for t in W)
            assert sum(t.size for t in W)==12352
            result[s]=W
        with np.load(o,allow_pickle=False) as z:
            k=z['Hplus_index']
            assert k.shape==(20000,16) and np.array_equal(k,50*z['parent']+z['slot'])
            assert k.min()==0 and k.max()==6499 and np.unique(k).size==6500
        proof.append(dict(**a,order_sha=r['order_sha'],positions=k.size,truncated=int(r['budget_truncated'])))
    return result,proof
def freeze():
    split=read(D/'scale_split.csv')
    slots=read(A/'healthy_slots.csv')
    assert len(split)==130 and len(slots)==6500 and [r['S_tag'] for r in split]==b.tr
    assert js(D/'D.json')['preferred_06']=='S' and js(D/'gate04.json')['passed']
    assert js(D/'s_replay.json')['manifest_03_sha256']==sha(A/'manifest.csv')
    for j,h in enumerate(slots):
        i,l=divmod(j,50); r=split[i]
        assert int(r['position'])==i and r['state']==h['state']=='H' and h['view']=='train'
        assert (r['S_tag'],r['S_parent'],b.keys[l],str(l))==(h['tag'],h['parent'],h['key'],h['slot'])
    out=[]
    for scale in ('S1','S2','S3'):
        for family in ('F1','C1','C2'):
            eligible=sorted([r for r in split if r['S_family']==family and r['S_scale']==scale and
                r['S_old_C']==r['S_pilot25']==r['X_parent']=='0'],key=lambda a:a['S_tag'])
            r=eligible[0]
            out.append(dict(tag=r['S_tag'],parent=r['S_parent'],scale=scale,family=family,position=r['position'],
                X_parent=r['X_parent'],S_old_C=r['S_old_C'],S_pilot25=r['S_pilot25'],eligible=len(eligible)))
    dev=read(D/'dev_grid.csv')
    assert set(b.dv)=={a['tag'] for a in dev} and set(b.sel)=={a['tag'] for a in dev if a['cohort']=='ID'}
    assert len({a['parent'] for a in dev}|{r['S_parent'] for r in split})==160
    assert len(b.sel)==18 and len(b.dv)==30 and all(set(b.select.keys(t))==set(inner+templates) for t in b.sel)
    table('train_sample.csv',out)
    plan=[]
    for a in dev+out:
        t=a['tag']
        names=['train_template'] if t in b.tr else (['ID_inner','dev_template'] if t in b.sel else ['large_inner'])
        for g in names:
            plan.append(dict(group=g,tag=t,parent=a['parent'],family=a['family'],scale=a['scale'],
                             count=4 if g.endswith('_inner') else 30))
    assert {g:sum(a['count'] for a in plan if a['group']==g) for g in groups}==groups
    table('roster.csv',plan)
    _,h=heads()
    table('baseline.csv',h)
    files=[A/p for p in ('model03.py','engine03.py','fit03.py','probe03.py','physics_audit.csv','manifest.csv','healthy_slots.csv','runs.csv')]
    files += [D/p for p in ('decision.md','scale_split.csv','direct_heads.csv','growth.md','growth/parents.csv','manifest.csv')]
    files += [ST/p for p in ('02/view02.py','02/data_views.md','02/loads.csv','../stage_2/03/ops.py','02/views/dev/catalog.json','02/views/select/catalog.json','02/views/train/catalog.json')]
    dump('plan.json',dict(task='06.1A',training_steps=0,FE_solves=0,groups=groups,first_check=['dev_C1_S3_01','C06','S350'],
        weights='S B11 H+ fixed 20000 w0-w8[199]',order=['inner','dev_template','train_template'],
        cuts=[1e-10,1e-12,1e-14],physical_tol=1e-10,square_tol=1e-9,boot_seed=6101,
        seeds=seeds,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        input_sha={os.path.relpath(f,ROOT).replace('\\','/'):sha(f) for f in files},
        roster_sha=sha(ROOT/'roster.csv'),sample_sha=sha(ROOT/'train_sample.csv')))
    print('Frozen without response access',groups, [r['tag'] for r in out])
if __name__=='__main__':freeze()
