"""01.4A: C06 only. Inspect frozen 04.3 observations; no solve or optimization."""
from pathlib import Path
import csv,sys,json,io,gzip,hashlib
HERE=Path(__file__).resolve().parent
R=HERE.parent
ST=R.parent
D=ST/'04'
C=D/'condition'
sys.dont_write_bytecode=True
if not __debug__:raise RuntimeError('Assertions required')
sys.path.insert(0,str(ST/'03'))
import model03 as b
from view02 import GEOM,IDS
from score03 import valid_scores
import numpy as np
from numpy.linalg import norm
SEEDS=(11,29,47)
CELLS=('NN','ON','NO','OO') # first letter: type, second: U prefactor
Q='uNR'
FLOORS=(1.e-12,1.e-6,1.)
sha=b.sha
read=b.rows
assert b.H==4 and b.K==16 and np.array_equal(b.o.FLOOR,FLOORS)

def save(p,data):
    p=p.resolve()
    assert p.is_relative_to(R) and (p.parent==HERE or p.name=='support_cross.csv')
    if p.exists():
        assert p.read_bytes()==data,p
    else:
        with p.open('xb') as out:out.write(data)
def table(p,items):
    out=io.StringIO(newline='')
    head=list(dict.fromkeys(k for a in items for k in a))
    w=csv.DictWriter(out,fieldnames=head,lineterminator='\n')
    w.writeheader();w.writerows(items)
    data=out.getvalue().encode('utf-8-sig')
    save(p,gzip.compress(data,mtime=0) if p.suffix=='.gz' else data)
def dump(p,obj):
    save(p,json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False,default=lambda a:a.tolist()).encode())
def index(items,*keys):
    items=list(items)
    d={tuple(a[k] for k in keys):a for a in items}
    assert len(d)==len(items)
    return d
def js(p):return json.loads(p.read_bytes())
def rel(a,y,floor=1e-12):return float(norm(a-y)/max(norm(y),floor))
def diff(p,y):return max(rel(x,z,f) for x,z,f in zip(p,y,FLOORS))

def history():
    before=HERE/'prior_manifest.csv'
    if not before.exists():
        assert sha(R/'manifest.csv')=='293e0cff5916859a4063131f7255c995963b9c015bdfe6ee9c5533660530a0e4'
        save(before,(R/'manifest.csv').read_bytes())
        save(HERE/'prior_RESULTS.md',(R/'RESULTS.md').read_bytes())
    assert sha(before)=='293e0cff5916859a4063131f7255c995963b9c015bdfe6ee9c5533660530a0e4'
    rows=read(before)
    assert len(rows)==73
    for a in rows:
        p=HERE/'prior_RESULTS.md' if a['path']=='RESULTS.md' else R/a['path']
        assert sha(p)==a['sha256'],p
    assert (R/'RESULTS.md').read_bytes().startswith((HERE/'prior_RESULTS.md').read_bytes())
    # Only read the 04 records used for this diagnosis.
    manifest={a['path']:a['sha256'] for a in read(D/'manifest.csv')}
    for k in ['condition/'+p for p in ('plan.json','plan_addendum.json','roster.csv','variants.csv','loads.csv',
              'original_scores.csv','threshold.csv','summary.csv','score43.py')]+['direct_heads.csv','condition_pairs.csv','review/EXPERIMENT_AUDIT.md']:
        assert sha(D/k)==manifest[k],k
    cfg=js(C/'plan.json')
    assert js(C/'plan_addendum.json')['plan_sha256']==sha(C/'plan.json')
    assert cfg['loads'][0]=='C06' and cfg['distribution']=='S' and cfg['seeds']==list(SEEDS)
    for k in ('../01/point_keys.csv','../03/model03.py','../../stage_2/03/ops.py','direct_heads.csv','condition/roster.csv'):
        assert sha(D/k)==cfg['source'][k]
    gate,=[r for r in read(C/'threshold.csv') if r['condition']=='support']
    assert gate['eligible_fixed']=='1' and float(gate['median_seed'])>.2
    return manifest, cfg['tags']

def heads():
    h=[r for r in read(D/'direct_heads.csv') if r['preferred']=='1']
    assert sorted(int(r['seed']) for r in h)==list(SEEDS)
    models={}
    for r in h:
        s=int(r['seed'])
        assert [r[k] for k in ('distribution','model','state','slots','mode','step','index0')]==['S','B11','H','H+','fixed','20000','199']
        p=(D/r['weights']).resolve()
        assert p==ST/f'03/runs/B11_{s}.npz' and sha(p)==r['weights_sha']
        with np.load(p,allow_pickle=False) as z:
            assert int(z['step'])==20000
            W=[z[f'w{i}'][199] for i in range(9)]
            assert all(a.dtype==np.float64 and np.isfinite(a).all() for a in W)
            models[s]=W
    return models

def counts(x):
    return tuple(map(int,np.bincount(x['fixed']%3,minlength=3)))
def code(g):
    return ''.join(str(int(a)) for a in g['g'][1:4])
def tag_data(r,p,v,ld,manifest):
    t=r['tag'];node=int(r['node0']);d=3*node+2
    assert r['parent']==p['parent']==v['parent']==ld['parent']
    assert p['axis']=='Z' and p['node_id']==r['node_id'] and p['node0']==r['node0']
    assert int(p['dof0'])==d==int(r['added_dof0'])
    x0=b.dev.inputs(t,['C06']);ids=b.dev.ids(t)
    F=x0.pop('F');y0=b.dev.targets(t,['C06'])
    assert b.digest(F[0])==r['force_C06']==ld['fixed_force_sha'] and int(ld['changed'])==0
    assert x0['free'][int(p['free_col0'])]==d and ids['node_ids'][node]==r['node_id']
    assert node in x0['connectivity'][x0['member_role']=='upper_chord']
    xy=x0['xyz_m'][:,:2];assert np.all((xy[node]>xy.min(0))&(xy[node]<xy.max(0)))
    assert v['path']==f'data/{t}_support.npz' and v['new_fixed']=='1' and v['extra']=='0'
    file=C/v['path']
    assert sha(file)==v['sha256']==manifest['condition/'+v['path']]
    with np.load(file,allow_pickle=False) as z:
        i,=np.flatnonzero((z['keys']=='C06')&(z['phase']=='fixed'))
        assert i==0 and np.array_equal(F[0],z['F'][i])
        assert all(np.array_equal(ids[k],z[k]) for k in IDS)
        x={k:z[k] for k in GEOM}
        Y=[z[q][i:i+1] for q in Q]
    assert all(np.array_equal(x[k],x0[k]) for k in GEOM if k not in ('fixed','free'))
    assert np.array_equal(x['free'],x0['free'][x0['free']!=d])
    assert np.array_equal(x['fixed'],np.sort(np.r_[x0['fixed'],d]))
    assert b.digest(x['free'])==v['dof_sha'] and b.digest(x['E_Pa']*x['area_m2']/x['length_m'])==v['stiffness_sha']
    G=b.graph(x);old=b.graph(x0)
    sx,sy,sz=counts(x0)
    assert (sx,sy,sz)==tuple(int(r[k]) for k in ('sx','sy','sz')) and counts(x)==(sx,sy,sz+1)
    assert code(old)==r['kind'] and code(G)==r['plus_kind']==v['kind']
    assert (float(r['prefactor']),float(r['plus_prefactor']))==tuple(.12 if H['g'][1] else .016 for H in (old,G))
    assert (r['family']=='F1')==(code(G)!=code(old))==(r['prefactor']!=r['plus_prefactor'])
    pos=2*(xy-xy.min(0))/np.ptp(xy,axis=0)-1
    supports=x['fixed'][x['fixed']%3==2]//3
    moment=np.mean(pos[supports,0]**2-pos[supports,1]**2)
    assert np.allclose(G['g'][11:14],[(sz+1)/np.sqrt(len(xy)),sx/np.sqrt(len(xy)),moment],atol=1e-13,rtol=0)
    assert np.array_equal(G['free'],x['free']) and np.array_equal(G['fixed'],x['fixed'])
    # Check the common rows algebraically. No old mask, count or moment goes into inference.
    Uold=old['U'][x0['free']!=d]
    assert rel(Uold,G['U']*(float(r['prefactor'])/float(r['plus_prefactor'])))<1e-13
    assert np.isfinite(F).all() and all(np.isfinite(a).all() for a in Y)
    archive={}
    for name in ('original','support'):
        k=f'condition/predictions/{t}_{name}.npz'
        assert sha(D/k)==manifest[k]
        with np.load(D/k,allow_pickle=False) as z:
            if name=='support':assert z['keys'][0]=='C06' and z['phase'][0]=='fixed'
            archive[name]={s:[z[f'{q}_{s}'][:1] for q in Q] for s in SEEDS}
    return x0,[y0[q] for q in Q],ids,x,F,Y,G,d,archive

def switch(G,r,cell):
    h=dict(G,g=G['g'].copy())
    if cell[0]=='O':
        h['g'][1:4]=list(map(int,r['kind']))
    if cell[1]=='O':
        h['U']=G['U']*(float(r['prefactor'])/float(r['plus_prefactor']))
    assert all(h[q] is G[q] for q in G if q not in ('g','U'))
    assert np.array_equal(h['g'][4:],G['g'][4:]) and h['g'][0]==G['g'][0]
    return h

def predict(x,F,h,w,L):
    # Primary path follows 04.3. The independent path uses products on the new kernels.
    P=b.prediction(x,h,F,w,explicit=True)
    g=h['g']
    gg=1+np.tanh(g@w[1])
    lg=1+.5*np.tanh((g@w[5]).reshape(4,16))
    z=b.o.code(h,F)@w[0]
    pre=[(z*gg@w[2+i])@h[name].T+L[i]@(w[6+i]*lg.prod(0)) for i,name in enumerate('UNT')]
    raw=pre[2].copy()
    pre[2]-=F[:,x['fixed']]
    err=diff(P,pre)
    assert err<1e-10
    return P,gg,lg,err,raw

def score(x,ids,F,Y,P):
    assert all(y.shape==p.shape and np.isfinite(p).all() for p,y in zip(P,Y))
    crit=np.argsort(-np.abs(Y[1]),axis=1,kind='stable')[:,:int(np.ceil(.05*Y[1].shape[1]))]
    a,sign=valid_scores(x,ids,F,Y,P,crit,np.ones(1,dtype=bool))
    v={k:('' if k.endswith('_R2') and not np.isfinite(z[0]) else z[0].item()) for k,z in a.items()}
    assert abs(v['E']-np.mean([rel(p,y,f) for p,y,f in zip(P,Y,FLOORS)]))<1e-12
    return v,crit[0],sign[0]

def compare_ref(m,a):
    assert a['valid']=='1'
    return max(abs(float(m[q])-float(a[q])) for q in ('E','u','N','R','equil','reaction','constitutive'))

