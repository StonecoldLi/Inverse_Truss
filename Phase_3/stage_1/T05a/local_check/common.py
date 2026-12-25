"""Index of states in the finite hypothesis set. One unknown rod is never searched."""
grid=cfg['d'];abs_bow=cfg['abs_bow']
bows=[s*r for r in abs_bow[1:] for s in (1,-1)]
states=[(d,r) for r in [0.]+bows for d in grid]
def mech(d,r):return ('BM' if d else 'B') if r else ('M' if d else 'H')
mechanisms=np.array([mech(*c) for c in states])
groups=np.array([[0,states.index((d,0)),states.index((0,r)),states.index((d,r))] for r in bows for d in grid[1:]])
def groupkey(m,ld,i):
    d,r=states[groups[i,3]]
    return dict(member=m,load=ld,d=d,ratio=r)
pairs=list(itertools.combinations(range(4),2))
pair_names=['H/M','H/B','H/BM','M/B','M/BM','B/BM']
labels=['dx_mm','dy_mm','mid_mm','plus_ue','minus_ue','mean_ue','diff_ue']
threshold=4*np.asarray(cfg['sd'])*np.array([2**.5,2**.5,1.,2**.5,2**.5,2**.5,2**.5])
from functools import lru_cache
@lru_cache(maxsize=1)
def errors():
    lower=np.array([.002,.005,.005,.5,.5,.5,1.])
    native=R/'native_summary.json'
    if native.exists():
        a=json.loads(native.read_bytes())
        assert a['n']==a['ok'] and a['mesh_ok']==a['n_comparisons']
        p=a['allowances']
        side=max(p['plus_ue'],p['minus_ue'])
        raw=np.array([p['dx_mm'],p['dy_mm'],p['dy_mm'],side,side,max(p['mean_ue'],side),max(p['diff_ue'],2*side)])
        lower=np.maximum(lower,raw)
    return lower
def db():
    gauges={(int(v['member']),float(v['abs_bow'])):float(v['offset']) for v in rows('gauges.csv')}
    data=defaultdict(dict)
    for v in rows('states.csv'):
        assert v['valid']=='1'
        m=int(v['member']);r=float(v['abs_bow']);d=float(v['d'])
        key=(v['scheme'],int(v['alpha']),float(v['factor']),v['shear'])
        data[m,v['load'],key][d,r]={k:float(x) for k,x in v.items() if k not in ['scheme','shear','load']}
    assert len(data)==512 and all(len(rec)==18 for rec in data.values())
    return gauges,data
def scenarios():
    out=[('fixed',0,1.,'section')]
    out+=[('coupled',a,t,h) for a,t,h in itertools.product(cfg['alpha'],cfg['scales'],['section','cowper'])]
    return out
def pick(alpha,eta,one=False):
    return [i for i,(k,a,z,h) in enumerate(scenarios()) if k=='coupled' and a in alpha and abs(z-1)<eta+1e-9 and (not one or h=='section')]
