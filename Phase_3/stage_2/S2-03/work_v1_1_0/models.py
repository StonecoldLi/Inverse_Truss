"""Nominal layout and binding. No observation or scoring reads."""
def expected():
    return (set(rules['new']) | {cfg(10,a,n) for n in rules['precision'] for a in rules['reopt']} |
            {cfg(10,'z_rep3',n) for n in rules['precision']} | {cfg(r,'z_rep3') for r in rules['repeat']})
def nominal_choices(x,G0,N,sd,lays):
    choose=module('choices',pin(W/'choices.py'))
    design=module('design',base('design.py'))
    t=time.perf_counter()
    rec=choose.build(x,G0,N,sd,lays,design)
    assert len(rec)==21 and {a['cfg'] for a in rec}==expected()
    data={}
    for r in rec:
        for k in ('order','sigma','gain'):data[r['cfg']+'__'+k]=np.asarray(r[k])
    data['elapsed_s']=np.array(time.perf_counter()-t)
    return data
def extract(b):
    specs=[]
    for k in b:
        if not k.endswith('__order'):continue
        name=k[:-7]
        tag,a=name.split('_',1)
        n=tag.rstrip('0123456789')
        r=int(tag[len(n):])
        order=b[k]
        slots=np.sort(order)
        rep=3 if a=='z_rep3' else 1
        sigma=b[name+'__sigma']
        sig=hashlib.sha256(slots.astype('<i8').tobytes()+payload(sigma)+(b'rep3' if rep==3 else b'')).hexdigest()
        specs.append(dict(cfg=name,rate=r,noise=n,arm=a,slots=slots,order=order,rep=rep,sigma=sigma,
                  gain=float(b[name+'__gain']),signature=sig))
    assert len(specs)==21 and {v['cfg'] for v in specs}==expected()
    return specs
def bindings(i,x,G0,N,mu,r):
    # A distinct physical frame ID for every repeat; do not collapse into a smaller covariance.
    orig=module('nominal_setup',base('setup_models.py'))
    orig.split,orig.np,orig.hashlib=split,np,hashlib
    if r['rep']==1:return orig.make_spec(i,x,G0,N,mu,r)[0]
    spec=orig.make_spec(i,x,G0,N,mu,dict(r,slots=np.repeat(r['slots'],3),sigma=np.repeat(r['sigma'],3,axis=0)))[0]
    spec['channels']=tuple(f"{v}/R{j//2%3+1}" for j,v in enumerate(spec['channels']))
    assert len(set(spec['channels']))==len(spec['cov'])
    return spec
def frozen_layout(i):
    return arrays(get('cal10',i,'layout.npz'))
def archive_line(v):
    p=ROOT/v['path']
    if p.is_relative_to(B):base(p.relative_to(B).as_posix())
    assert p.is_relative_to(B) or p.is_relative_to(W)
    return arrays(pin(p,v['sha256']))
