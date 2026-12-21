"""Read-only 06.1B checks. 'index' and 'record' only seal new B evidence, never rerun training."""
from hard06 import *
from train_b import guard
import hashlib
import re
from collections import Counter
EVAL=B/'evaluation'
def eq(a,z,tol=1e-10):
    assert np.allclose(a,z,rtol=tol,atol=tol),(a,z)
def index_rows(archive=False):
    weights=[]
    for row in read(B/'runs.csv'):
        s=int(row['seed'])
        prev=next(v for v in read(D/'direct_heads.csv') if v['preferred']=='1' and int(v['seed'])==s)
        h=B/f'runs/hard_{s}.npz'
        for method in ('direct','recovered','hard'):
            path=h if method=='hard' else (D/prev['weights']).resolve()
            digest=row['weights_sha'] if method=='hard' else prev['weights_sha']
            assert digest==sha(path)
            weights.append(dict(method=method,seed=s,distribution='S',model='B11',slots='H+',state='H',
                           step=20000,index0=199,weights=b.os.path.relpath(path,ROOT).replace('\\','/'),
                           sha256=digest,parameters='w0 w1 w2 w5 w6' if method=='hard' else 'w0-w8',
                           output='direct u,N,R' if method=='direct' else 'u,An@u,Kcf@u-Fc',
                           lambda_='0' if method=='hard' else '',updated_steps=20000 if method=='hard' else 0,
                           orders=f'../03/orders/{s}.npz',order_key='Hplus_index',order_sha=row['order_sha']))
    if archive:table('weights.csv',weights)
    assert read('weights.csv')==[{k:str(v) for k,v in r.items()} for r in weights]
def training():
    guard()
    V=assemble(b.sel)
    rows=read(B/'runs.csv')
    val_by_seed={}
    assert [int(r['seed']) for r in rows]==list(seeds)
    receipts={int(r['seed']):r for r in read(B/'initial.csv')}
    full_log=[]
    for a in rows:
        s=int(a['seed'])
        stem=B/'runs'/f'hard_{s}'
        rec=js(stem.with_suffix('.json'))
        assert a=={k:str(v) for k,v in rec.items()}
        assert (rec['fixed'],rec['index0'],rec['lambda_'],rec['positions'])==(20000,199,0,320000)
        assert rec['gate_sha']==sha(B/'gate_b.json') and rec['fit_sha']==sha(B/'train_b.py')
        assert rec['order_sha']==sha(A/f'orders/{s}.npz') and b.digest(order(s))==receipts[s]['Hplus_index']
        for k,w in zip(WIDS,start(s)):assert b.digest(w)==receipts[s][f'w{k}']
        scores=B/'runs'/f'hard_{s}_validation.npz'
        assert rec['validation_sha']==sha(scores) and rec['weights_sha']==sha(stem.with_suffix('.npz'))
        assert rec['log_sha']==sha(stem.with_suffix('.csv'))
        data=b.load(scores)
        log=read(stem.with_suffix('.csv'))
        full_log.extend(log)
        assert len(log)==200 and list(data['tags'])==b.sel and list(data['keys'])==templates+inner
        assert ''.join(data['channels'])==Q and np.array_equal(data['steps'],np.arange(100,20001,100))
        obj=data['train_objective']
        assert obj.shape==(20000,) and np.isfinite(obj).all() and obj.min()>=0
        assert data['errors'].shape==(200,18,34,3)
        z=b.load(stem.with_suffix('.npz'))
        assert set(z)=={'step'}|{f'{p}{k}' for p in 'wmv' for k in WIDS} and int(z['step'])==20000
        for k,w in zip(WIDS,start(s)):
            assert z[f'w{k}'].shape==(200,*w.shape)
            assert z[f'w{k}'].dtype==np.float64 and z[f'm{k}'].shape==z[f'v{k}'].shape==w.shape
            assert (z[f'v{k}']>=0).all()
        assert all(np.isfinite(v).all() for v in z.values())
        best=np.inf;last=0;would=None
        for j,r in enumerate(log):
            h=(j+1)*100
            assert tuple(int(r[k]) for k in ('seed','valid','step','slots','failures','lambda_'))==(s,612,h,h*16,0,0)
            W=[z[f'w{k}'][j] for k in WIDS]
            a=errors(W,V).reshape(18,34,3)
            eq(a,data['errors'][j],1e-12)
            t=a[:,:30].mean();p=a[:,30:].mean();v=(t+p)/2
            eq([obj[h-100:h].mean(),t,p,v],[float(r[k]) for k in ('loss','template','primary','selection')],1e-12)
            if v<best:best=v;last=h
            elif not would and h-last>=1000:would=h
        assert (last,would or '')==(rec['best'],rec['first_would_stop'])
        assert int(last==20000 or v<float(log[-2]['selection']))==rec['budget_truncated']
        val_by_seed[s]=data['errors'][-1]
    assert read(B/'learning.csv')==full_log
    print('600 checkpoint validations x 612 keys, 60k objective records, initial and ordered slot hashes verified')
    return val_by_seed

def pairing(val):
    records=read('physics_pairs.csv')
    prev={(r['tag'],r['key'],r['seed']):r for r in read('recovery_checks.csv') if r['group']!='train_template'}
    verify=js(EVAL/'checked.json')
    assert len(records)==len(prev)==1980 and verify['paired_sha']==sha(ROOT/'physics_pairs.csv')
    assert Counter(r['group'] for r in records)=={'ID_inner':216,'large_inner':144,'dev_template':1620}
    assert len(set(r['parent'] for r in records))==30
    precision=0.
    for r in records:
        t,k,s=r['tag'],r['key'],r['seed']
        ref=prev.pop((t,k,s))
        assert r['common']==r['valid_hard']==r['valid_recovered']==r['valid_direct']=='1' and r['new_fail']=='0'
        assert r['step']=='20000' and r['index0']=='199' and r['parent']==ref['parent']
        assert all(r[j]==ref[j] for j in ref if j.startswith(('direct_','recovered_')))
        a=np.array([float(r['hard_'+q]) for q in Q])
        eq(a.mean(),float(r['hard_E']))
        eq((a*a).mean(),float(r['hard_MS']))
        assert float(r['J_max_all'])-1e-9<=float(r['hard_MS'])
        for j,q in enumerate(Q):
            n=float(r[q+'_norm'])
            eq(a[j],float(r['hard_'+q+'_abs'])/max(n,floors[j]))
            assert int(r['hard_'+q+'_hit2'])==int(n>floors[j] and a[j]<=.02)
        if t in b.sel:
            v=val[int(s)][b.sel.index(t),(templates+inner).index(k)]
            precision=max(precision,np.max(abs(a-v)))
            eq(a,v)
        else:assert k in inner
    assert not prev
    decision=js(EVAL/'D.json')
    def stat(m,name,g='ID_inner',p95=False):
        stats=[]
        for s in seeds:
            parents={}
            for r in records:
                if r['group']==g and int(r['seed'])==s:
                    parents.setdefault(r['parent'],[]).append(float(r[m+'_'+name]))
            means=[np.mean(values) for values in parents.values()]
            stats.append(np.quantile(means,.95) if p95 else np.mean(means))
        return np.array(stats)
    a,z=stat('direct','E'),stat('hard','E')
    gain=1-z/a
    eq(gain,decision['gain'])
    eq(np.median(gain),decision['median_gain'])
    flags=[]
    for q,g,p,k in [('E','dev_template',False,'template_E'),('N','dev_template',False,'template_N'),
                     ('E','ID_inner',True,'parent_P95')]:
        ratio=stat('hard',q,g,p).mean()/stat('direct',q,g,p).mean()-1
        eq(ratio,decision['degradation'][k])
        flags.append(ratio<=.05)
    assert bool(np.median(gain)>=.05 and (gain>0).sum()>=2 and all(flags))==decision['D']
    assert len(list((EVAL/'fields').rglob('*.gz')))==198 and len(read(EVAL/'envelopes.csv'))==324
    print('1980 paired rows and D verified. Max channel error vs checkpoint on 1836 selection keys:',precision)

def seal(record):
    manifest=ROOT/'manifest_B.csv'
    files=[ROOT/'RESULTS.md',ROOT/'weights.csv',ROOT/'physics_pairs.csv']+sorted(
        p for p in B.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    assert not any(p.suffix in ('.part','.tmp') for p in files)
    doc=(ROOT/'RESULTS.md').read_text(encoding='utf-8-sig')
    assert '## 06.1B' in doc
    for ref in re.findall(r'\]\(([^)]+)\)',doc):
        assert (ROOT/ref.split('#')[0]).exists(),ref
    if record:
        table(manifest,[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files])
    items=read(manifest)
    assert [a['path'] for a in items]==[p.relative_to(ROOT).as_posix() for p in files]
    for r,p in zip(items,files):
        raw=p.read_bytes()
        if p==ROOT/'RESULTS.md':raw=raw[:int(r['bytes'])]
        assert len(raw)==int(r['bytes']) and hashlib.sha256(raw).hexdigest()==r['sha256']
    print('06.1B manifest verified',len(files),sha(manifest))
if __name__=='__main__':
    assert sys.argv[1:] in ([],['record'],['index'])
    pairing(training())
    index_rows(sys.argv[1:]==['index'])
    if sys.argv[1:]!=['index']:seal(sys.argv[1:]==['record'])
