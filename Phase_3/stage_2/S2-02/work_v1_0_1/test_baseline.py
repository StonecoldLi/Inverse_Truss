"""Verify the optional stateless diagnostic using frozen arrays only. Does not read labels or Y1."""
import os,sys,time,csv,json,hashlib,importlib.util
from datetime import datetime
from pathlib import Path
for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np,psutil,threadpoolctl
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
W=Path(__file__).resolve().parent
R=W.parents[3]
B=W.parent/'work'
S=W.parents[1]/'S2-01/work/threshold.py'
key=lambda p:p.relative_to(R).as_posix()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
stamp=lambda:datetime.now().astimezone().isoformat()
t0=stamp()
t=time.perf_counter()
np.eye(2)@np.eye(2)
before=threadpoolctl.threadpool_info()
rec=json.loads((W/'submit_receipt.json').read_bytes())
pins={**rec['inputs'],**rec['outputs']}
inputs={key(W/n):sha(W/n) for n in ('submit_receipt.json','test_baseline.py','baseline_check.py')}
def check(p):
    inputs[key(p)]=sha(p)
    assert pins[key(p)]==inputs[key(p)]
    return p
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod
mc=load('threshold',check(S))
core=load('core',check(B/'core.py'))
module=load('baseline_check',W/'baseline_check.py')
with check(W/'diagnostic.csv').open(encoding='utf8') as f:
    target={(int(r['g']),int(r['j'])):r for r in csv.DictReader(f)}
n,neg,err=0,0,0.
flags=dict(clean=0,uniform=0,spatial=0)
times=[]
for g in range(25,55):
    with np.load(check(B/f'nominal/g{g}.npz'),allow_pickle=False) as f:
        s=json.loads(str(f['metadata']))['joint']
        for k in ('channels','loads','ids'):s[k]=tuple(s[k])
        for k in ('T','directions','rho','cov'):s[k]=f['joint'+k]
        sd=np.sqrt(f['nominalcov'].diagonal()[:2])
    model=core.model(s,'joint',())
    fn=module.prepare(model,sd)
    q=model['q']
    p=q//2
    msg={k:model[k] for k in ('loads','channels','reference','support','model_id')}
    msg['valid']=np.ones(q,dtype=bool)
    u=np.sign(p-1-2*np.arange(p))
    b=((u/np.sqrt((u*u).mean()))[:,None]*np.array([2.,-2.])*sd).ravel()
    mu=s['directions'].sum(axis=1)
    with np.load(check(B/f'observations/g{g}.npz'),allow_pickle=False) as f:
        x=f['z0']-mu
        xu=f['z0_bias']-mu
    for scenario,a in [('clean',x),('uniform',xu),('spatial',x+b)]:
        for j,frame in enumerate(a):
            r=target[g,j]
            payload=dict(msg,baseline=frame)
            t1=time.perf_counter_ns()
            d=fn(payload)
            times.append((time.perf_counter_ns()-t1)/1e6)
            assert d['valid'] and d['flag']==(float(r[scenario])>float(r['cut']))
            err=max(err,abs(d['stat']-float(r[scenario])))
            flags[scenario]+=int(d['flag'])
            n+=1
    valid=dict(msg,baseline=x[0])
    for bad in (dict(valid,current=x[0]),dict(valid,tag=0),dict(valid,model_id=''),
                dict(valid,channels=msg['channels'][::-1]),dict(valid,support=''),dict(valid,valid=np.zeros(q,bool)),
                dict(valid,baseline=x[:2]),dict(valid,baseline=np.full(q,np.nan))):
        d=fn(bad)
        assert not d['valid'] and d['flag'] is None
        neg+=1
    try:module.prepare(model,sd*2.)
    except ValueError as e:assert e.args==('COVARIANCE',)
    else:raise AssertionError('scale mismatch')
    neg+=1
after=threadpoolctl.threadpool_info()
assert all(r['num_threads']==1 for r in before+after)
assert n==15660 and neg==270 and err<1e-8 and all(sha(R/k)==v for k,v in inputs.items())
v=dict(start=t0,end=stamp(),inputs=inputs,threads_before=before,threads_after=after,n=n,max_error=err,flagged=flags,
       invalid_tests=neg,median_ms=np.median(times),p95_ms=np.quantile(times,.95),seconds=time.perf_counter()-t,
       peak_MiB=psutil.Process().memory_info().peak_wset/2**20)
with (W/'baseline_receipt.json').open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
print(n,neg,err,flags,v['seconds'],v['peak_MiB'])
