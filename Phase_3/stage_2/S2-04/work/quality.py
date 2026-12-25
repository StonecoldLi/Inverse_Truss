"""Post-submission numerical consistency checks and error decomposition. No model calls."""
import os,sys,csv,io,hashlib,math,time,datetime,json
from pathlib import Path
from collections import Counter,defaultdict
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,threadpoolctl,psutil
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
W=Path(__file__).resolve().parent
root=W.parents[3]
timer=time.perf_counter()
before=threadpoolctl.threadpool_info()
opens=Counter()
def hook(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.is_relative_to(root):
        assert p.is_relative_to(W)
        opens[p.relative_to(W).as_posix()]+=1
sys.addaudithook(hook)
H=lambda b:hashlib.sha256(b).hexdigest()
inputs={};outputs={}
def get(k,h=None):
    b=(W/k).read_bytes();inputs[k]=H(b)
    if h:assert h==H(b)
    return b
def put(k,b):
    with (W/k).open('xb') as f:f.write(b)
    outputs[k]=H(b)
def rows(data):return csv.DictReader(io.StringIO(data.decode()))
def emit(name,a):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,list(a[0]),lineterminator='\n')
    w.writeheader();w.writerows(a)
    put(name,f.getvalue().encode())
def main():
    get('quality.py')
    final=json.loads(get('artifacts/release.json'))
    out=final['outputs']
    for k,h in out.items():get(k,h)
    raw=json.loads(get('artifacts/report/g0/receipt.json'))['outputs']
    for k,h in raw.items():
        p=Path(k).name
        get('artifacts/raw_report/'+p if p in out else p,h)
    signed=json.loads(get('artifacts/seal/g0/fixed.json'))['files']
    def local(k):
        return get(k,signed[(W/k).relative_to(root).as_posix()])
    rec=list(rows(get('recovery.csv')))
    changes=0
    by=defaultdict(list)
    for r,z in zip(rec,rows(get('artifacts/raw_report/recovery.csv'))):
        if r!=z:
            assert {k for k in r if r[k]!=z[k]}=={'coverage'}
            assert z['coverage']=='0' and r['coverage']=='1' and float(z['hi'])==math.nextafter(.8,0.) and z['d']=='0.8'
            changes+=1
        by[r['scope'],r['method']].append(r)
    assert changes==final['coverage_changes']
    decomp=[]
    for (s,m),v in by.items():
        wrong=[float(r['d_hat']) for r in v if r['wrong_first']=='1']
        any_true=[float(r['L1'])-float(r['L1_zero']) for r in v if r['published']=='1' and not int(r['wrong_first'])]
        excess=sum(float(r['L1'])-float(r['L1_zero']) for r in v)
        assert abs(excess-sum(wrong)-sum(any_true))<1e-10
        decomp.append(dict(scope=s,method=m,n=len(v),wrong=len(wrong),wrong_mean_d=sum(wrong)/len(wrong) if wrong else '',
           wrong_excess=sum(wrong)/len(v),on_true=len(any_true),on_true_delta=sum(any_true)/len(v),L1_delta=excess/len(v)))
    checks=[]
    for g in range(25,55):
        with np.load(io.BytesIO(local(f'artifacts/known/g{g}/nominal.npz')),allow_pickle=False) as a:
            T=a['T']/(2**.5*a['sigma']);rho=a['rho'];idx={str(v):i for i,v in enumerate(a['member_ids'])}
            sd=2**.5*a['sigma']
        for phase in ('known','submit'):
            pref=f'artifacts/{phase}/g{g}/'
            with np.load(io.BytesIO(local(pref+'frames.npz')),allow_pickle=False) as a:obs=a['delta_mm']/sd
            err=np.zeros(5);last={};n=0
            for r in rows(local(pref+'traces.csv')):
                j=int(r['j']);i=idx[r['candidate']];y=obs[j];n+=1
                key=j,i,r['branch']
                old=float(r['before']);a=float(r['alpha']);after=float(r['after'])
                assert last.get(key,(1,.05))==(int(r['step']),old)
                last[key]=(int(r['step'])+1,after) if a else (None,None)
                res=lambda d:T[i]*(d/(1-rho[i]*d))-y
                J=float(r['Jnorm']);slope=float(r['slope'])
                raw_d=old-slope/J**2 if J>1e-7 else old
                next_d=old+a*(max(0.,min(.8,raw_d))-old)
                if a:assert a==.5**(int(r['trials'])-1)
                grad=0.
                if r['branch']=='physics':
                    q=T[i]/(1-rho[i]*old)**2
                    grad=abs(np.sum(q*res(old))-slope)/(1+np.linalg.norm(q)*np.linalg.norm(res(old)))
                err=np.maximum(err,[abs(np.linalg.norm(res(old))-float(r['r_before'])),
                    abs(np.linalg.norm(res(after))-float(r['r_after'])),abs(raw_d-float(r['raw']))/(1+abs(raw_d)),
                    abs(next_d-after),grad])
            assert max(err)<1e-8,(g,phase,err)
            checks.append(dict(g=g,phase=phase,n=n,pre_gap=err[0],post_gap=err[1],raw_scaled=err[2],step_gap=err[3],physics_gradient_scaled=err[4]))
    assert sum(r['n'] for r in checks)==len(get('traces.csv').splitlines())-1
    emit('decomposition.csv',decomp);emit('trajectory_check.csv',checks)
    after=threadpoolctl.threadpool_info()
    assert before and all(b['num_threads']==1 for b in before+after)
    print('endpoints',changes,'trace rows',sum(r['n'] for r in checks))
    put('artifacts/quality.json',json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),
        seconds=time.perf_counter()-timer,peak_mib=psutil.Process().memory_info().peak_wset/2**20,before=before,after=after,
        inputs=inputs,outputs=outputs,opens=opens),indent=2).encode())
if not (W/'artifacts/quality.json').exists():main()
else:
    for k,h in json.loads(get('artifacts/quality.json'))['outputs'].items():get(k,h)
