"""Post-submission executor checks. Recover the coefficient and its unconstrained interval
from full precision only, and verify raw triple readings against an independent calculation."""
import os,sys,time,datetime,hashlib,json,csv,io
from pathlib import Path
from collections import defaultdict
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,psutil,threadpoolctl
W=Path(__file__).resolve().parent
B=W.parent/'work'
root=W.parents[3]
R=W.parents[2]/'stage_1/T03-A'
t0=time.perf_counter()
now=lambda:datetime.datetime.now().astimezone().isoformat()
start=now()
def threads():
    np.eye(2)@np.eye(2)
    t=threadpoolctl.threadpool_info()
    assert t and all(r['num_threads']==1 for r in t)
    return t
before=threads()
inputs={};outputs={}
def pin(p,h=None):
    assert p.resolve()==p and p.is_relative_to(root)
    k=p.relative_to(root).as_posix()
    if k not in inputs:
        with p.open('rb') as f:
            d=hashlib.sha256()
            for a in iter(lambda:f.read(2**20),b''):d.update(a)
        inputs[k]=d.hexdigest()
    assert h is None or inputs[k]==h
    return p
def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def save(n,rr):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rr[0]),lineterminator='\n')
    w.writeheader();w.writerows(rr)
    b=buf.getvalue().encode()
    p=W/n
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open('xb') as f:f.write(b)
    outputs[n]=hashlib.sha256(b).hexdigest()
pin(W/'boundaries.py')
cfg=json.loads(pin(W/'rules.json').read_bytes())
assert json.loads(pin(W/'validation.json').read_bytes())['passed']
old={r['file']:r['sha256'] for r in table(pin(B/'manifest.csv',cfg['original']))}
def src(base,n):return pin(base/n,old[n] if base==B else None)
reg={r['file']:r['sha256'] for r in table(pin(R/'manifest.csv','b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7'))}
selected=defaultdict(dict);layouts=defaultdict(list);targets=set()
for b in [B,W]:
    k=lambda r:(int(r['g']),r['cfg'],int(r['j']))
    scores={k(r):r for r in table(src(b,'scored.csv')) if r['empty_ci']=='1'}
    for v in table(src(b,'submitted.csv')):
        g,name,j=k(v)
        if k(v) in scores or (g in [35,44,53] and name.endswith('_z_rep3') and j in (0,1,38,39)):
            selected[g][name,j]=(v,scores.get(k(v)))
            targets.add((g,name))
    for v in table(src(b,'layout.csv')):
        pair=int(v['g']),v['cfg']
        if pair in targets:
            layouts[pair].append((int(v['input_rank']),int(v['slot0']),int(v.get('repeat',1))-1,float(v['sigma_C06_mm']),float(v['sigma_WX_mm'])))
truth={(int(r['g']),int(r['j'])):r for r in table(src(B,'labels.csv'))}
intervals=[];samples=[]
for g,records in sorted(selected.items()):
    f=f'registry/{g}.npz'
    with np.load(pin(R/f,reg[f]),allow_pickle=False) as x:
        ids=list(map(str,x['member_ids']));rho=x['rho'];T=x['T']
    tag='pilot' if g in [35,44,53] else 'design'
    with np.load(src(B,f'artifacts/{tag}/g{g}/operator.npz'),allow_pickle=False) as op:
        G=op['G'];N=op['N']
    with np.load(src(B,f'artifacts/generate/g{g}/frames.npz'),allow_pickle=False) as y:
        signal=y['signal'];eta=y['eta']
    for (name,j),(v,r) in records.items():
        a=np.array(sorted(layouts[g,name]))
        ix,rep=a[:,1].astype(int),a[:,2].astype(int)
        sd=a[:,3:]
        e=[eta[j]]
        for l in range(1,int(rep.max())+1):
            pair=np.random.Generator(np.random.PCG64([2026122603,g,j,l+1])).standard_normal((2,G.shape[1],2))
            e.append(pair[1]-pair[0])
        obs=signal[j,ix]+np.asarray(e)[rep,ix]*sd
        assert hashlib.sha256(obs.astype('<f8').tobytes()).hexdigest()==v['input_sha']
        if r:
            h=ids.index(v['first'])
            t=T[h] if name=='main10_geo' else G[h,ix,None]*N[h]
            weight=.5/(sd*sd)
            energy=np.sum(weight*t*t)
            mid=np.sum(weight*t*obs)/energy
            half=1.959963984540054/np.sqrt(energy)
            cap=.8/(1-.8*rho[h])
            gap=mid-half-cap
            assert gap>0 and v['interval']=='[]' and r['covered']=='0'
            assert abs(float(v['score'])-energy*cap*(2*mid-cap))<1e-6
            true=truth[g,j]
            intervals.append(dict(version='1.1.0' if name.endswith(('_tri','_reopt','_reseat','_rep3')) else '1.0.0',
                 g=g,cfg=name,ref=v['ref'],case=r['case'],j=j,scope=r['scope'],d=r['d'],target=true['member'],
                 first=v['first'],unique_hit=r['unique_hit'],covered=r['covered'],mid=mid,half=half,cap=cap,excess=gap))
        if g in (35,44,53) and name.endswith('_z_rep3') and j in (0,1,38,39):
            # Average three pairs and whiten with 2 sigma^2 / 3 only for this algebraic check.
            y=obs.reshape(-1,3,2).mean(axis=1)
            w=np.sqrt(1.5)/sd[::3]
            z=(w*y).ravel()
            templates=(G[:,ix[::3],None]*N[:,None,:]*w).reshape(len(ids),-1)
            energy=np.einsum('ij,ij->i',templates,templates)
            dot=templates@z
            c=np.clip(np.divide(dot,energy,out=np.zeros_like(dot),where=energy>1.e-15),0,.8/(1-.8*rho))
            gain=c*(2*dot-c*energy)
            diff=abs(float(gain.max())-float(v['score']))
            assert diff<1.e-6
            samples.append(dict(g=g,j=j,cfg=name,score_raw=v['score'],score_from_mean=gain.max(),absolute_gap=diff))
    del G
assert len(intervals)==167 and len(samples)==84
save('interval_detail.csv',intervals)
save('repeat_equivalence.csv',samples)
for k,h in inputs.items():
    assert hashlib.sha256((root/k).read_bytes()).hexdigest()==h
info=dict(start=start,end=now(),before=before,after=threads(),elapsed_s=time.perf_counter()-t0,
   peak_mib=psutil.Process().memory_info().peak_wset/2**20,max_score_gap=max(t['absolute_gap'] for t in samples),
   min_excess=min(t['excess'] for t in intervals),versions=[sys.version,np.__version__],inputs=inputs,outputs=outputs)
p=W/'boundary_checks.json'
if not p.exists():
    with p.open('x',encoding='utf-8') as f:json.dump(info,f,indent=2)
else:assert json.loads(p.read_bytes())['outputs']==outputs
print({k:v for k,v in info.items() if k in ('max_score_gap','min_excess','peak_mib','elapsed_s')})
