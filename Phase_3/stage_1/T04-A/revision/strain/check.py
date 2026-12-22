"""Verify local run receipts and recount MF-3 without importing prediction or scoring code."""
import os,sys,re,hashlib,csv,json,time,platform,datetime as dt
from collections import Counter,defaultdict
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,psutil,threadpoolctl
if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode):raise ValueError('use python -I -B')
D=Path(__file__).resolve().parent
assert re.fullmatch('run[0-9]+',sys.argv[1])
R=D/sys.argv[1]
stamp=dt.datetime.now().astimezone()
access=Counter()
start=time.perf_counter()
def guard(name,args):
    if name!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    wr=bool(args[2]&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND))
    if D.parents[3] not in p.parents and not wr:return
    assert ((p.parent==R and re.fullmatch('verify_[0-9_]+.json',p.name) and not p.exists()) if wr else D in p.parents),p
    access[p.relative_to(D).as_posix(),int(wr)]+=1
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p):
    with (R/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
proof={}
for stage in ('generate','predict','score'):
    p=R/(stage+'.json')
    proof[stage]=sha(p)
    v=json.loads(p.read_text(encoding='utf-8'))
    assert v['ok'] and v['blocked']==0
    assert all(f['num_threads']==1 for f in v['threads']+v['threads_end'])
    for f,h in v['outputs'].items():assert sha(R/f)==h
    for f,h in v['inputs'].items():
        q=D.parents[2]/f
        if D in q.parents:assert sha(q)==h
c=table('cases.csv')
assert not table('mismatches.csv') and not table('failures.csv')
assert len(c)==len({(r['g'],r['row'],r['condition']) for r in c})==2400
out={}
for mode in ['strain','energy']:
    h=[r for r in c if r['condition']==mode]
    cuts={}
    for f in range(3):
        a=[float(r['score']) for r in h if r['scope']=='healthy' and (int(r['fold'])-f)%3==1]
        assert len(a)==120
        cuts[f]=sorted(a)[-6]
    counts=Counter()
    for v in h:
        alarm=float(v['score'])>cuts[int(v['fold'])] and v['tol_ok']=='1'
        true={b for b in (v['member'],v['member2']) if b}
        hit=bool(alarm and true and true.issubset(v['top'].split('|')) and v['refusal']=='0')
        assert int(v['alarm'])==alarm and int(v['top_hit'])==hit
        counts[v['scope']+'_alarm']+=int(alarm)
        counts[v['scope']+'_top']+=int(hit)
    out[mode]=dict(counts)
paired={}
rng=np.random.default_rng(11).integers(25,55,(2000,30))
for s,metric in [('primary','top_hit'),('strong','top_hit'),('healthy','alarm')]:
    strata=defaultdict(dict)
    for r in c:
        if r['scope']==s:strata[int(r['g']),r['row']][r['condition']]=int(r[metric])
    assert len(strata)==360
    gain=Counter();negative=positive=0
    for (g,j),x in strata.items():
        diff=x['energy']-x['strain']
        gain[g]+=diff
        negative+=diff<0;positive+=diff>0
    lo,hi=np.percentile([sum(gain[v] for v in row)/3.6 for row in rng],[2.5,97.5])
    expected=next(w for w in table('paired.csv') if w['scope']==s and w['metric']==metric)
    assert int(expected['added'])==positive and int(expected['removed'])==negative
    assert np.allclose([lo,hi],[float(expected['lo']),float(expected['hi'])],atol=1e-10,rtol=0)
    paired[s]=dict(added=positive,removed=negative,lo=lo,hi=hi)
for r in table('invariance.csv'):assert r['points']==r['identical'] and float(r['score_diff'])==0
assert len(table('invariance.csv'))==150
result=dict(command=[sys.executable,'-I','-B',*sys.argv],start=stamp.isoformat(),self_sha=sha(Path(__file__).resolve()),
            receipts=proof,ok=True,counts=out,paired=paired,threads=threadpoolctl.threadpool_info(),
            python=sys.version,cpu=platform.processor(),numpy=np.__version__,seconds=time.perf_counter()-start,
            peak_bytes=psutil.Process().memory_info().peak_wset)
with (R/stamp.strftime('verify_%Y%m%d_%H%M%S_%f.json')).open('x',encoding='utf8') as f:
    result['access']=[dict(file=k,write=w,opens=v) for (k,w),v in sorted(access.items())]
    json.dump(result,f,indent=2)
print('PASS',out,paired)
