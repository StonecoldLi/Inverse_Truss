"""Package deterministic views and cost summaries from the original receipts."""
from pathlib import Path
import os,sys,csv,io,datetime,hashlib,json,math,time
from collections import defaultdict
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
D=Path(__file__).resolve().parent
assert D.name=='T05a' and D==Path.cwd()
ts=datetime.datetime.now().astimezone()
start=time.perf_counter()
log=D/'logs'/ts.strftime('%Y%m%d_%H%M%S_%f_present')
log.mkdir(exist_ok=False)
access=[]
def guard(e,a):
    if e!='open' or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if D.parents[2] not in p.parents:return
    w=bool(a[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC))
    ok=D in p.parents and (not w or log in p.parents or p in [D/'report.html',D/'cost.csv'])
    access.append([os.path.relpath(p,D),'w' if w else 'r',ok])
    if not ok:raise PermissionError(p)
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with Path(p+'.csv').open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def emit(p,b):
    if Path(p).exists():assert Path(p).read_bytes()==b
    else:
        with Path(p).open('xb') as h:h.write(b)
def key(r):return r['member'],float(r['d']),float(r['ratio']),r['load']
def percentile(a,q):
    x=sorted(a)
    j=q*(len(x)-1)
    return x[int(j)]+(j-int(j))*(x[math.ceil(j)]-x[int(j)])
def execute():
    cost=[]
    for k in ('20261223_130639_947090_pilot','20261223_130659_545905_expanded'):
        p='logs/'+k+'/'
        r=json.loads(Path(p+'process.json').read_bytes())
        assert r['status']=='ok' and sha(p+'timing.csv')==r['timing_sha'] and not r['blocked']
        g=defaultdict(list)
        for row in read(p+'timing'):g[row['operation']].append(row)
        for task,rows in g.items():
            batch=int(rows[0]['solutions'])
            times=[1e3*float(a['seconds']) for a in rows]
            cost.append(dict(stage=k.split('_')[-1],operation=task,batches=len(rows),batch_size=batch,
                first_ms=times[0],sum_ms=sum(times),batch_p50_ms=percentile(times,.50),batch_p95_ms=percentile(times,.95),
                peak_process_bytes=r['peak_working_set'],stage_wall_s=r['seconds']))
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(cost[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(cost)
    emit('cost.csv',buf.getvalue().encode())
    channels=['dx_mm','dy_mm','plus_ue','minus_ue','mean_ue','diff_ue','mid_mm']
    meas={r['channel']:float(r['sd_observation']) for r in read('measurement')}
    margin=defaultdict(float)
    for prefix in ('pilot','expanded'):
        for t in read(prefix+'_convergence'):
            if t['contrast'].endswith('8_16'):
                for ch in channels:margin[key(t),ch]+=float(t[ch+'_end'])
    codes={}
    states=[]
    for r in read('actual')+read('controlled'):
        k=key(r)
        codes[k]=len(states)
        states.append([[float(r[c]),2*meas[c]+margin[k,c]] for c in channels])
    comparisons=defaultdict(dict)
    for c in read('contrasts'):
        comparisons[key(c)][c['pair']]=sum((1<<j)*int(c[col]) for j,col in enumerate(channels)) if int(c['valid']) else -1
    sections={}
    for q in read('quartets'):
        m,d,s,name=key(q)
        keystr='/'.join([m,name,q['denom'],'1' if s>0 else '-1',q['d']])
        indexes=[codes[m,f,g,name] for f,g in [(0,0),(d,0),(0,s),(d,s)]]
        checks=comparisons[key(q)]
        flag=[checks[h] for h in ['H_M','H_B','H_BM','M_B','M_BM','B_BM']]
        assert int(q['increments'])==int(all(h>=0 and (h&63) for h in flag))
        assert int(q['with_direct'])==int(all(h>0 for h in flag))
        sections[keystr]=[float(q['N']),indexes,flag]
    assert len(states)==1320 and len(sections)==800
    body=Path('view.tpl').read_text(encoding='utf-8')
    assert body.count('PAYLOAD')==1
    payload=json.dumps(dict(states=states,groups=sections),separators=(',',':'),allow_nan=False)
    emit('report.html',body.replace('PAYLOAD',payload).encode())
    return dict(states=len(states),views=len(sections),report_sha=sha('report.html'),cost=sha('cost.csv'))
ok=False
try:
    out=execute()
    print(out)
    ok=True
finally:
    emit(log/'session.json',json.dumps(dict(start=ts.isoformat(),ok=ok,seconds=time.perf_counter()-start,
        args=[sys.executable,'-I','-B']+sys.argv,python=sys.version,code=sha('present.py'),
        files=access,result=globals().get('out')),indent=2).encode())
