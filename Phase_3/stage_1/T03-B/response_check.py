"""Within-graph negative controls on the frozen scores. No predictor or new calibration."""
from pathlib import Path
import io,csv,sys,hashlib,json,time,datetime,statistics,platform
from collections import defaultdict
D=Path(__file__).resolve().parent
assert sys.flags.isolated and not sys.flags.optimize and sys.dont_write_bytecode and Path.cwd()==D
assert sys.argv[1:] in (['create'],['verify'])
verify=sys.argv[1]=='verify'
import os,psutil
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
events=[]
def hook(e,a):
    if e not in ('open','os.listdir','os.scandir','os.mkdir') or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(D.parents[2]):return
    w=e=='os.mkdir' or e=='open' and bool(a[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok=(not w or not verify) and p in {D/n for n in ('response_check.py','eval/cases.csv','eval/checksums.json','response_check.csv','response_check.json')}
    events.append([now(),str(p),int(w),int(ok)])
    if not ok:raise PermissionError(p)
sys.addaudithook(hook)
start=now();tic=time.perf_counter()
def sha(k):return hashlib.sha256(Path(k).read_bytes()).hexdigest()
assert sha('eval/cases.csv')==json.loads(Path('eval/checksums.json').read_bytes())['cases.csv']
sets=defaultdict(list)
with Path('eval/cases.csv').open(encoding='utf-8-sig',newline='') as f:
    for r in csv.DictReader(f):
        if r['pool']=='dev' and r['scope'] in ('primary','healthy') and r['method'] in ('Mask','Shuffle','B'):
            sets[r['method'],r['seed'],r['g'],r['noise']].append(r)
assert len(sets)==540
rows=[]
for (m,seed,g,noise),v in sorted(sets.items()):
    h=[q for q in v if q['scope']=='healthy'];a=[q for q in v if q['scope']=='primary']
    assert len(h)==len(a)==12
    scores=lambda arr:[float(q['score']) for q in arr]
    pair=sum((x>y)+.5*(x==y) for x in scores(a) for y in scores(h))/144
    n=len({(q['score'],q['top'],q['amplitudes']) for q in v})
    if m=='Mask':assert n==1 and pair==.5
    rows.append(dict(method=m,seed=seed,g=g,noise=noise,distinct=n,auc=pair,health=statistics.mean(scores(h)),damage=statistics.mean(scores(a)),
                false_alarms=sum(int(t['alarm']) for t in h),alarms=sum(int(t['alarm']) for t in a),top_hit=sum(int(t['top_hit']) for t in a)))
def put(k,s):
    p=Path(k)
    if verify or p.exists():assert p.read_bytes()==s
    else:
        with p.open('xb') as f:f.write(s)
buf=io.StringIO(newline='');w=csv.DictWriter(buf,list(rows[0]));w.writeheader();w.writerows(rows)
put('response_check.csv',buf.getvalue().encode('utf-8-sig'))
stat={f'{m}_{s}_{n}':statistics.mean(q['auc'] for q in rows if (q['method'],q['seed'],q['noise'])==(m,s,n)) for m,s,g,n in sets}
print(stat)
if not verify:
    put('response_check.json',json.dumps(dict(start=start,finish=now(),command=[sys.executable,'-I','-B',*sys.argv],source=sha(__file__),
        compute='stdlib single process, no BLAS',cpu=platform.processor(),python=sys.version,seconds=time.perf_counter()-tic,
        peak=psutil.Process().memory_info().peak_wset,groups=len(rows),stat=stat,events=events),indent=2).encode())
assert all(q[-1] for q in events)
