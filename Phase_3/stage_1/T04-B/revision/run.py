"""Post-review replication. One isolated process per job. All writes local to revision."""
import sys,os,hashlib,json,csv,io,time,datetime,traceback,platform
from pathlib import Path
from collections import Counter,defaultdict
t0=time.perf_counter()
cpu=time.process_time()
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np,scipy,psutil,threadpoolctl
from scipy.special import expit
from scipy.optimize import brentq
from scipy.stats import beta
R=Path(__file__).resolve().parent
os.chdir(R)
B=R.parent
A=B.parent/'T03-A'
V=B.parent/'T04-B_Review'
root=B.parents[2]
assert R.name=='revision' and B.name=='T04-B' and __debug__ and sys.flags.isolated and sys.dont_write_bytecode
job=sys.argv[1]
assert job in ('fit0','fit1','fit2','predict','score','audit','check')
tag=datetime.datetime.now().astimezone()
out=Path('logs')/(tag.strftime('%Y%m%d_%H%M%S_%f')+'_'+job)
out.parent.mkdir(exist_ok=True)
allowed={B/'manifest.csv',R/'plan.md',R/'run.py'}
target=set()
events=[]
stats={}
source='probability.py' if job in ('predict','score') or job.startswith('fit') else 'evidence.py'
allowed.add(R/source)
def readperms(base,names):
    allowed.update(base/n for n in names)
readperms(B,['split.csv','freeze.json','routes.json'])
if job.startswith('fit'):readperms(B,[f'routing/f{job[-1]}/fit.csv'])
if job=='predict':
    readperms(B,['oof.csv'])
    readperms(R,[f'fit{i}.json' for i in range(3)])
if job=='score':
    readperms(R,['predictions.csv','submitted.json'])
    readperms(B,['cases.csv','reliability/brier.csv'])
if job in ('audit','check'):
    readperms(V,['review.md','recomputed_main_table.csv','recomputed_brier.csv','log_audit_summary.csv','audit_summary.json',
                 'boundary_ci_comparison.csv','independent_audit.py'])
    readperms(B,['lineage/access.jsonl'])
if job=='audit':
    readperms(A,['manifest.csv']+[f'registry/{i:02d}.npz' for i in range(55)])
def rel(p):return os.path.relpath(p,R).replace('\\','/')
def guard(ev,args):
    if ev!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if root not in p.parents:return
    w=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok=p in target if w else p in allowed or p in target
    events.append(dict(path=rel(p),mode='w' if w else 'r',ok=bool(ok)))
    if not ok:raise PermissionError(rel(p))
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def obj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def emit(p,b):
    p=Path(p).absolute()
    assert p.parent in (R,R/'logs')
    target.add(p)
    if p.exists():
        assert p.read_bytes()==b,p
    else:
        with p.open('xb') as h:h.write(b)
def table(p,a):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(a[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(a)
    emit(p,s.getvalue().encode())
def save(p,a):emit(p,(json.dumps(a,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
def check(p,h):
    assert sha(p)==h,rel(p)
def checked(p):
    base=Path(p)
    assert (B/base) in allowed
    check(B/base,original[base.as_posix()]['sha256'])
    return B/base
def cell(r):return r['g'],r['row']
def stamp():
    return {p:sha(p) for p in ('plan.md','run.py',source)}
def code(p):
    exec(compile(Path(p).read_bytes(),p,'exec'),globals())
pools=threadpoolctl.threadpool_info()
err=None
try:
    assert all(p['num_threads']==1 for p in pools)
    check(B/'manifest.csv','ff32ab5105fcecef46ac28d8ab1aa9e7d27865bb1658693d9a3556147b99cc8c')
    original={r['path']:r for r in read(B/'manifest.csv')}
    assert len(original)==197
    if job in ('audit','check'):
        assert all(not Path(p).is_absolute() and '..' not in Path(p).parts for p in original)
        readperms(B,original.keys())
    split={r['g']:r for r in read(checked('split.csv'))}
    fr=obj(checked('freeze.json'))
    assert len(split)==30 and not fr['independent'] and not fr['trigger']
    code(source)
    print(job,stats)
except BaseException:
    err=traceback.format_exc()
    raise
finally:
    runtime=time.perf_counter()-t0
    opened=events.copy()
    table(out.with_suffix('.csv'),opened)
    save(out.with_suffix('.json'),dict(start=tag.isoformat(),command=[sys.executable,'-I','-B']+sys.argv,
        python=sys.version,numpy=np.__version__,scipy=scipy.__version__,threads=pools,threads_end=threadpoolctl.threadpool_info(),
        cwd=str(R),source=stamp(),error=err,stats=stats,wall_s=runtime,cpu_s=time.process_time()-cpu,
        peak_bytes=psutil.Process().memory_info().peak_wset,events=len(opened),blocked=sum(not e['ok'] for e in opened),
        receipt_sha=sha(out.with_suffix('.csv'))))
