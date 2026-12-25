"""S2-02/1.0.1. Supplemental checks, no calibration or modification of the primary submission."""
import os,sys,csv,io,struct,subprocess,hashlib,json,datetime,time,math,traceback
from pathlib import Path
from collections import Counter,defaultdict
for name in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np, scipy, psutil,threadpoolctl
from scipy import stats
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
assert len(sys.argv)==2 and sys.argv[1] in ("submit","score")
mode=sys.argv[1]
here=Path(__file__).resolve().parent
base=here.parent/"work"
review=here.parent/"review"
threshold=here.parents[1]/"S2-01/work/threshold.py"
root=here.parents[3]
groups=[35]+[g for g in range(25,55) if g!=35]
mix=("A0","Class2","Class4")
z=("nominal","paired","joint")
version="S2-02/1.0.1"
start=time.perf_counter()
def stamp():return datetime.datetime.now().astimezone().isoformat()
def key(p):return p.relative_to(root).as_posix()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def peak():return psutil.Process().memory_info().peak_wset/2**20
def pools():
    np.eye(2)@np.eye(2)
    t=threadpoolctl.threadpool_info()
    assert t and all(e['num_threads']==1 for e in t)
    return t
receipt=here/(mode+"_receipt.json")
assert not receipt.exists(),"Completed stage, do not repeat."
log=here/'logs'/(mode+"_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
log.mkdir(parents=True)
allow=set()
old={}
given={}
access=Counter()
written={}
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(root):return
    w=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND|os.O_CREAT))
    ok=p.is_relative_to(here) or (not w and p in allow)
    access[key(p),'w' if w else 'r',int(ok)]+=1
    if not ok:raise PermissionError(str(p))
sys.addaudithook(guard)
def pin(p,h=None):
    assert p.resolve()==p
    allow.add(p)
    if p not in given:given[p]=sha(p)
    assert h is None or h==given[p],p
    return p
def source(name):
    if mode=='submit':
        assert name in ('core.py','worker.py','cuts.csv','pipeline.py','gate.json','rules.json','plan.md') or name.startswith(('nominal/','observations/','calibration/'))
    return pin(base/name,old[name])
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def data(p):return json.loads(p.read_bytes())
def archive(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def specs(g):
    a=archive(source(f'nominal/g{g}.npz'))
    spec=json.loads(str(a['metadata']))
    for name,s in spec.items():
        for k in ('ids','loads','channels'):s[k]=tuple(s[k])
        for k in ('T','directions','rho','cov'):s[k]=a[name+k]
    return spec,a['roles']
def file(name,b):
    p=here/name
    assert p.resolve()==p and p.is_relative_to(here)
    with p.open('xb') as f:f.write(b)
    if not p.is_relative_to(log) and p!=receipt:written[key(p)]=sha(p)
def default(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def dump(name,v):file(name,(json.dumps(v,default=default,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode())
def table(name,rr,fields=None):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=fields or list(rr[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rr)
    file(name,f.getvalue().encode('utf8'))
def budget():
    assert time.perf_counter()-start+spent<600 and peak()<1536
    assert sum(p.stat().st_size for p in here.rglob('*') if p.is_file())<300*2**20
def bits(a):return np.ascontiguousarray(a,dtype='<f8').tobytes()
def hbytes(a):return hashlib.sha256(a).hexdigest()
def readspec(g,m):
    return archive(source(f'calibration/g{g}_{m}.npz'))
def check_hashes():
    assert all(sha(p)==h for p,h in given.items())
    assert not any(not k[2] for k in access)
def objhash():return {key(p):h for p,h in given.items()}
def execute(p):exec(compile(p.read_bytes(),str(p),'exec'),globals())
t0=dict(phase=mode,version=version,start=stamp(),threads_before=pools(),runtime=sys.version,
        numpy=np.__version__,scipy=scipy.__version__,psutil=psutil.__version__,threadpoolctl=threadpoolctl.__version__)
try:
    spent=sum(data(p)['seconds'] for p in here.glob('logs/*/session.json'))
    old={r['file']:r['sha256'] for r in rows(pin(base/'manifest.csv','28c3bc4e68018c1032ea3505618fe3907c0116185e284984954c9b120df4b4b8'))}
    assert len(old)==524
    pin(threshold,'fad54f4a99dc26d1f28e18fce3f564529a8364bb5cd6fe55c3c91d7a189f01a3')
    for n in ('plan.md','worker.py','run.py','supplement.py'):pin(here/n)
    if mode=='submit':
        for n in ('core.py','worker.py','pipeline.py','gate.json','rules.json','plan.md'):source(n)
        assert data(base/'gate.json')['pass']
        dump('config.json',dict(at=stamp(),version=version,inputs=objhash(),order_seed=[2026122403,'g',2],
             max_wall_s=600,max_process_MiB=1536,max_increment_MiB=300,stress='balanced station halves',rms_sigma=2,
             auxiliary_quantile=.99,mode='observational checks; no switching',estimators='S2-02/1.0.0'))
        execute(here/'supplement.py')
    else:
        prior=data(pin(here/'submit_receipt.json'))
        for k,h in {**prior["inputs"],**prior["outputs"]}.items():pin(root/k,h)
        for n in ('evaluate.py','evidence.py'):execute(pin(here/n))
        dump('score_config.json',dict(at=stamp(),inputs=objhash()))
    main()
    check_hashes()
    budget()
    t0['success']=True
    dump(receipt.name,dict(at=stamp(),inputs=objhash(),outputs=written))
except BaseException:
    t0.update(success=False,error=traceback.format_exc())
    raise
finally:
    t0.update(end=stamp(),seconds=time.perf_counter()-start,peak_MiB=peak(),threads_after=pools(),
              inputs=objhash(),outputs=written,denied=sum(v for k,v in access.items() if not k[2]))
    table(log/'access.csv',[dict(path=p,mode=m,allowed=a,opens=v) for (p,m,a),v in sorted(access.items())])
    t0["access_sha256"]=sha(log/"access.csv")
    dump(log/'session.json',t0)
    print(mode,t0['success'],round(t0['seconds'],2),round(t0['peak_MiB'],1))
