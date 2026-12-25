"""T05a runner. One numeric thread, timestamped receipts, immutable result tables."""
import sys,os,io,time,platform,csv,hashlib,datetime,traceback,json
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np,psutil,threadpoolctl
from collections import Counter,defaultdict
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
base=Path(__file__).resolve().parent
assert base.name=='T05a' and base==Path.cwd()
stage=sys.argv[1]
assert stage in ('pilot','expanded','analysis','audit')
stamp=datetime.datetime.now().astimezone()
logs=base/'logs'/(stamp.strftime('%Y%m%d_%H%M%S_%f_')+stage)
logs.mkdir(parents=True)
events=[]
t0=time.perf_counter()
cpu=time.process_time()
def watch(event,args):
    if event!='open' or not isinstance(args[0],(bytes,str,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if base.parents[2] not in p.parents:return
    w=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC))
    ok=base in p.parents and (not w or logs in p.parents or p.parent==base)
    events.append([os.path.relpath(p,base).replace('\\','/'),'w' if w else 'r',int(ok)])
    if not ok:raise PermissionError(str(p))
sys.addaudithook(watch)
def sha(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def read(file):
    with Path(file).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def raw(path,b):
    f=Path(path)
    if f.exists():
        if f.read_bytes()!=b:raise RuntimeError(f'previous output differs {f}')
    else:
        with f.open('xb') as h:h.write(b)
def save(path,x):
    raw(path,(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2,default=lambda a:a.item())+'\n').encode())
def table(path,rows,headers=None):
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=headers or list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    raw(path,b.getvalue().encode())
def threads():
    t=threadpoolctl.threadpool_info()
    assert t and all(z['num_threads']==1 for z in t)
    return t
def group(d,key):
    out=defaultdict(list)
    for r in d:out[tuple(r[k] for k in key)].append(r)
    return out
def load(name):
    exec(compile(Path(name).read_bytes(),name,'exec'),globals())
def timing(group,start,n):
    samples.append(dict(operation=group,seconds=time.perf_counter()-start,solutions=n))
samples=[]
status='running'
try:
    before=threads()
    matrix=json.loads(Path('config.json').read_bytes())
    members=read('source/specimens.csv')
    assert [r['member'] for r in members]==matrix['members'] and all(r['tag']==matrix['parent'] for r in members)
    sd=matrix['single_read_sd']
    idx=['member','d','ratio','load']
    load('beam.py')
    for file in ['run.py','beam.py','config.json','plan.md','source/specimens.csv']:
        raw(logs/(Path(file).name+'.txt'),Path(file).read_bytes())
    name='experiment.py' if stage in ('pilot','expanded') else stage+'.py'
    raw(logs/(name+'.txt'),Path(name).read_bytes())
    load(name)
    result=main()
    print(result,flush=True)
    after=threads()
    assert all(x[2] for x in events)
    status='ok'
except BaseException:
    status=traceback.format_exc()
    raise
finally:
    wall=time.perf_counter()-t0
    opened=events[:]
    table(logs/'access.csv',[dict(path=p,mode=m,allowed=k) for p,m,k in opened],['path','mode','allowed'])
    table(logs/'timing.csv',samples,['operation','seconds','solutions'])
    targets=sorted(set([p for p,m,ok in opened if ok and not p.startswith('logs/') and Path(p).is_file()]+['run.py']))
    save(logs/'process.json',dict(start=stamp.isoformat(),command=[sys.executable,'-I','-B']+sys.argv,
        python=sys.version,system=platform.platform(),cpu=os.environ.get('PROCESSOR_IDENTIFIER'),numpy=np.__version__,
        threads_before=globals().get('before'),threads_after=globals().get('after'),seconds=wall,cpu_s=time.process_time()-cpu,
        peak_working_set=psutil.Process().memory_info().peak_wset,files={p:sha(p) for p in targets},
        status=status,blocked=sum(not x[2] for x in opened),access_sha=sha(logs/'access.csv'),timing_sha=sha(logs/'timing.csv')))
    print(logs.relative_to(base).as_posix(),flush=True)
