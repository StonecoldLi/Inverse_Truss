"""Local read allowlists, first-write receipts and repeatable table output."""
import os, sys, io, csv, json, hashlib, time, datetime, traceback
from pathlib import Path
from collections import Counter
for name in ('MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import scipy, psutil, threadpoolctl
from scipy.special import logsumexp,expit
D=Path(__file__).resolve().parent
B=D.parents[1]
S=B.parent
A=S/'T03-A'
T=S/'T04-A'
conditions=['geo10','support','section','loadplus','loadminus','drift']
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__ and B.name=='T04-B'
def key(r):return (int(r['g']),int(r['row']),r['condition'])
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def source(f):
    with f.open(encoding='utf-8-sig',newline='') as h:yield from csv.DictReader(h)
def sha(f):
    digest=hashlib.sha256()
    with f.open('rb') as h:
        for part in iter(lambda:h.read(1024*1024),b''):digest.update(part)
    return digest.hexdigest()
def path(f):return f.relative_to(S).as_posix()
def write(f,data):
    if f.exists():
        if data!=f.read_bytes():raise ValueError('Protected artifact differs: '+str(f))
    else:
        with f.open('xb') as h:h.write(data)
def table(f,rows,fields=None):
    data=io.StringIO(newline='')
    h=csv.DictWriter(data,fieldnames=fields or list(rows[0]),lineterminator='\n')
    h.writeheader()
    h.writerows(rows)
    write(D/f,data.getvalue().encode('utf8'))
    return sha(D/f)
def save(f,data):
    write(D/f,(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf8'))
def protocol(fn,job):
    start=datetime.datetime.now().astimezone()
    t0=time.perf_counter()
    c0=time.process_time()
    opens=Counter()
    denials=[]
    allowed={B/'manifest.csv'}
    if job=='submit':
        allowed.update([B/'oof.csv',T/'manifest.csv',T/'config.json'])
        allowed.update(p/f'{g}.npz' for p in [T/'cache',A/'registry',A/'replay'] for g in range(25,55))
    else:allowed.add(B/'cases.csv')
    def audit(ev,args):
        if ev!='open' or isinstance(args[0],int):return
        f=Path(os.fsdecode(args[0])).resolve()
        if not f.is_relative_to(S.parents[1]):return
        rw='w' if args[2] & (os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT) else 'r'
        name=f.relative_to(S.parents[1]).as_posix()
        opens[(name,rw)]+=1
        if not f.is_relative_to(D) and (f not in allowed or rw=='w'):
            denials.append(name)
            raise PermissionError(name)
    sys.addaudithook(audit)
    record=dict(job=job,start=start.isoformat(),executable=sys.executable,argv=sys.argv,
                versions=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__),
                initial_threads=threadpoolctl.threadpool_info(),denials=denials,current_key=[])
    inputs={}
    try:
        assert sha(B/'manifest.csv')=='ff32ab5105fcecef46ac28d8ab1aa9e7d27865bb1658693d9a3556147b99cc8c'
        manifest={r['path']:r['sha256'] for r in source(B/'manifest.csv')}
        if job=='submit':
            assert sha(T/'manifest.csv')=='ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf'
            prec={r['file']:r['sha256'] for r in source(T/'manifest.csv')}
            assert sha(T/'config.json')==prec['config.json']
            legacy=read(T/'config.json')['inputs']
        for f in sorted(allowed):
            inputs[path(f)]=h=sha(f)
            if f.is_relative_to(A):assert legacy[f.relative_to(S.parent).as_posix()]==h
            if f.name=='manifest.csv':continue
            if f.is_relative_to(T):assert prec[f.relative_to(T).as_posix()]==h
            if f.is_relative_to(B):assert manifest[f.relative_to(B).as_posix()]==h
        for f in ('common.py','plan.md',job+'.py'):inputs[f]=sha(D/f)
        record['inputs']=inputs
        result=fn(record)
        record['final_threads']=threadpoolctl.threadpool_info()
        assert not denials and all(v['num_threads']==1 for v in record['initial_threads']+record['final_threads'])
        record['result']=result
        record['current_key']=[]
        print(result,flush=True)
    except BaseException:
        record['error']=traceback.format_exc()
        raise
    finally:
        record.update(opens=[dict(path=f,mode=m,n=n) for (f,m),n in opens.items()],
                      wall_s=time.perf_counter()-t0,cpu_s=time.process_time()-c0,
                      peak_bytes=psutil.Process().memory_info().peak_wset)
        (D/'logs').mkdir(exist_ok=True)
        save('logs/'+job+start.strftime('_%Y%m%d_%H%M%S_%f.json'),record)
