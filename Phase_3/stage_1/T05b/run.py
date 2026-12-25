"""Use python -I -B run.py MODE. Access and result integrity checks are active in every stage."""
import sys,os,csv,io,datetime,json,time,math,traceback,hashlib,itertools
from collections import defaultdict,Counter
from pathlib import Path
from statistics import NormalDist
for name in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS NUMEXPR_NUM_THREADS'.split():os.environ[name]='1'
import numpy as np,threadpoolctl,psutil
from scipy.special import logsumexp,expit
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
R=Path(__file__).resolve().parent
S=R.parent;ROOT=S.parents[1]
assert R==ROOT/'Phase_3/stage_1/T05b'
X=ROOT/'Phase_2/stage_2/02/learning/dev/dev_C2_S1_01/main_x.npz'
mode=sys.argv[1]
assert mode in 'prepare node bounds issue infer third grade audit seal check'.split()
start=time.perf_counter()
now=datetime.datetime.now().astimezone()
LOG=R/'logs'/now.strftime(mode+'_%Y%m%d_%H%M%S_%f')
LOG.mkdir(parents=True,exist_ok=False)
outside=set();events=[]
restrict=dict(node='graph.npz node_obs.npz profiles.npz',bounds='graph.npz profiles.npz candidates.csv node_commit.json',
 infer='graph.npz candidates.csv node_commit.json meter_commit.json issued.csv intervals.npz candidates_detail.npz bounds.csv'
 )
def guard(e,a):
    if e!='open' or not isinstance(a[0],(bytes,str,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(ROOT):return
    write=bool(a[2]&(os.O_RDWR|os.O_WRONLY|os.O_APPEND|os.O_TRUNC|os.O_CREAT))
    ok=(p.is_relative_to(R) and (not write or mode!='check' or p.is_relative_to(LOG))) or (not write and p in outside)
    if not write and mode in restrict:
        ok=ok and (p.name in restrict[mode].split() or p.name in ['config.json','plan.md','run.py',mode+'.py'] or p in outputs)
    events.append(dict(path=p.relative_to(ROOT).as_posix(),mode='w' if write else 'r',allowed=int(ok)))
    if not ok:raise PermissionError(p)
outputs=set()
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def threads():
    t=threadpoolctl.threadpool_info()
    assert t and all(q['num_threads']==1 for q in t)
    return t
info=dict(at=now.isoformat(),mode=mode,command=[sys.executable,'-I','-B',*sys.argv],inputs={},code={},python=sys.version,cpu=os.environ['PROCESSOR_IDENTIFIER'],numpy=np.__version__,scipy=sys.modules['scipy'].__version__,threads=threads())
def take(p):
    assert p.resolve()==p
    if not p.is_relative_to(R):
        assert p in registry and mode in ['prepare','third','audit']
        outside.add(p)
        assert sha(p)==registry[p].lower(),p
    info['inputs'][p.relative_to(ROOT).as_posix()]=sha(p)
    return p
def save(name,b):
    p=R/name;assert p.is_relative_to(R) and p.resolve()==p
    outputs.add(p)
    if p.exists():assert p.read_bytes()==b,str(p)
    else:
        with p.open('xb')as f:f.write(b)
def table(name,data,fields=None):
    b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=fields or list(data[0]));w.writeheader();w.writerows(data)
    save(name,b.getvalue().encode())
def dump(name,d):save(name,(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def rows(name):
    with take(R/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def pack(name,**arrays):
    b=io.BytesIO();np.savez_compressed(b,**arrays);save(name,b.getvalue())
def load(name):
    with np.load(take(R/name),allow_pickle=False)as a:return dict(a)
def readj(name):return json.loads(take(R/name).read_bytes())
def pin(name,keys):
    dump(name,{k:sha(R/k)for k in keys})
def verify(name):
    for k,h in readj(name).items():
        if mode not in restrict or k in restrict[mode].split():assert sha(R/k)==h,k
def source(name):
    p=R/(name+'.py')
    info['code'][p.name]=sha(p)
    exec(compile(p.read_bytes(),str(p),'exec'),globals())
def ids(seq):return '|'.join(str(int(r))for r in seq)
def unpack(s):return [int(i)for i in s.split('|')if i]
def mechanism(d,r):return ('BM' if d else 'B') if r else ('M' if d else 'H')
def fail(case,stage,reason,detail='',layout='',method=''):
    return dict(id=case,layout=layout,method=method,stage=stage,reason=reason,detail=detail)
failkeys='id layout method stage reason detail'.split()
try:
    cfg=readj('config.json')
    for k in ['run.py','config.json','plan.md']:info['code'][k]=sha(R/k)
    assert sha(R/'plan.md')==cfg['plan'].lower()
    registry={S/k:h for k,h in cfg['inputs'].items()};registry[X]=cfg['main']
    ds=np.array(cfg['d']);rs=np.array(cfg['r'])
    if mode in ('seal','check'):
        files=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(R.iterdir()) if p.is_file() and p.name!='manifest.csv']
        table('manifest.csv',files);print(len(files),sha(R/'manifest.csv'))
    else:
        for sc in dict(prepare=['beam5'],third=['beam5'],issue=['meter'],grade=['score']).get(mode,[]):source(sc)
        source(mode)
        main()
    info['ok']=True
except BaseException:
    info.update(ok=False,error=traceback.format_exc());raise
finally:
    info.update(seconds=time.perf_counter()-start,peak_MiB=psutil.Process().memory_info().peak_wset/2**20,threads_end=threads(),blocked=sum(1-r['allowed']for r in events))
    table(LOG/'access.csv',events[:]);info['access_sha']=sha(LOG/'access.csv');dump(LOG/'session.json',info)
    print(LOG.name,round(info['seconds'],2),round(info['peak_MiB'],2))
