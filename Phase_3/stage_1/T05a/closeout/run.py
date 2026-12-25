"""Use python -I -B run.py MODE in closeout/. Default replay reads native results without launching MAPDL."""
import os,sys,io,hashlib,json,csv,datetime,time,traceback,math,itertools,re,subprocess,contextlib,ctypes,platform
from pathlib import Path
from collections import defaultdict,Counter
from statistics import NormalDist
for k in 'MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS OMP_NUM_THREADS BLIS_NUM_THREADS'.split():os.environ[k]='1'
import numpy as np,psutil,threadpoolctl
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
mode=sys.argv[1]
assert mode in 'launch verify compare evaluate tests audit check seal'.split()
R=Path(__file__).resolve().parent;P=R.parent;L=P/'local_check';ROOT=P.parents[2];KR=P.parent/'T05a_Review_KR/v1.1'
assert R==ROOT/'Phase_3/stage_1/T05a/closeout' and len(sys.argv)==2
start=time.perf_counter()
stamp=datetime.datetime.now().astimezone()
log=R/'logs'/stamp.strftime(mode+'_%Y%m%d_%H%M%S_%f')
log.mkdir(parents=True,exist_ok=False)
allowed={P/'manifest.csv':'20140c5174d394bf1f7b345062522ad479420a953db9edd716b63dd52b2b5e94',
 L/'manifest.csv':'02e1f61f31cb5313918510d2a828433f6ee86e1f81cc1a6e79c10d2e85d4c96f',
 KR/'decision.md':'ac390fc8a1672311c16379db448ea2e795186df7283269476160d0c5d8912a1e',
 KR/'evidence.md':'d43f07d2d9643a6ab35659071d162dc70bc89907591744d042af11d1016cbab5',
 P.parents[1]/'astra_phase3_stage1_todo_v1.0_20261221.md':'4468e10de86d5303a00e7937fe398f6194a1406972ebb14d068b5f73d661d51f'}
events=[]
def guard(e,a):
    if e!='open' or not isinstance(a[0],(bytes,str,os.PathLike)):return
    f=Path(os.path.abspath(os.fsdecode(a[0])))
    if not f.is_relative_to(ROOT):return
    w=bool(a[2]&(os.O_RDWR|os.O_WRONLY|os.O_TRUNC|os.O_APPEND|os.O_CREAT))
    ok=(f.is_relative_to(R) and (not w or mode!='check' or f.is_relative_to(log))) or (not w and f in allowed)
    events.append(dict(path=f.relative_to(ROOT).as_posix(),mode='w' if w else 'r',allowed=int(ok)))
    if not ok:raise PermissionError(f)
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,b):
    if isinstance(p,str):p=R/p
    assert p.is_relative_to(R) and p.resolve()==p
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
def enc(q):return (json.dumps(q,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
def dump(p,q):save(p,enc(q))
def table(p,a,header=None):
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=header or list(a[0]))
    w.writeheader();w.writerows(a)
    save(p,b.getvalue().encode())
def take(p):
    assert p.resolve()==p and sha(p)==allowed[p],p
    info['inputs'][p.relative_to(ROOT).as_posix()]=allowed[p]
    return p
def rows(p):
    if isinstance(p,str):p=R/p
    if not p.is_relative_to(R):take(p)
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def source(n):
    p=R/n
    info['code'][n]=sha(p)
    exec(compile(p.read_bytes(),str(p),'exec'),globals())
def threads():
    a=threadpoolctl.threadpool_info()
    assert a and all(k['num_threads']==1 for k in a)
    return a
info=dict(at=stamp.isoformat(),command=[sys.executable,'-I','-B',*sys.argv],inputs={},code={},python=sys.version,os=platform.platform(),
    cpu=os.environ.get('PROCESSOR_IDENTIFIER'),threads=threads(),numpy=np.__version__,psutil=psutil.__version__,threadpoolctl=threadpoolctl.__version__)
try:
    info['code']={k:sha(R/k)for k in ['run.py','plan.md','config.json']}
    if mode in ('seal','check'):
        files=[dict(path=p.relative_to(R).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(R.rglob('*')) if p.is_file() and p!=R/'manifest.csv' and 'logs' not in p.relative_to(R).parts]
        table('manifest.csv',files)
        print(len(files),sha(R/'manifest.csv'))
    else:
        for p in list(allowed):take(p)
        cfg=json.loads((R/'config.json').read_bytes())
        for base,names in [(P,['source/specimens.csv']),(L,cfg['inputs'])]:
            keys={v['path']:v['sha256']for v in rows(base/'manifest.csv')}
            for n in names:allowed[base/n]=keys[n]
        env={int(v['member']):v for v in rows(L/'split.csv')}
        specs={int(v['member']):v for v in rows(P/'source/specimens.csv')}
        assert list(env)==list(specs)==cfg['members']
        script={'launch':'native','verify':'native'}.get(mode,mode)
        if mode=='audit':
            allowed[L/'logs/batch_20261223_180641_759375/session.json']='4d68d760526794eb2f11da7dc0e0a626e81d1c403170baa17558ed8adcb489d8'
            allowed[L/'logs/limitbatch_20261223_183056_928137/session.json']='b8e993c2d63007ae88b813d57340c5b68953d20d2832dff41816259d800bb5e4'
            for n in ['run.py','plan.md','config.json']:
                allowed[L/n]=next(v['sha256']for v in rows(L/'manifest.csv')if v['path']==n)
        if mode=='tests':source('reader.py')
        source(script+'.py')
        main()
    info['ok']=True
except BaseException:
    info.update(ok=False,error=traceback.format_exc());raise
finally:
    info.update(seconds=time.perf_counter()-start,peak_MiB=psutil.Process().memory_info().peak_wset/2**20,threads_end=threads(),blocked=sum(1-r['allowed'] for r in events))
    table(log/'access.csv',events[:])
    info['access_sha']=sha(log/'access.csv')
    dump(log/'session.json',info)
    print(log.name,round(info['seconds'],2),round(info['peak_MiB'],2))
