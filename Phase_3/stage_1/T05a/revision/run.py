from pathlib import Path
import os,sys,subprocess,ctypes,platform,math,hashlib,csv,json,time,contextlib,io,traceback,datetime
for v in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v]='1'
import numpy as np,psutil,threadpoolctl
R=Path(__file__).resolve().parent
assert R.name=='revision' and R.parent.name=='T05a' and sys.flags.isolated and sys.dont_write_bytecode and __debug__
P=R.parent
U=P.parent/'T05a_Review'
ROOT=R.parents[3]
S=P/'source/specimens.csv'
mode=sys.argv[1]
assert len(sys.argv)==2 and mode in ('commercial','audit','solve','analyse','explain','verify','seal','check')
D=R/'mapdl'
name=D.name
def now():return datetime.datetime.now().astimezone()
start=time.perf_counter()
runid=now().strftime('%Y%m%d_%H%M%S_%f')
log=R/'logs'/(mode+'_'+runid)
log.mkdir(parents=True,exist_ok=False)
events=[]
pins={P/'manifest.csv':'20140c5174d394bf1f7b345062522ad479420a953db9edd716b63dd52b2b5e94',
 U/'review.md':'1b1a95da088b1d0eab055672d251ee61c197544d2a0787963a1652a5d7a01aba',
 U/'independent_audit.py':'d30143e8bfc7c9191c53521b9a1f5d67d525a76b20704cd146af92f54cda8cdd',
 U/'audit_summary.json':'77f0a9fb7fa755e86f3dd6297104a179b1993cae7b2ef90952da5dd1edcb9820',
 U/'recomputed_main_table.csv':'cb99c43c481ff265bb7704bc506ce6958512023b62c947bde1f29e2c9d1a7595'}
allowed=set(pins)
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    write=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok=(p.is_relative_to(R) and (not write or p.is_relative_to(log) or (mode not in ('verify','check') and not p.is_relative_to(D) or mode=='commercial'))) or (not write and p in allowed)
    events.append([p.relative_to(ROOT).as_posix(),'w' if write else 'r',int(ok)])
    if not ok:raise PermissionError(p)
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,b):
    assert p.is_relative_to(R)
    if p.exists():assert p.read_bytes()==b,p
    else:
        if mode in ('verify','check') and not p.is_relative_to(log):raise FileNotFoundError(p)
        with p.open('xb') as f:f.write(b)
def dump(p,d):save(p,(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
def rows(p):return list(csv.DictReader(io.StringIO(p.read_text(encoding='utf-8-sig'))))
def table(p,data,header=None):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=header or list(data[0]))
    w.writeheader()
    w.writerows(data)
    save(p,f.getvalue().encode())
def pools():
    np.eye(2)@np.eye(2)
    a=threadpoolctl.threadpool_info()
    assert a and all(q['num_threads']==1 for q in a)
    return a

from collections import Counter,defaultdict
import itertools,re
def load_py(p):
    info['sources'][p.relative_to(ROOT).as_posix()]=sha(p)
    exec(compile(p.read_bytes(),str(p),'exec'),globals())
info=dict(ts=now().isoformat(),python=sys.version,argv=[sys.executable,'-I','-B']+sys.argv,
    cpu=platform.processor(),numpy=np.__version__,threads_start=pools(),sources={str(p.relative_to(ROOT).as_posix()):sha(p) for p in [R/'run.py',R/'plan.md']})
try:
    assert all(sha(p)==h for p,h in pins.items())
    old=rows(P/'manifest.csv')
    assert len(old)==len(set(x['path'] for x in old))==448
    for x in old:
        p=(P/x['path']).resolve()
        assert p.is_relative_to(P) and not p.is_relative_to(R)
        allowed.add(p)
        assert p.stat().st_size==int(x['bytes']) and sha(p)==x['sha256'],p
    info['sources'].update({p.relative_to(ROOT).as_posix():h for p,h in pins.items()})
    info['sources'][S.relative_to(ROOT).as_posix()]=sha(S)
    if mode in ('commercial','audit','solve','analyse','explain','verify'):
        load_py(R/'commercial.py')
        specs,deck=generate(rows(S))
        table(R/'mapdl_cases.csv',specs)
        if mode=='commercial':
            batch(deck)
        else:
            # Re-parse the archived native solver output in each downstream run.
            fields=extract(specs,deck)
            if mode!='audit':
                load_py(P/'beam.py')
                load_py(R/'shear.py')
                if mode in ('solve','verify'):solve_all()
                if mode in ('analyse','explain','verify'):
                    load_py(R/'analysis.py')
                    if mode!='explain':analyse()
                    if mode!='analyse':
                        load_py(R/'ambiguity.py')
                        additions()
                        load_py(R/'deliver.py')
                        deliver()
    else:
        parts=[]
        for p in sorted(R.rglob('*')):
            if p.is_file() and not p.is_relative_to(R/'logs') and p!=R/'manifest.csv':
                assert p.suffix!='.pyc' and p.resolve()==p
                parts.append(dict(path=p.relative_to(R).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
        table(R/'manifest.csv',parts)
        info['content_files']=len(parts)
        print(len(parts),'files',sha(R/'manifest.csv'))
    info['ok']=True
except BaseException:
    info.update(ok=False,error=traceback.format_exc())
    raise
finally:
    info.update(seconds=time.perf_counter()-start,peak=psutil.Process().memory_info().peak_wset,
        threads_end=pools(),blocked=sum(e[2]==0 for e in events))
    table(log/'access.csv',[dict(zip(['path','mode','allowed'],q)) for q in events[:]],['path','mode','allowed'])
    info['access_sha']=sha(log/'access.csv')
    dump(log/'session.json',info)
    print(log.name)
