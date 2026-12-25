"""Reproduce only the controlled specimens. Start in this folder with python -I -B run.py <mode>."""
import os,sys,json,csv,io,hashlib,datetime,time,itertools,math,re,traceback,contextlib,ctypes,subprocess
from collections import Counter,defaultdict
from pathlib import Path
for name in 'OPENBLAS_NUM_THREADS MKL_NUM_THREADS OMP_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS'.split():os.environ[name]='1'
import numpy as np,psutil,threadpoolctl
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode and len(sys.argv)==2
R=Path(__file__).resolve().parent
P=R.parent
V=P/'revision'
ROOT=P.parents[2]
assert R==ROOT/'Phase_3/stage_1/T05a/local_check'
mode=sys.argv[1]
assert mode in 'prepare pilot batch verify solve compare design joint audit interior extended validation midpoint bands balance scan limitbatch limitverify seal check'.split()
stamp=datetime.datetime.now().astimezone()
start=time.perf_counter()
log=R/'logs'/stamp.strftime(mode+'_%Y%m%d_%H%M%S_%f')
log.mkdir(parents=True,exist_ok=False)
X=ROOT/'Phase_2/stage_2/02/learning/dev/dev_C2_S1_01/main_x.npz'
allowed={X:'10eb368495506fc7a0c6e66af58a9dd54d2bf4bb950825f7f77c16c0036ea26f',
 P/'manifest.csv':'20140c5174d394bf1f7b345062522ad479420a953db9edd716b63dd52b2b5e94',
 V/'manifest.csv':'265e8cb7b44fd9a69a6e1b995cf1c222de6d432963e2de092681eb108f244c7b',
 P.parent/'T05a_Review_KR/decision.md':'1614872a0b5f483449cf842643309dcd3a766d63636f22e8bfc1443b13817949',
 P.parent/'T05a_Review_KR/evidence.md':'71bacc283060b46cfa17d713b48e3775933405738bc047ed5e35d9e345b47539',
 P.parents[1]/'astra_phase3_stage1_todo_v1.0_20261221.md':'4468e10de86d5303a00e7937fe398f6194a1406972ebb14d068b5f73d661d51f'}
events=[]
def guard(e,a):
    if e!='open' or not isinstance(a[0],(bytes,str,os.PathLike)):return
    f=Path(os.path.abspath(os.fsdecode(a[0])))
    if not f.is_relative_to(ROOT):return
    write=bool(a[2]&(os.O_RDWR|os.O_WRONLY|os.O_TRUNC|os.O_APPEND|os.O_CREAT))
    ok=(f.is_relative_to(R) and (not write or mode!='check' or f.is_relative_to(log))) or (not write and f in allowed)
    events.append(dict(path=f.relative_to(ROOT).as_posix(),mode='w' if write else 'r',allowed=int(ok)))
    if not ok:raise PermissionError(f)
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,b):
    if isinstance(p,str):p=R/p
    assert p.is_relative_to(R) and p.resolve()==p
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
def table(p,a,header=None):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=header or list(a[0]))
    w.writeheader();w.writerows(a)
    save(p,buf.getvalue().encode())
def dump(p,a):save(p,(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def rows(p):
    if isinstance(p,str):p=R/p
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def take(p):
    assert p.resolve()==p and sha(p)==allowed[p],p
    info['inputs'][p.relative_to(ROOT).as_posix()]=allowed[p]
    return p
def source(p):
    if not p.is_relative_to(R):take(p)
    info['code'][p.name]=sha(p)
    exec(compile(p.read_bytes(),str(p),'exec'),globals())
def threads():
    a=threadpoolctl.threadpool_info()
    assert a and all(v['num_threads']==1 for v in a)
    return a
info=dict(at=stamp.isoformat(),inputs={},code={},command=[sys.executable,'-I','-B',*sys.argv],threads=threads(),numpy=np.__version__,python=sys.version)
try:
    info['code']={k:sha(R/k) for k in ['run.py','config.json','plan.md']}
    if mode in ['seal','check']:
        files=[dict(path=p.relative_to(R).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(R.rglob('*')) if p.is_file() and p!=R/'manifest.csv' and 'logs' not in p.relative_to(R).parts]
        table('manifest.csv',files)
        print(len(files),sha(R/'manifest.csv'))
    else:
        for p in list(allowed):
            if p!=X:take(p)
        for root,names in [(P,'beam.py config.json source/members.csv source/specimens.csv measurement.csv'),
           (V,'section_states.csv alignment.csv mechanism_pairs.csv across_amplitudes.csv joint_summary.csv mapdl_channel_margins.csv force_tolerance.csv')]:
            hashes={v['path']:v['sha256'] for v in rows(root/'manifest.csv')}
            for n in names.split():allowed[root/n]=hashes[n]
        cfg=json.loads((R/'config.json').read_bytes())
        loads=cfg['loads']
        specs={int(q['member']):q for q in rows(take(P/'source/specimens.csv'))}
        assert list(specs)==cfg['members']
        if mode!='prepare':
            env={int(v['member']):v for v in rows('split.csv')}
            assert list(env)==list(specs)
        if mode in ('solve','interior','midpoint'):source(P/'beam.py')
        if mode in ('compare','design','joint','extended','audit','validation','bands','balance','scan'):source(R/'common.py')
        if mode=='scan':source(R/'balance.py')
        if mode in ('bands','validation','audit'):source(R/'joint.py')
        script='native' if mode in ('pilot','batch','verify','limitbatch','limitverify') else {'interior':'solve','midpoint':'solve','extended':'joint'}.get(mode,mode)
        source(R/(script+'.py'))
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
