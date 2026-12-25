"""Restricted-local MAPDL batch operation. No data selection by result."""
from pathlib import Path
import os,sys,subprocess,ctypes,platform,math,hashlib,csv,json,time,contextlib,io,traceback,datetime
for v in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v]='1'
import numpy as np,psutil,threadpoolctl
R=Path(__file__).resolve().parent
assert R.name=='ansys' and R.parent.name=='T05a' and sys.flags.isolated and sys.dont_write_bytecode and __debug__
S=R.parent/'source/specimens.csv'
REF=R.parent/'pilot.csv'
ROOT=R.parents[3]
def now():return datetime.datetime.now().astimezone()
start=time.perf_counter()
runid=now().strftime('%Y%m%d_%H%M%S_%f')
mode=sys.argv[1]
assert mode in ('probe','trial','batch','compare','verify')
assert len(sys.argv)==(2 if mode=='probe' else 3)
name=mode if mode=='probe' else sys.argv[2]
assert name.isalnum() and name.isascii()
D=R/name
log=R/'logs'/(mode+'_'+runid)
log.mkdir(parents=True,exist_ok=False)
events=[]
allowed={S}
if mode in ('compare','verify'):allowed.add(REF)
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    write=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok=(p.is_relative_to(R) and (not write or p.is_relative_to(log) or mode!='verify')) or (not write and p in allowed)
    events.append([p.relative_to(ROOT).as_posix(),'w' if write else 'r',int(ok)])
    if not ok:raise PermissionError(p)
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,b):
    assert p.is_relative_to(R)
    if p.exists():assert p.read_bytes()==b,p
    else:
        if mode=='verify' and not p.is_relative_to(log):raise FileNotFoundError(p)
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
@contextlib.contextmanager
def shortpath():
    assert D.is_dir() and D.resolve()==D
    app=str(Path(os.environ['SystemRoot'])/'System32/subst.exe')
    def query(letter):
        buf=ctypes.create_unicode_buffer(32768)
        return buf.value if ctypes.windll.kernel32.QueryDosDeviceW(letter,buf,len(buf)) else ""
    drive=next(chr(n)+':' for n in range(90,69,-1) if not query(chr(n)+':'))
    def subst(p):
        subprocess.run([app,drive,p],check=True,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    subst(str(R))
    orig=query(drive)
    target=Path(drive+'/'+D.name)
    try:
        assert orig and target.samefile(D)
        info.update(short_path=str(target),short_target=orig)
        yield target
    finally:
        assert orig and orig==query(drive) and target.samefile(D)
        subst('/D')
        assert not query(drive)
        info['released']=True
def raw():
    return {p.name:[p.stat().st_size,sha(p)] for p in sorted(D.iterdir()) if p.is_file()}
def batch(deck):
    exe=Path(os.environ['AWP_ROOT212'])/'ansys/bin/winx64/ansys212.exe'
    assert sha(exe)=='6f208342cf6f183767c292fae5e1e9c0254d0ee333e7517b139620b3d8b399ad'
    cmd=[str(exe),'-b','-smp','-np','1','-j','tb05','-i','input.dat','-o','solve.out']
    D.mkdir(exist_ok=False)
    save(D/'input.dat',deck)
    info.update(command=cmd,exe_sha=sha(exe),started=now().isoformat())
    with shortpath() as cwd,(D/'launcher.txt').open('xb') as f:
        t=time.perf_counter()
        ret=subprocess.run(cmd,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,
            env=dict(os.environ,TMP=str(cwd),TEMP=str(cwd),ANSYS_LOCK='ON'),
            creationflags=subprocess.CREATE_NO_WINDOW,timeout=600)
        info.update(mapdl_seconds=time.perf_counter()-t,exit=ret.returncode)
    record=dict(operation=mode,folder=name,command=cmd,exe_sha=sha(exe),raw=raw(),exit=ret.returncode,
                input_hashes=info['sources'],start=info['started'],seconds=info['mapdl_seconds'])
    dump(R/(name+'_receipt.json'),record)
    print(name,'MAPDL',ret.returncode,info['mapdl_seconds'])
    assert ret.returncode==0
    s=(D/'solve.out').read_text(encoding='latin1')
    assert '2021 R2' in s and 'ANSYS RUN COMPLETED' in s and 'SINGLE PROCESS WITH SINGLE THREAD REQUESTED' in s
    assert '*** ERROR ***' not in s and '*** FATAL ***' not in s
    return s
info=dict(ts=now().isoformat(),python=sys.version,argv=[sys.executable,'-I','-B']+sys.argv,
    cpu=platform.processor(),numpy=np.__version__,threads_start=pools(),sources={p.name:sha(p) for p in [R/'operate.py',R/'plan.md']})
try:
    if mode=='probe':
        s=batch(b"/COM,T05a MAPDL license probe without model\n/PREP7\nFINISH\n/EXIT,NOSAVE\n")
    else:
        keys=[R/'deck.py',S]
        if mode in ('compare','verify'):keys+=[R/'post.py',REF]
        info['sources'].update({p.name:sha(p) for p in keys})
        exec(compile((R/'deck.py').read_bytes(),'deck.py','exec'))
        specs,deck=generate(rows(S)[0],mode=='trial')
        if mode in ('trial','batch'):
            table(R/(name+'_cases.csv'),specs)
            s=batch(deck)
        else:
            u=json.loads((R/(name+'_receipt.json')).read_bytes())
            assert u['operation']=='batch' and u['exit']==0 and u['raw']==raw()
            assert u['input_hashes'].items()<=info['sources'].items()
            assert deck==(D/'input.dat').read_bytes()
            table(R/(name+'_cases.csv'),specs)
            exec(compile((R/'post.py').read_bytes(),'post.py','exec'))
            compare(specs)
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
