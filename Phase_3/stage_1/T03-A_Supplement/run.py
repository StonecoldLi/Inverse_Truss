"""Execute MAPDL or reconcile the immutable job; Python -I -B in this directory."""
from pathlib import Path
import os,sys,time,datetime,csv,json,hashlib,platform,traceback,subprocess,ctypes,contextlib
for k in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):os.environ[k]='1'
D=Path(__file__).resolve().parent
ROOT=D.parents[2]; T=D.parent/'T03-A'; KR=D.parent/'T03-A_Review_KR'
DECK=D.parent/'T02-A/ansys/deck.py'
MAPDL=Path(os.environ.get('AWP_ROOT212',r'D:\Program Files\ANSYS Inc\v212'))/'ansys/bin/winx64/ANSYS212.exe'
EXE='6f208342cf6f183767c292fae5e1e9c0254d0ee333e7517b139620b3d8b399ad'
DESIGN={'27':('dev_C1_S2_01','658','web',(62,75),(31,0)),
        '40':('dev_C2_S3_02','853','lower_chord',(78,43),(56,16)),
        '54':('dev_F1_S5_02','668','upper_chord',(12,14),(5,47))}
LOADS=['C06','W+X']
NOM='xyz_m connectivity node_ids member_ids member_role fixed free area_m2 E_Pa density_kg_m3 length_m ball_mass_kg other_mass_kg force pick'.split()
JOB=D/'ansys/job'
mode=sys.argv[1]
def need(ok,msg):
    if not ok:raise ValueError(str(msg))
need(Path.cwd()==D and sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize,'use python -I -B run.py in T03-A_Supplement')
need(mode in ('solve','compare','verify'),'mode')
sys.path.insert(0,str(D))
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def digest(p):
    a=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):a.update(block)
    return a.hexdigest()
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(p):return json.loads(Path(p).read_bytes())
def emit(name,rows,fields=None):
    p=D/name
    import io
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
    output(p,s.getvalue().encode('utf-8-sig'))
def dump(name,x):
    output(D/name,json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.tolist()).encode('utf8'))
def output(p,raw):
    if mode=='verify' or p.exists():need(p.read_bytes()==raw,'different '+p.name)
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as fp:fp.write(raw)
def rawfile(g):return T/'registry'/(g+'.npz')
events=[];opened=set()
sources={DECK,KR/'data_sources.md',T/'manifest.csv',*[rawfile(g) for g in DESIGN]}
if mode!='solve':
    sources.update(T/k for k in ['split.csv','layout.csv','private/selected.csv','private/cases.csv','checks/offline_only.csv',
             'evaluation/cases.csv','results.csv','revision/response.md','checks/validation.json','nn/trained.json'])
    sources.update({KR/'source_coverage.csv',KR/'decision.md'})
    for g in DESIGN:
        for sub in ('private/raw/visible','replay'):sources.add(T/sub/(g+'.npz'))
def guard(ev,args):
    if ev not in ('open','os.listdir','os.scandir','os.mkdir') or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    write=ev=='os.mkdir' or ev=='open' and bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC))
    ok=(p.is_relative_to(D) and not p.is_relative_to(D/'independent') and (not write or mode!='verify')) or (not write and p in sources)
    events.append(dict(time=now(),event=ev,path=p.relative_to(ROOT).as_posix(),write=int(write),allowed=int(ok)))
    if not ok:raise PermissionError(p)
    if ev=='open' and not write and not p.is_relative_to(D):opened.add(p)
sys.addaudithook(guard)
t0=time.perf_counter()
log=dict(stage=mode,started=now(),command=[sys.executable,'-I','-B',*sys.argv],cpu=platform.processor(),python=sys.version,ok=False)
def check_input(p):
    if p.is_relative_to(T):need(digest(p)==pins[p.relative_to(T).as_posix()],str(p))
def design():
    lines=[];actions=[];models={}
    for g,(tag,member,role,main,fixed) in DESIGN.items():
        check_input(rawfile(g))
        with np.load(rawfile(g),allow_pickle=False) as z:x={k:z[k] for k in NOM}
        need(np.all(x['ball_mass_kg']+x['other_mass_kg']==7.),'node mass')
        need(np.array_equal(np.sort(np.r_[x['fixed'],x['free']]),np.arange(x['xyz_m'].size)),'dofs')
        i=x['member_ids'].tolist().index(member)
        need(x['member_role'][i]==role and x['force'].shape==(2,len(x['node_ids']),3),'identity')
        models[g]=x
        for j,d in enumerate([0.,.10,.25]):
            E=x['E_Pa'].copy();E[i]*=1.-d
            m=dict(xyz=x['xyz_m'],edges=x['connectivity'],node_ids=x['node_ids'],member_ids=x['member_ids'],
                  mode='M' if d else 'H',member=member if d else '',E=E,A=x['area_m2'],rho=x['density_kg_m3'],
                  fixed=x['fixed'],free=x['free'])
            stage=g+str(j)
            lines+=['FINISH','/CLEAR,NOSTART']+deck._model(m,stage)
            for ll,label in enumerate(LOADS):
                step=f'{len(actions)+1:02d}'
                f=x['force'][ll].ravel()
                identity='T03A_'+g+'_'+step+'_'+m['mode']+(m['member'] or '0')+'_'+str(round(d*100))+'_'+label.replace('+','P')
                lines+=deck._static(m,step,[f],False,identity)
                info=dict(step=step,stage=stage,g=g,tag=tag,mode=m['mode'],member=m['member'],role=role if d else '',d=d,load=label,identity=identity)
                actions.append((info,m,f))
    lines+=['/EXIT,NOSAVE','']
    need(len(actions)==18 and all(len(z)<128 and z.isascii() for z in lines),'APDL length')
    return models,actions,'\n'.join(lines).encode('ascii')

@contextlib.contextmanager
def shortpath():
    need(JOB.resolve()==JOB and JOB.is_dir() and JOB.is_relative_to(D),'scope')
    # Same short-path procedure as T02-A. Release only our own temporary mapping.
    kernel=ctypes.windll.kernel32
    def query(letter):
        buf=ctypes.create_unicode_buffer(32768)
        return buf.value if kernel.QueryDosDeviceW(letter,buf,len(buf)) else ''
    letter=next(chr(v)+':' for v in range(90,69,-1) if not query(chr(v)+':'))
    def subst(arg):
        subprocess.run([str(Path(os.environ['SystemRoot'])/'System32/subst.exe'),letter,arg],check=True,
                      capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    subst(str(JOB.parent));target=query(letter)
    try:
        cwd=Path(letter+'/job')
        need(target and cwd.samefile(JOB),'short path')
        yield cwd,target
    finally:
        need(query(letter)==target and cwd.samefile(JOB),'changed mapping')
        subst('/D');need(not query(letter),'mapping not released')

def inventory():
    return {p.name:[p.stat().st_size,digest(p)] for p in sorted(JOB.iterdir()) if p.is_file()}
def solve(actions,data):
    need(not JOB.exists() and digest(MAPDL)==EXE,'existing job or executable changed')
    JOB.mkdir(parents=True)
    emit('ansys/steps.csv',[q for q,m,f in actions])
    output(JOB/'input.dat',data)
    cmd=[str(MAPDL),'-b','-smp','-np','1','-j','t03a','-i','input.dat','-o','solve.out']
    rec=dict(executable=EXE,command=cmd,protocol=digest(D/'protocol.md'),inputs={g:digest(rawfile(g)) for g in DESIGN},
             apdl=digest(JOB/'input.dat'),generator=digest(DECK),steps=digest(D/'ansys/steps.csv'))
    with shortpath() as (cwd,target),(JOB/'launcher.log').open('xb') as fp:
        rec.update(directory=str(cwd),mapping=target,started=now())
        tic=time.perf_counter()
        p=subprocess.run(cmd,cwd=str(cwd),env=dict(os.environ,TEMP=str(cwd),TMP=str(cwd),ANSYS_LOCK='ON'),
                         stdout=fp,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,timeout=600)
        rec.update(code=p.returncode,seconds=time.perf_counter()-tic,ended=now())
    rec.update(released=True,raw=inventory());dump('ansys/receipt.json',rec)
    need(p.returncode==0,'solver exit '+str(p.returncode))
    return dict(code=p.returncode,steps=len(actions),seconds=rec['seconds'],receipt=digest(D/'ansys/receipt.json'))
def pools():
    np.eye(2)@np.eye(2)
    v=threadpoolctl.threadpool_info()
    need(v and all(t['num_threads']==1 for t in v),'numeric thread count')
    return v
try:
    import numpy as np,scipy,scipy.sparse.linalg,threadpoolctl,psutil
    need(digest(DECK)=='0813bae93bd0b19650c8b4e6a6176384339b60045dc05a85ff0b3fce252141f9','APDL template')
    import types
    deck=types.ModuleType('deck')
    exec(compile(DECK.read_bytes(),str(DECK),'exec'),deck.__dict__)
    need(digest(T/'manifest.csv')=='b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7','T03-A.1.1')
    pins={r['file']:r['sha256'] for r in read(T/'manifest.csv')}
    log.update(numpy=np.__version__,scipy=scipy.__version__,before=pools(),source=digest(D/'run.py'),protocol=digest(D/'protocol.md'),basis=digest(KR/'data_sources.md'))
    models,actions,data=design()
    if mode=='solve':log['result']=solve(actions,data)
    else:
        import compare
        log['compare']=digest(D/'compare.py')
        for p in sources:
            if p!=T/'manifest.csv':check_input(p)
        log['result']=compare.reconcile(sys.modules[__name__],models,actions,data)
    log.update(ok=True,after=pools())
except BaseException:
    log['error']=traceback.format_exc()
    raise
finally:
    log.update(seconds=time.perf_counter()-t0,finished=now(),events=len(events),blocked=sum(1-r['allowed'] for r in events))
    if 'psutil' in globals():log['peak_bytes']=psutil.Process().memory_info().peak_wset
    print(mode,log['ok'],log['seconds'],log['events'],log['blocked'],log.get('result'))
    if mode!='verify':
        stamp=datetime.datetime.now().strftime('%H%M%S_%f')
        emit('logs/'+mode+'_'+stamp+'.csv',list(events))
        dump('logs/'+mode+'_'+stamp+'.json',log)
