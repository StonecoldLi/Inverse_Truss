"""T04-A follow-up. Run with -I -B. Historic packages are immutable."""
import os,sys,csv,io,hashlib,json,traceback,time,datetime as dt,platform,re
from pathlib import Path
if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode):raise RuntimeError('use -I -B')
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd,scipy,psutil
from threadpoolctl import threadpool_info
D=Path(__file__).resolve().parent;T=D.parent;S=T.parent;P=S.parent;V=T/'revision';K=S/'T04-A_Review_KR'
os.chdir(D)
job=sys.argv[1];assert job in ('bind','candidate','score','transfer','index','verify')
log=D/'logs';log.mkdir(exist_ok=True)
t0=time.perf_counter()
dest=log/(job+dt.datetime.now().strftime('_%Y%m%d_%H%M%S_%f'))
def now():return dt.datetime.now().astimezone().isoformat(timespec='milliseconds')
def threads():return [[k['prefix'],k['num_threads'],k['version']] for k in threadpool_info()]
def sha(f):
    v=hashlib.sha256()
    with open(f,'rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):v.update(b)
    return v.hexdigest()
def jsonof(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def rel(f):return f.relative_to(P).as_posix()
def emit(p,b):
    assert p.parent==D
    if p.exists():assert p.read_bytes()==b,('would change',p)
    else:
        with p.open('xb') as f:f.write(b)
    info['outputs'][p.name]=sha(p)
def save(p,o):emit(D/p,json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False).encode())
def table(p,x,cols=None):
    z=x if isinstance(x,pd.DataFrame) else pd.DataFrame(x,columns=cols)
    emit(D/(p+'.csv'),z.to_csv(index=False,line_terminator='\n').encode('utf-8-sig'))
def get(p):return pd.read_csv(p,keep_default_na=False,float_precision='round_trip',low_memory=False,dtype={k:str for k in ('member','member2','first','top','g','role')})
def code(path):
    g={'__file__':str(path),'__name__':'supplement'}
    exec(compile(path.read_bytes(),str(path),'exec'),g)
    return g
info=dict(job=job,start=now(),version=sys.version,cpu=platform.processor(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
          command=[sys.executable,'-I','-B','K4a_supplement/run.py',job],threads_initial=threads(),outputs={},ok=False)
todo=P/'astra_phase3_stage1_todo_v1.0_20261221.md'
a=T/'manifest.csv';b=V/'index.csv'
source={a:'ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf',
        b:'170d5d6528889dc01beb97a32295b04565325e436ca98361e4c5dfb9d6f02f09'}
keys=['decision.md','evidence.md','conditions.md','checks.txt','checklist.patch','checklist_v1.11.txt']
allow=set(source)
events=[]
def guard(name,args):
    if name!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    w=bool(args[2]&(os.O_TRUNC|os.O_APPEND|os.O_WRONLY|os.O_CREAT|os.O_RDWR))
    if P.parent not in p.parents and not w:return
    ok=p.parent==log
    if w:ok=ok or (p.parent==D and job!='verify' and bool(args[2]&os.O_EXCL))
    else:ok=ok or p in allow or (D in p.parents and (job!='candidate' or p.name in ['run.py','candidate.py','location.py','plan.md','binding.json','submitted.json','proposals.csv','point_checks.csv']))
    events.append((now(),rel(p) if P in p.parents else str(p),int(w),int(ok)))
    if not ok:raise PermissionError(str(p))
def gate():
    full=job in ('bind','verify')
    for p,h in source.items():assert sha(p)==h
    m,n=rows(a),rows(b)
    assert len(m)==572 and len(n)==149
    pins={T/r['file']:r['sha256'] for r in m+n}
    assert len(pins)==721 and all(T in p.resolve().parents for p in pins)
    sub={T/'config.json',T/'layout.csv',T/'split.csv',V/'interface/gate.py',T/'core.py'}|{T/f'cache/{g}.npz' for g in range(25,55)}
    allow.update(set(pins) if job!='candidate' else sub)
    assert sha(T/'config.json')==pins[T/'config.json']
    cfg=jsonof(T/'config.json')
    for k,v in cfg['inputs'].items():
        p=P/k
        if full or (job=='candidate' and (p.suffix=='.npz' or p.name=='layout.csv')) or (job=='score' and p.name=='split.csv'):
            allow.add(p);pins[p]=v
    if full:
        old=jsonof(T/'modal/logs/20261222_193354_951974/receipt.json')['inputs']
        for f in ['states.csv','modes.csv']:
            p=S/'T02-A/modal'/f;allow.add(p);pins[p]=old['T02-A/modal/'+f]
    if job in ['bind','score','verify']:allow.update(K/k for k in keys)
    for p in sorted(allow&pins.keys()):assert sha(p)==pins[p],p
    info['checked_files']=len(allow&pins.keys())
    if full:
        assert len(pins)==804
        for r in m+n:assert (T/r['file']).stat().st_size==int(r['bytes'])
    if job=='bind':
        allow.add(todo)
        h=sha(todo)
        assert h=='ea1b14fe6552e48334b8eaa6f96fb6ad388547ab55e57ef4f7d305c6cfcd6caf'
        assert sha(K/'checklist_v1.11.txt')==jsonof(V/'baseline.json')['checklist']==jsonof(T/'checklist_change.json')['after']
        emit(D/'checklist_v1.12.txt',todo.read_bytes())
        save('binding.json',dict(inputs={rel(p):sha(p) for p in source},kr={k:sha(K/k) for k in keys},v112=h,plan=sha(D/'plan.md')))
    binding=jsonof(D/'binding.json')
    assert binding['plan']==sha(D/'plan.md') and binding['inputs']=={rel(p):sha(p) for p in source}
    if job in ('bind','verify','score'):
        for k,h in binding['kr'].items():assert sha(K/k)==h
        assert sha(D/'checklist_v1.12.txt')==binding['v112']
    info['binding']=sha(D/'binding.json')
def inventory():
    for name in ('bind','candidate','score','transfer'):
        records=[jsonof(f) for f in log.glob(name+'_*.json')]
        assert any(x['ok'] and x['blocked']==0 and x['binding']==sha(D/'binding.json') and
                   all(sha(D/f)==h for f,h in x['outputs'].items()) and
                   (name=='bind' or x['scripts'][name+'.py']==sha(D/(name+'.py'))) for x in records),name
    for name in ('strain/failures','intervals/discrepancies','intervals/mass_fine_failures','trigger/failures'):
        assert not rows(D/(name+'.csv')),name
    for name,count in [('trigger/summary',408),('trigger/paired',948),('strain/scored',2400),('strain/paired',53),
                       ('intervals/summary',258),('intervals/mass',18000),('intervals/changed_keys',743),
                       ('kr_lines',127),('point_checks',360),('candidate_decisions',1200),('nomination',103),
                       ('transfer_summary',252),('transfer_pairs',168),('transfer_strata',294)]:
        assert len(rows(D/(name+'.csv')))==count,name
    if job=='index':
        assert all((D/f/'README.md').exists() for f in ('strain','intervals','trigger'))
        assert (D/'README.md').exists()
        paths=sorted(f for f in D.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f not in (D/'files.csv',D/'receipt.json')
                     and not (f.parent==log and f.name.startswith(('verify_','index_'))))
        table('files',[dict(file=f.relative_to(D).as_posix(),size=f.stat().st_size,sha256=sha(f)) for f in paths])
        save('receipt.json',dict(files=len(paths),sha256=sha(D/'files.csv'),binding=sha(D/'binding.json')))
    r=jsonof(D/'receipt.json')
    assert r['sha256']==sha(D/'files.csv') and r['binding']==sha(D/'binding.json')
    manifest=rows(D/'files.csv');assert len(manifest)==r['files']==len({v['file'] for v in manifest})
    for v in manifest:
        p=D/v['file']
        assert D in p.resolve().parents and p.stat().st_size==int(v['size']) and sha(p)==v['sha256'],p
    for p in log.glob('*.json'):
        j=jsonof(p);assert sha(p.with_suffix('.csv'))==j['access']
    return r
sys.addaudithook(guard)
try:
    gate()
    if job=='bind':res=dict(verified=info['checked_files'],KR=len(keys))
    elif job in ('index','verify'):res=inventory()
    else:
        path=D/(job+'.py');exec(compile(path.read_bytes(),str(path),'exec'),globals())
        res=main()
    info['threads_final']=threads()
    assert all(t[1]==1 for t in info['threads_final']+info['threads_initial'])
    info.update(ok=True,result=res)
    print(dest.name,res)
except BaseException:
    info['error']=traceback.format_exc();raise
finally:
    info.update(end=now(),seconds=time.perf_counter()-t0,peak_bytes=psutil.Process().memory_info().peak_wset,
                scripts={p.name:sha(p) for p in D.glob('*.py') if job!='candidate' or p.name in ('run.py','location.py','candidate.py')})
    snap=events.copy()
    with dest.with_suffix('.csv').open('x',encoding='utf-8-sig',newline='') as ff:
        w=csv.writer(ff);w.writerow(['time','path','write','allowed']);w.writerows(snap)
    info.update(events=len(snap),blocked=sum(1-e[-1] for e in snap),access=sha(dest.with_suffix('.csv')))
    with dest.with_suffix('.json').open('x',encoding='utf8') as ff:json.dump(info,ff,indent=2,ensure_ascii=False)
