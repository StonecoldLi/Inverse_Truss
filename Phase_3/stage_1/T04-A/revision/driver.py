"""Audited revision commands. Never replace an existing result. Launch with -I -B."""
from pathlib import Path
import csv,sys,os,hashlib,json,time,datetime as dt,io,traceback,platform
if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode):raise SystemExit('use python -I -B')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np, pandas as pd, scipy, psutil
from threadpoolctl import threadpool_info
D=Path(__file__).resolve().parent
T=D.parent;S=T.parent;R=S/'T04-A_Review';P=S.parent
os.chdir(D)
job=sys.argv[1]
assert job in ('baseline','fit','score','actions','report','check','index','verify')
def now():return dt.datetime.now().astimezone().isoformat(timespec='milliseconds')
start=time.perf_counter()
logs=D/'audit'; logs.mkdir(exist_ok=True)
run=logs/(job+'_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
log=[];review=['review.md','recomputed_main_table.csv','audit_block2_thresholds_support_counterexamples.json','independent_audit.py','audit_block1_layout_curves_fe.json','audit_block3_budget_active_sensing.json','audit_logs_history_timing.json','audit_meta.json','review_access_independent.csv']
todo=P/'astra_phase3_stage1_todo_v1.0_20261221.md'
original='ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf'
outreport=T/'README_v1.1.md'
allowed={T/'manifest.csv',T/'handoff.json',T/'config.json'}
def guard(kind,args):
    if kind!='open' or not isinstance(args[0],(str,bytes)):return
    path=Path(os.path.abspath(os.fsdecode(args[0])))
    w=bool(args[2]&(os.O_TRUNC|os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_APPEND))
    if not w and P.parent not in path.parents:return
    if w:ok=logs in path.parents or (job=='report' and path==outreport) or (job in ['index','baseline','fit','score','report','actions'] and (path.parent==D or path.parent==D/'tables'))
    else:ok=path in allowed or (D in path.parents and (job!='fit' or path in (D/'driver.py',D/'plan.md',D/'project.py',D/'tables/proposals.csv',D/'tables/submitted.json') or logs in path.parents))
    log.append([now(),path.relative_to(P).as_posix() if P in path.parents else str(path),int(w),int(ok)])
    if not ok:raise PermissionError(path)
def dig(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def obj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with open(p,'r',newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,b):
    p=Path(p)
    if p.exists():assert p.read_bytes()==b,('new output differs',str(p))
    else:
        p.parent.mkdir(exist_ok=True)
        with p.open('xb') as f:f.write(b)
    receipt['outputs'][p.relative_to(T).as_posix()]=dig(p)
def dump(p,data):write(p,json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False).encode('utf8'))
def table(name,a):
    z=a if isinstance(a,pd.DataFrame) else pd.DataFrame(a)
    write(D/'tables'/(name+'.csv'),z.to_csv(index=False,line_terminator='\n').encode('utf-8-sig'))
def threads():return [{'name':i['prefix'],'n':i['num_threads'],'version':i['version']} for i in threadpool_info()]
def checked(p):
    h=dig(p)
    if p in pins:assert pins[p]==h,p
    receipt['inputs'][p.relative_to(P).as_posix()]=h
    return p
def execute(path,env):
    raw=checked(path).read_bytes()
    exec(compile(raw,str(path),'exec'),env)
def verify_source():
    assert dig(T/'manifest.csv')==original and len(pins)==572
    assert dig(T/'config.json')=='56ad5ac502b47c8d704b79fbb401857c1fa43724c9f60ea28306838a18b66158'
    allowed.update(P/p for p in obj(T/'config.json')['inputs'])
    allowed.update(S/'T02-A/modal'/f for f in ('states.csv','modes.csv'))
    old=sys.argv
    try:
        sys.argv=['handoff.py','verify']
        execute(T/'handoff.py',{'__file__':str(T/'handoff.py'),'__name__':'__main__'})
    finally:sys.argv=old;os.chdir(D)
    rec=obj(T/'checklist_change.json')
    raw=bytearray((T/'checklist_before.txt').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==rec['before']
    assert rec['lines']==[150,151,152,153]
    for loc,num in zip(rec['bytes'],rec['lines']):
        assert raw[:loc].count(b'\n')+1==num and raw[loc-1:loc+2]==b'[ ]'
        raw[loc]=ord('x')
    assert hashlib.sha256(raw).hexdigest()==rec['after']
    receipt['checklist_current']=dig(todo)
    receipt['checklist_matches_original_change']=receipt['checklist_current']==rec['after']
    return rec
def package():
    execute(D/'confirm.py',globals())
    receipt['aggregate_checks']=verify_tables()
    if job=='index':
        base=[f for f in D.rglob('*') if f.is_file() and logs not in f.parents and '__pycache__' not in f.parts and f not in (D/'index.csv',D/'release.json')]
        base.extend(f for f in logs.iterdir() if f.is_file() and not f.name.startswith(('index_','verify_')))
        assert all((D/k/'README.md').exists() for k in ('strain','interface','intervals')) and outreport.exists()
        files=sorted(base+[outreport])
        raw=io.StringIO()
        w=csv.writer(raw,lineterminator='\n');w.writerow(['file','bytes','sha256'])
        for f in files:w.writerow([f.relative_to(T).as_posix(),f.stat().st_size,dig(f)])
        write(D/'index.csv',raw.getvalue().encode('utf-8-sig'))
        dump(D/'release.json',dict(files=len(files),index=dig(D/'index.csv'),original=original,verified_by='driver.py verify'))
    m=obj(D/'release.json');items=rows(D/'index.csv')
    assert len(items)==len(set(i['file'] for i in items))==m['files'] and m['index']==dig(D/'index.csv') and m['original']==original
    for i in items:
        p=(T/i['file']).resolve()
        assert p==outreport or D in p.parents
        assert dig(p)==i['sha256'] and p.stat().st_size==int(i['bytes']),p
    return m
def dispatch():
    global pins
    assert dig(T/'manifest.csv')==original
    pins={T/r['file']:r['sha256'] for r in rows(T/'manifest.csv')}
    assert len(pins)==572
    if job=='fit':
        allowed.update([T/'core.py']+[T/f'cache/{g}.npz' for g in range(25,55)])
    else:allowed.update(set(pins)|{R/f for f in review}|{todo,outreport})
    checked(D/'driver.py');checked(D/'plan.md')
    if job in ('baseline','verify'):
        rec=verify_source()
        r={f:dig(R/f) for f in review}
        assert r['review.md']=='5d658af5883f19de4363d07fd0a9c5133e88175f0f29c737871433f89e81cf72'
        data=dict(manifest=original,review=r,plan=dig(D/'plan.md'),checklist=rec['after'])
        if job=='baseline':
            dump(D/'baseline.json',data)
            return dict(inputs=83,original=572,review=len(r),checklist_changes=len(rec['lines']))
        assert data==obj(D/'baseline.json')
    if job=='check':
        execute(D/'confirm.py',globals())
        return verify_tables()
    if job in ('index','verify'):return package()
    if job!='fit':
        b=obj(D/'baseline.json')
        assert dig(D/'plan.md')==b['plan'] and all(dig(R/f)==v for f,v in b['review'].items())
    execute(D/({'fit':'project','score':'compare','actions':'trigger','report':'errata'}[job]+'.py'),globals())
    return main()
receipt=dict(job=job,started=now(),command=[sys.executable,'-I','-B','revision/driver.py',job],ok=False,
    python=sys.version,cpu=platform.processor(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,threads_begin=threads(),inputs={},outputs={})
sys.addaudithook(guard)
try:
    result=dispatch()
    receipt['threads_end']=threads()
    assert all(t['n']==1 for t in receipt['threads_begin']+receipt['threads_end'])
    receipt.update(result=result,ok=True)
    print(result)
except BaseException:
    receipt['error']=traceback.format_exc();raise
finally:
    events=list(log)
    with run.with_suffix('.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['time','path','write','allowed']);w.writerows(events)
    receipt.update(ended=now(),seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset,
                   log_sha=dig(run.with_suffix('.csv')),events=len(events),blocked=sum(1-e[3] for e in events))
    with run.with_suffix('.json').open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2,ensure_ascii=False)
    print(run.stem,round(receipt['seconds'],2),'seconds')
