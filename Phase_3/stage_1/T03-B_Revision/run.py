"""Separate entry points for new experiments. Run from this directory, python -I -B run.py TASK [SEED]."""
from pathlib import Path
import sys,os,datetime,csv,hashlib,platform,time,json,traceback,io,importlib
for key in ('OPENBLAS','OMP','MKL','BLIS','NUMEXPR','VECLIB_MAXIMUM'):
    os.environ[key+'_NUM_THREADS']='1'
os.environ['MKL_DYNAMIC']='FALSE'
D=Path(__file__).resolve().parent
A=D.parent/'T03-A'; B=D.parent/'T03-B'; V=D.parent/'T03-B_Review'; R=D.parents[2]
todo=D.parents[1]/'astra_phase3_stage1_todo_v1.0_20261221.md'
assert Path.cwd()==D and sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
job=sys.argv[1]; args=sys.argv[2:]
tasks={'pre':'training','train':'training','learn':'learner','replay':'learner','single':'single','pair':'pairs',
       'bias':'nuisance','score':'score','verify_score':'score','interval':'intervals','review':'answer','third':'transfer',
       'stress':'stress','ceiling':'ceiling','cross':'external','check_cross':'external','verify':'archive','index':'archive',
       'report':'report','repeat':'stress','spot':'spot','check_report':'report','test':'tests','verify_pair':'pairs',
       'blindcheck':'blindcheck','source':'source'}
assert job in tasks
trainpath=job in ('pre','train','learn','replay','single','pair','bias','test','verify_pair')
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
started=time.perf_counter()
allow={A/'manifest.csv',B/'manifest.csv',V/'review.md',todo}
# Only these relative paths can be opened in historical folders. No discovery of data outside the whitelist.
for g in range(55):
    for folder in (('registry','replay','fit_delta','clean_delta','targets') if g<25 else ('registry','replay')):
        if folder in ('fit_delta','clean_delta','targets') and job not in ('pre','train','test','verify','source','index'):continue
        allow.add(A/f'{folder}/{g:02}.npz')
allow.update([A/'delta_pins.json',A/'split.csv',B/'split.csv',B/'requests.csv'])
if job in ('pre','train','verify','index','source'):allow.update([B/'selection/labels.csv',A/'exclude.csv'])
if job in ('pre','verify','index','source'):allow.update([B/'input_check/matched.csv',B/'checks.json'])
if job in ('pair','verify_pair'):allow.add(A/'advanced.py')
if not trainpath:
    allow.update(A/p for p in ['private/cases.csv','checks/offline_only.csv','exclude.csv','advanced.py'])
    allow.update(B/p for p in ['eval/cases.csv','eval/headline.csv','eval/results.csv','eval/thresholds.csv','eval/main.csv',
        'main.csv','results.csv','physical/base.csv','physical/11.csv','physical/29.csv','physical/47.csv',
        'physical/integrals.py','eval/graphs.csv','response_check.csv','eval/controls.csv','eval/paired_keys.csv',
        'release/selection.csv','third/check.py','eval/score.py','physical/network.py','proxy/evaluation/members.csv',
        'proxy/logs/technical.json','physical/diagnostics.csv','eval/frozen.json','handoff.py'])
    allow.update(B/f'physical/evidence/{g:02}.npy' for g in range(55))
    allow.update(V/p for p in ['audit_meta.json','audit_d_posterior_failures.json','audit_logs_history_timing.json','recomputed_main_table.csv','audit_pytorch_spotcheck.json','audit_comparisons_and_seeds.json'])
    if job=='third':allow.add(B/'third/summary.json')
    if job in ('cross','check_cross','verify','index'):allow.add(D.parent/'T03-A_Supplement'/'run.py')
events=[]
def audit(e,a):
    if e not in ('open','os.listdir','os.scandir','os.mkdir','os.remove','os.rename','os.rmdir') or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(R):return
    w=e in ('os.mkdir','os.remove','os.rename','os.rmdir') or (e=='open' and bool(a[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
    inside=p.is_relative_to(D)
    ok=inside or (not w and p in allow)
    if inside and p!=D:
        part=p.relative_to(D).parts[0]
        if trainpath and part in ('evaluation','sensitivity','posterior','transfer','cross','review','checks','exploration','report.html','results.csv','README.md'):ok=False
        if job in ('verify','replay','verify_score','verify_pair','check_report','check_cross') and w and part!='receipts':ok=False
    if e in ('os.remove','os.rename','os.rmdir'):ok=False
    events.append((now(),e,p.relative_to(R).as_posix(),int(w),int(ok)))
    if not ok:raise PermissionError((job,e,p))
sys.addaudithook(audit)
sys.path.insert(0,str(D))
sys.modules['driver']=sys.modules[__name__]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda:f.read(1<<20),b''):h.update(data)
    return h.hexdigest()
def obj(p):return json.loads(Path(p).read_bytes())
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def put(p,data):
    p=Path(p)
    if not p.parent.exists():p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_bytes()!=data:raise FileExistsError(p)
    else:
        with p.open('xb') as f:f.write(data)
def table(p,rows,fields=None):
    if not fields:fields=list(rows[0])
    s=io.StringIO(newline='');w=csv.DictWriter(s,fields);w.writeheader();w.writerows(rows)
    put(p,s.getvalue().encode('utf-8-sig'))
def dump(p,v):put(p,(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist())+'\n').encode())
def duration(t):return (time.perf_counter()-t)*1e3
def code(names):return {p:sha(p) for p in names.split()}
def validate(pins):
    for p,h in pins.items():assert sha(p)==h,p
def envthreads():
    return [{'lib':q['prefix'],'name':q['internal_api'],'version':q['version'],'threads':q['num_threads']} for q in threadpool_info()]
def pin_a(p):
    s=A/p;assert s in allow and sha(s)==pina[p],p
    return s
def pin_b(p):
    s=B/p;assert s in allow and sha(s)==pinb[p],p
    return s
def init():
    global cfg,pina,pinb,split
    cfg=obj('config.json')
    for p,k in [(A/'manifest.csv','a'),(B/'manifest.csv','b')]:
        assert sha(p)==cfg['source_hashes'][k],p
    pina={q['file']:q['sha256'] for q in read(A/'manifest.csv')}
    pinb={q['file']:q['sha256'] for q in read(B/'manifest.csv')}
    assert len(pina)==640 and len(pinb)==892
    split={r['g']:r for r in read(pin_b('split.csv'))}
    assert len(split)==55 and set(split)=={f'{i:02}' for i in range(55)}
    assert pin_a('split.csv').read_bytes()==(B/'split.csv').read_bytes()
def childsrc(s):
    g=s['g'];tag=s['tag'];role=s['role']
    assert job=='third' and role==('train' if int(g)<25 else 'dev') and tag.startswith(role+'_') and Path(tag).name==tag and s==split[g]
    p=R/'Phase_2/stage_2/02/learning'/role/tag/'main_x.npz'
    allow.add(p);assert sha(p)==s['inputs_sha']
    return p
rec={'job':job,'started':now(),'command':[sys.executable,'-I','-B',*sys.argv],'python':sys.version,'cpu':platform.processor(),'system':platform.platform(),'ok':False}
try:
    import numpy,scipy,psutil
    from scipy import linalg
    from threadpoolctl import threadpool_info
    rec.update(numpy=numpy.__version__,scipy=scipy.__version__,before=envthreads())
    assert rec['before'] and all(r['threads']==1 for r in rec['before'])
    init()
    rec['input_manifest']=cfg['source_hashes']
    rec['plan']=code('config.json plan.md run.py '+tasks[job]+'.py')
    mod=importlib.import_module(tasks[job])
    rec['result']=mod.main()
    rec['after']=envthreads()
    assert all(r['threads']==1 for r in rec['after']),rec['after']
    assert not sum(1-r[-1] for r in events)
    rec['ok']=True
except BaseException:
    rec['traceback']=traceback.format_exc()
    raise
finally:
    rec.update(ended=now(),seconds=time.perf_counter()-started,peak_bytes=getattr(psutil.Process().memory_info(),'peak_wset',0) if 'psutil' in globals() else None)
    rec['blocked']=sum(1-r[-1] for r in events)
    rec['events']=len(events)
    out='receipts' if job in ('index','verify','replay','verify_score','verify_pair','check_report','check_cross') else 'logs'
    fn=f'{out}/{job}_{stamp}'
    table(fn+'.csv',[dict(zip(('time','event','path','write','allowed'),r)) for r in events.copy()],['time','event','path','write','allowed'])
    rec['events_sha256']=sha(fn+'.csv')
    dump(fn+'.json',rec)
    print(job,rec['ok'],round(rec['seconds'],2),'s',rec['peak_bytes'],'B',rec['blocked'],'blocked',fn,flush=True)
