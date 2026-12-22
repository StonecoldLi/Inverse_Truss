"""In T03-B run with -I -B. Separate permissions for registration, checks, optimization and frozen submissions."""
from pathlib import Path
import os,sys,io,csv,json,datetime,time,hashlib,platform,traceback,importlib.util
for k in ('OMP','OPENBLAS','MKL','NUMEXPR','BLIS','VECLIB_MAXIMUM'):os.environ[k+'_NUM_THREADS']='1'
D=Path(__file__).resolve().parent; A=D.parent/'T03-A';R=D.parents[2]
assert Path.cwd()==D and sys.flags.isolated and not sys.flags.optimize and sys.dont_write_bytecode
mode=sys.argv[1];assert mode in ('register','check','train','submit','validate')
seeds=[11,29,47];arms=['B','BX','Bplus','Local','NoSigma','MeanPool','Balanced']
ids=[f'{i:02}' for i in range(55)]
seed=int(sys.argv[2]) if len(sys.argv)>2 else 11
assert seed in seeds
arm=sys.argv[3] if len(sys.argv)>3 else 'B'
assert arm in arms
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(p):return json.loads(Path(p).read_bytes())
def put(p,b):
    p=Path(p)
    if p.exists():assert p.read_bytes()==b,p
    else:
        if not p.parent.exists():p.parent.mkdir(exist_ok=True,parents=True)
        with p.open('xb') as f:f.write(b)
def dump(p,v):put(p,json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False,default=lambda o:o.tolist()).encode('utf-8'))
def table(p,v):
    a=io.StringIO(newline='');w=csv.DictWriter(a,list(v[0]));w.writeheader();w.writerows(v)
    put(p,a.getvalue().encode('utf-8-sig'))
def seal(p):put(str(p)+'.sha256',sha(p).encode('ascii'))
def need(v,k):
    if not v:raise ValueError(k)
def load(p):
    with np.load(A/p,allow_pickle=False) as data:return dict(data)
def ftload(p):return torch.load(p,map_location='cpu',weights_only=True)
def run(path):
    path=Path(path)
    exec(compile(path.read_bytes(),str(path),'exec'),globals())
def ms(t):return (time.perf_counter()-t)*1e3
def peak():return psutil.Process().memory_info().peak_wset
def threads():
    np.eye(2)@np.eye(2)
    v=ctl.threadpool_info()
    assert v and all(x['num_threads']==1 for x in v),v
    a={'libraries':v}
    if 'torch' in globals():
        a.update(intra=torch.get_num_threads(),interop=torch.get_num_interop_threads())
        assert a['intra']==a['interop']==1
    return a
events=[];t0=time.perf_counter()
stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
logname='logs/'+mode+'_'+str(seed)+'_'+arm+'_'+stamp
log=dict(time=now(),mode=mode,seed=seed,arm=arm,command=[sys.executable,'-I','-B',*sys.argv],ok=False,python=sys.version,cpu=platform.processor())
regfiles='split.csv layout.csv private/cases.csv private/selected.csv exclude.csv checks/validation.json controls/audit.json controls/packet.csv'.split()
sources={'run.py','plan.md','interface.md','register.py','net.py','model.py','fit.py','infer.py','config.json','split.csv','requests.csv','checks.json','observations.py'}
refs=[D.parents[1]/'astra_phase3_stage1_todo_v1.0_20261221.md',D.parent/'T03-A_Review_KR/decision.md',D.parent/'T03-A_Review_KR/v1.1/decision.md',D.parent/'T03-A_Review/1.1/review.md']
allowed={A/f for f in ['manifest.csv','delta_pins.json','pins.json','neural.py','observations.py']}
if mode=='register':allowed.update([A/p for p in regfiles]+refs)
folders={'register':['registry','replay','fit_delta','clean_delta','targets'],'check':['registry','fit_delta','clean_delta','targets'],
         'train':['registry','fit_delta','clean_delta','targets','replay'],'submit':['registry','replay'],'validate':[]}[mode]
for folder in folders:
    for g in ids:
        if int(g)>=25 and (folder in ['fit_delta','clean_delta','targets'] or mode=='check'):continue
        if mode=='train' and folder=='replay' and int(g)<25:continue
        allowed.add(A/folder/(g+'.npz'))
names={'register':{'selection'},'check':{'pre'},'train':{'selection','pre','weights'},'submit':{'weights','nn','pre'},'validate':{'pre','weights','nn','selection'}}[mode]
def guard(event,a):
    if event not in ('open','os.listdir','os.scandir','os.mkdir','os.rename') or not isinstance(a[0],(str,bytes,os.PathLike)):return
    for arg in a[:2] if event=='os.rename' else a[:1]:
        p=Path(os.path.abspath(os.fsdecode(arg)))
        if not p.is_relative_to(R):continue
        w=event in ('os.mkdir','os.rename') or event=='open' and bool(a[2]&(os.O_RDWR|os.O_WRONLY|os.O_TRUNC|os.O_CREAT|os.O_APPEND))
        ok=not w and p in allowed
        if p.is_relative_to(D):
            q=p.relative_to(D).as_posix();branch=q.split('/')[0]
            ok=(not w and (p==D or q in sources or branch in names)) or (w and (branch=='logs' or
                (mode=='register' and (q in ('split.csv','requests.csv','config.json','checks.json') or branch=='selection')) or
                (mode=='check' and branch=='pre') or (mode=='train' and branch=='weights') or (mode=='submit' and branch=='nn')))
        events.append(dict(time=now(),event=event,path=p.relative_to(R).as_posix(),write=int(w),allowed=int(ok)))
        if not ok:raise PermissionError(p)
sys.addaudithook(guard)
try:
    import numpy as np,scipy,psutil
    if mode in ('check','train','submit'):
        import torch
        torch.set_num_threads(1)
        if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
        torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
        log.update(device='CPU',torch=torch.__version__)
    try:import threadpoolctl as ctl
    except ModuleNotFoundError:
        spec=importlib.util.spec_from_file_location('threadpoolctl','D:/anaconda/Lib/site-packages/threadpoolctl.py')
        ctl=importlib.util.module_from_spec(spec);spec.loader.exec_module(ctl)
    assert sha(A/'manifest.csv')=='b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7'
    pins={r['file']:r['sha256'] for r in read(A/'manifest.csv')}
    delta=obj(A/'delta_pins.json')
    assert len(pins)==640 and len(delta['files'])==185 and sha(A/'pins.json')==delta['raw_pin']
    for p in sorted(allowed):
        if p.is_relative_to(A) and p.name!='manifest.csv':
            q=p.relative_to(A).as_posix();assert sha(p)==pins[q] and delta['files'].get(q,pins[q])==pins[q],q
    log.update(before=threads(),numpy=np.__version__,scipy=scipy.__version__,inputs=sha(A/'pins.json'),delta_inputs=sha(A/'delta_pins.json'))
    if mode=='register':run('register.py')
    else:
        cfg=obj('config.json')
        assert log['delta_inputs']==cfg['delta_inputs'] and all(sha(k)==v for k,v in cfg['fixed'].items())
        bound={k:sha(k) for k in ['config.json','run.py','net.py','model.py','fit.py','observations.py']}
        log.update(bound=bound)
        run('observations.py');run('model.py');run('net.py')
        if mode=='check':precheck()
        if mode=='train':run('fit.py')
        if mode=='submit':run('infer.py')
    log.update(after=threads())
    assert all(e['allowed'] for e in events)
    log['ok']=True
except BaseException:
    log['error']=traceback.format_exc()
    raise
finally:
    es=events.copy();log.update(finished=now(),seconds=time.perf_counter()-t0,events=len(es),blocked=sum(1-e['allowed'] for e in es))
    if 'psutil' in globals():log['peak_bytes']=peak()
    print(logname,log['ok'],log['seconds'],log['blocked'],flush=True)
    if es:table(logname+'.csv',es)
    dump(logname+'.json',log)
