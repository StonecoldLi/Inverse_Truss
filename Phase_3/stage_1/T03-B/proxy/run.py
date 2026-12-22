"""Run in proxy, -I -B. Pin model sources and restrict projects by stage."""
from pathlib import Path
import os,sys,csv,json,time,io,traceback,datetime,platform,hashlib,types
for k in ('OMP','OPENBLAS','MKL','BLIS','NUMEXPR'):os.environ[k+'_NUM_THREADS']='1'
D=Path(__file__).resolve().parent
assert D==Path.cwd() and sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
S=D.parents[1];R=S.parents[1];T=S/'T03-A';U=S/'T02-B';P=R/'Phase_2';a=P/'stage_2';b=P/'stage_3'
stage=sys.argv[1];assert stage in ('library','infer','score','check')
Gs=[str(i) for i in range(25,55)]
GS=sys.argv[2:] or Gs
assert len(GS)==len(set(GS)) and all(g in Gs for g in GS)
assert stage=='library' or GS==Gs
old={'35':'C2','45':'F1'}
ops=a/'03/ops.py';model=b/'03/model03.py';W0=a/'03/runs/0aP_130_11/weights.npz';W1=b/'03/runs/B11_11.npz';idx=b/'07/models.csv'
done=W0.parent/'done.json';arm=a/'05/arms.py'
pins={
a/'03/plan.json':'5bb9748b5e8c7e2f14e153d0abbcaee61792f6d0d8e9178fa6fa0ef53b2a51b0',
arm:'aff8aa4af5c552e9c89a75655ac7bde915ed3e977b213b7de737d39a53de5b9e',
done:'d091db0615b302e3e58ae1f46ee70b56194faa3036776ca0c047f875c550d6d4',
ops:'e29efbf885ed2f3f05d42b5057af22f7747ecefa0576a3288ec0371dd29b31a7',
model:'e34333d07bd9efcb38145401f56c052c561e82bfb39042c721ffc4e93f0a3e77',
W0:'dd6b4e5048be798a01037f56dcaf2bb9b0f8e2560c38923a7f1b8ac255cc78b4',
W1:'f2177bfb05e8345a5d53e680b7121648c834d6d2bcdf9292f79f96d0326394a9',
idx:'a4e7e91cc79712d716dfd0f0697deb0b41e95b5f7879f273f218581ff28a5a87'}
catalog={k:a/f'02/learning/{k}/catalog.json' for k in ['train','dev']}
expos={catalog['train']:'72e518cac75b903e5324d557294e32a70398a6f374d1edab778c4f6d142fd0e0',
catalog['dev']:'021ea66cc74139390944feaeE2667cd13c496469f2f2658a668635a21fc448fd'.lower(),
b/'03/RESULTS.md':'b5878bebec71766a47a0ebb9349cae105059617430bc70c59ec5575f0d8eee94',
a/'03/protocol.md':'8629bc9490efe9477d95523e889e56261bc9489296f721bc1b836e5cc48898d4'}
hist={T/'manifest.csv':'b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7',
U/'manifest.csv':'a2e4820775aadb266d0ebee32f8b38c8ef86466639b91f447af77d888e89dbbd'}
inputs={*hist,T/'split.csv',D/'plan.md',D/'run.py',*[T/f'registry/{g}.npz' for g in GS]}
if stage=='library':
    inputs.update(pins)
    inputs.add(D/'frozen.py')
    inputs.update(U/d/(old[g]+'.npz') for g in GS if g in old for d in ('proxy0a','proxy11'))
if stage=='infer':
    inputs.add(D/'inverse.py')
    inputs.update(T/f'replay/{g}.npz' for g in GS)
    inputs.add(D/'frozen.py')
if stage=='score':
    inputs.update(expos)
    inputs.update([T/file for file in ('private/cases.csv','private/selected.csv','exclude.csv')])
    inputs.update(T/f'a0/{g}.npz' for g in GS)
    inputs.add(D/'score.py')
if stage=='check':inputs.add(D/'check.py')
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
events=[];stamp=datetime.datetime.now().strftime('%H%M%S_%f')
def hook(ev,args):
    if ev not in ('open','os.listdir','os.scandir','os.mkdir') or not isinstance(args[0],(str,bytes,os.PathLike)):return
    path=Path(os.path.abspath(os.fsdecode(args[0])))
    if not path.is_relative_to(R):return
    w=ev=='os.mkdir' or ev=='open' and bool(args[2]&(os.O_RDWR|os.O_WRONLY|os.O_APPEND|os.O_CREAT|os.O_TRUNC))
    local=path.is_relative_to(D)
    ok=path in inputs and not w
    if local and not ok:
        folder=path.relative_to(D).parts[:1]
        allow={'library':['curves'],'infer':['pred'],'score':['evaluation'],'check':[]}
        ok=bool(folder and (folder[0] in ['logs']+allow[stage] or not w and
            (stage=='check' or stage=='infer' and folder[0]=='curves' or stage=='score' and folder[0]=='pred')))
    events.append((now(),ev,path.relative_to(R).as_posix(),int(w),int(ok)))
    if not ok:raise PermissionError(path)
sys.addaudithook(hook)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(p):return json.loads(p.read_bytes())
def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:f.write(data)
def dump(p,q):save(p,json.dumps(q,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist()).encode('utf8'))
def table(p,rows,fields=None):
    f=io.StringIO(newline='');w=csv.DictWriter(f,fields or list(rows[0]))
    w.writeheader();w.writerows(rows)
    save(p,f.getvalue().encode('utf-8-sig'))
def load(p,fields=None):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in (fields or z.files)}
def pools():
    np.eye(2)@np.eye(2)
    v=threadpoolctl.threadpool_info()
    assert v and all(t['num_threads']==1 for t in v)
    return v
def module(name):
    src=D/(name+'.py');m=types.ModuleType(name)
    exec(compile(src.read_bytes(),str(src),'exec'),m.__dict__)
    return m
def library():
    f=module('frozen')
    o=f.compiled(ops,'need state geom block graph code encode')
    m=f.compiled(model,'graph gate features prediction',o=o,K=16,H=4)
    run=obj(done)
    assert run['beststep']==10000 and run['selection']==18 and run['weights_sha']==sha(W0)
    row,=[q for q in read(idx) if q['arm']=='B11' and q['seed']=='11' and q['mode']=='fixed']
    assert row['distribution']=='S' and row['step']=='20000' and row['sha']==sha(W1)
    w0=[v[99] for v in load(W0,[f'w{i}' for i in range(5)]).values()]
    w1=[v[199] for v in load(W1,[f'w{i}' for i in range(9)]).values()]
    for g in GS:
        target=D/'curves'/(g+'.npz')
        assert not target.exists()
        u=time.perf_counter()
        x=load(T/f'registry/{g}.npz','xyz_m connectivity length_m area_m2 E_Pa fixed free member_ids member_role node_ids force pick'.split())
        assert x['force'].shape==(2,len(x['node_ids']),3) and split[g]['loads']=='C06|W+X'
        assert len(x['member_ids'])==int(split[g]['members'])
        legacy={model:load(U/d/(old[g]+'.npz')) for model,d in [('D0','proxy0a'),('B11','proxy11')]} if g in old else None
        answers,stats,checks=f.libraries(x,o,m,w0,w1,legacy)
        with io.BytesIO() as f0:
            np.savez(f0,**{model+'_'+k:data for model,pair in answers.items() for k,data in zip(('delta','grad'),pair)})
            save(target,f0.getvalue())
        stats.update(g=g,tag=split[g]['tag'],members=len(x['member_ids']),points=len(x['pick']),
                     sha=sha(target),startup_included=False,seconds=time.perf_counter()-u,
                     frozen=sha(D/'frozen.py'),run=sha(D/'run.py'),plan=sha(D/'plan.md'),
                     source=sha(T/f'registry/{g}.npz'),stamp=stamp)
        table(target.with_suffix('.csv'),checks)
        dump(target.with_suffix('.json'),stats)
        print(g,stats['seconds'],stats['B11_fd_ratio'],psutil.Process().memory_info().peak_wset,flush=True)
        del answers
    return dict(graphs=GS)
log=dict(stage=stage,start=now(),stamp=stamp,python=sys.version,cpu=platform.processor(),command=[sys.executable,'-I','-B',*sys.argv],ok=False)
start=time.perf_counter()
try:
    import numpy as np, scipy,scipy.sparse,threadpoolctl,psutil
    log.update(before=pools(),numpy=np.__version__,scipy=scipy.__version__,threadpool=threadpoolctl.__version__,psutil=psutil.__version__)
    for z,h in hist.items():assert sha(z)==h,(z,sha(z))
    known={p:{q['file' if p==T else 'relative']:q['sha256'] for q in read(p/'manifest.csv')} for p in (T,U)}
    digest={q:sha(q) for q in sorted(inputs)}
    for q,v in digest.items():
        for p in (T,U):
            if q.is_relative_to(p) and q not in hist:assert known[p][q.relative_to(p).as_posix()]==v,q
        if q in pins:assert v==pins[q],(q,v)
        if q in expos:assert v==expos[q],(q,v)
    log.update(inputs={p.relative_to(R).as_posix():v for p,v in digest.items()})
    split={r['g']:r for r in read(T/'split.csv')}
    assert all(split[g]['role']=='dev' for g in GS)
    log['setup_s']=time.perf_counter()-start
    if stage=='library':log['results']=library()
    else:log['results']=module('inverse' if stage=='infer' else stage).run(sys.modules[__name__])
    assert all(sha(q)==v for q,v in digest.items())
    log.update(ok=True)
except BaseException:
    log.update(error=traceback.format_exc())
    raise
finally:
    if 'psutil' in globals():log.update(after=pools(),peak=psutil.Process().memory_info().peak_wset)
    log.update(seconds=time.perf_counter()-start,end=now())
    prefix=D/'logs'/(stage+'_'+stamp)
    if stage!='check':
        path=prefix.with_suffix('.csv')
        with io.StringIO(newline='') as stream:
            w=csv.writer(stream);w.writerow(('time','event','path','write','allowed'));w.writerows(events)
            log.update(events=len(events),blocked=sum(1-t[-1] for t in events))
            save(path,stream.getvalue().encode('utf-8-sig'))
        dump(prefix.with_suffix('.json'),log)
    print(stage,log['ok'],log['seconds'],sum(1-t[-1] for t in events),stamp)
