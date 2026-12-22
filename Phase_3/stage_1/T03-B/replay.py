"""Post-release replay of one case per graph per evaluation/calibration use, without target or selector access."""
from pathlib import Path
import sys,os,time,datetime,platform,csv,io,json,hashlib,importlib.util,traceback
for k in ('OMP','OPENBLAS','MKL','NUMEXPR','BLIS'):os.environ[k+'_NUM_THREADS']='1'
D=Path(__file__).resolve().parent;A=D.parent/'T03-A';out=D/'replayed'
assert Path.cwd()==D and sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert sys.argv[1:] in (['create'],['verify'])
verify=sys.argv[1]=='verify'
clock=time.perf_counter();stamp=lambda:datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
allow={A/n for n in ('manifest.csv','delta_pins.json')}|{A/n/f'{j:02}.npz' for n in ('registry','replay') for j in range(55)}
ev=[]
def hook(e,a):
    if e not in ('open','os.scandir','os.listdir','os.mkdir') or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(D.parents[2]):return
    w=e=='os.mkdir' or e=='open' and bool(a[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok=not w and (p in allow or p==D or p.parent==D or any(p.is_relative_to(D/n) for n in ('release','weights','pre','nn')))
    if p.is_relative_to(out):ok=not verify or not w
    ev.append((stamp(),e,p.relative_to(D.parents[2]).as_posix(),int(w),int(ok)))
    if not ok:raise PermissionError(p)
sys.addaudithook(hook)
def need(x,k):
    if not x:raise ValueError(k)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def obj(p):return json.loads(Path(p).read_bytes())
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def load(p):
    with np.load(A/p,allow_pickle=False) as z:return dict(z)
def put(name,data):
    p=out/name
    if verify or p.exists():assert p.read_bytes()==data,p
    else:
        if not out.exists():out.mkdir()
        with p.open('xb') as f:f.write(data)
def table(name,head,rows):
    text=io.StringIO(newline='');w=csv.writer(text);w.writerow(head);w.writerows(rows)
    put(name,text.getvalue().encode('utf-8-sig'))
def check_all():
    assert sha(A/'manifest.csv')=='b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7'
    cfg=obj('config.json')
    assert sha(A/'delta_pins.json')==cfg['delta_inputs']
    pins=obj(A/'delta_pins.json')['files']
    for p in allow:
        if p.suffix=='.npz':assert sha(p)==pins[p.relative_to(A).as_posix()]
    frames={}
    for q in read('requests.csv'):
        frames.setdefault((q['g'],q['eval_fold']),q['row'])
    assert len(frames)==110
    cache={}
    for j in range(55):
        g=f'{j:02}'
        x,y,_=read_graph(g)
        with np.load(A/'registry'/(g+'.npz'),allow_pickle=False) as z:names=z['member_ids']
        cache[g]=(graph(x),y,names)
    frozen=obj('release/summary.json')['files']
    rows=[]
    for sd in cfg['seeds']:
        fn='nn/'+str(sd)+'.csv'
        assert sha(fn)==frozen[fn]
        subset=[q for q in read(fn) if q['row']==frames[q['g'],q['eval_fold']]]
        assert len(subset)==990
        pre=obj(f'pre/{sd}/ok.json')
        assert all(sha(p)==v for p,v in pre['bound'].items())
        for name in cfg['arms']:
            folder=Path('weights')/str(sd)/name
            conf=obj(folder/'done.json')
            assert conf['bound']==pre['bound']
            for f,v in conf['best'].items():
                file=folder/(str(v['step'])+'.pt')
                assert sha(file)==v['sha']
                md=Single(name)
                md.load_state_dict(torch.load(file,weights_only=True,map_location='cpu'));md.eval()
                for q in subset:
                    m=q['method']
                    if q['eval_fold']!=f or (m!=name and not (name=='B' and m in ('Mask','Shuffle'))):continue
                    h,y,labels=cache[q['g']]
                    w=packet(y,[int(q['row'])])
                    if m!=name:w=alter(w,m)
                    z=results(name,md(h,w)[name])
                    assert float(z['score'][0])==float(q['score'])
                    a=-z['logits'][0].numpy().astype('f8')
                    perm=np.argsort(a);r=a[perm];tol=1e-7+1.e-10*max(abs(a))
                    ends=[];j=0
                    while j<min(50,len(r)):
                        j=int(np.searchsorted(r,r[j]+tol,side='right'));ends.append(j)
                    assert int(q['group_n'])==ends[0]
                    def chosen(n):return perm[:max([0]+[i for i in ends if i<=n])]
                    ids=chosen(3)
                    assert q['top']=='|'.join(labels[ids])
                    assert q['first']==(labels[ids[0]] if ends[0]==1 else '')
                    amps=z['d'][0].numpy()[ids].astype(float).clip(0,.8)
                    assert list(amps)==([float(t) for t in q['amplitudes'].split('|')] if q['amplitudes'] else [])
                    if m=='B':
                        assert q['order50']=='|'.join(labels[chosen(50)]) and int(q['k10'])==len(chosen(10))
                    rows.append((sd,m,f,q['g'],q['row'],v['step'],q['score'],q['top'],q['amplitudes']))
    assert len(rows)==2970
    table('compared.csv','seed method eval_fold g row step score top rates'.split(),rows)
    return len(rows)
rec=dict(time=stamp(),command=[sys.executable,'-I','-B',*sys.argv],python=sys.version,cpu=platform.processor(),ok=False)
try:
    import numpy as np,scipy,torch,psutil
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    try:import threadpoolctl as ctl
    except ModuleNotFoundError:
        spec=importlib.util.spec_from_file_location('threadpoolctl','D:/anaconda/Lib/site-packages/threadpoolctl.py')
        ctl=importlib.util.module_from_spec(spec);spec.loader.exec_module(ctl)
    for p in ('observations.py','model.py'):exec(compile(Path(p).read_bytes(),p,'exec'),globals())
    def th():
        np.eye(2)@np.eye(2)
        t=ctl.threadpool_info()
        assert all(q['num_threads']==1 for q in t) and torch.get_num_threads()==torch.get_num_interop_threads()==1
        return [1,1,t]
    rec.update(script=sha(__file__),before=th(),torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__)
    with torch.no_grad():n=check_all()
    rec.update(matched=n,ok=True,after=th())
    print('matched',n)
except BaseException:
    rec['error']=traceback.format_exc()
    raise
finally:
    rec.update(end=stamp(),seconds=time.perf_counter()-clock,events=len(ev),blocked=sum(1-r[-1] for r in ev),peak=psutil.Process().memory_info().peak_wset)
    if not verify:
        n=datetime.datetime.now().strftime('%H%M%S_%f')
        table('events_'+n+'.csv','time event path write allowed'.split(),ev.copy())
        put('job_'+n+'.json',json.dumps(rec,ensure_ascii=False,indent=2).encode())
    assert not rec['blocked']
