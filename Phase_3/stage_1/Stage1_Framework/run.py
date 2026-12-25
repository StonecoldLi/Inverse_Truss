"""Run from the package directory with python -I -B run.py <mode>.
The problem is a previously exposed development comparison. This is NOT an independent test.
"""
import csv,datetime,hashlib,io,json,os,platform,sys,time,traceback,math,itertools,heapq
from pathlib import Path
from collections import Counter,defaultdict
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np,scipy,psutil,threadpoolctl
from scipy.special import ndtr,ndtri,logsumexp
R=Path(__file__).resolve().parent
B=R.parent
A=B/'T04-A'
C=B/'T03-A'
H=B/'T04-B'
ROOT=B.parents[1]
assert R.name=='Stage1_Framework' and B.name=='stage_1' and sys.flags.isolated and sys.dont_write_bytecode and __debug__
assert len(sys.argv)>=2
mode=sys.argv[1]
assert len(sys.argv)==(4 if mode=='trace' else 2)
codes={'layout':['layout'],'predict':['layout','estimate'],'score':['evaluate'],'limits':['layout','bounds'],
       'inspect':['layout','estimate','tests'],'report':['report'],'seal':[],'check':[]}
X=R/'axial'
codes.update(axdesign=['layout','axial/design'],axprep=['axial/observed'],axinfer=['layout','estimate','axial/infer'],
    axscore=['layout','evaluate','bounds','axial/analysis'],mechanics=['layout','axial/design','mechanics'])
codes['trace']=['layout','estimate','trace']
Y=R/'envelope'
codes['envelope']=['envelope/shared']
codes['sensitivity']=['envelope/rescore']
codes['audit']=['audit']
codes['demo']=['demo_build']
codes['costcheck']=['layout','estimate','costcheck']
codes['tradeoffs']=['tradeoffs']
V=R/'severity'
codes['severity']=['layout','estimate','axial/infer','severity/integrate']
codes['severity_score']=['severity/assess']
codes['brief']=['brief']
codes['doccheck']=['doccheck']
J=R/'records'
codes['records']=['records/publish']
codes['recordcheck']=['records/compare']
assert mode in codes
graphs=list(map(str,range(25,55)))
roles=['upper_chord','lower_chord','web']
sizes=[1,5,10,25,50,100]
methods=['A0','Mass2','Class2','Class4']
def now():return datetime.datetime.now().astimezone()
start=time.perf_counter()
log=R/'logs'/(mode+'_'+now().strftime('%Y%m%d_%H%M%S_%f'))
log.mkdir(parents=True,exist_ok=False)
pins={A:'ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf',
      H:'ff32ab5105fcecef46ac28d8ab1aa9e7d27865bb1658693d9a3556147b99cc8c',
      C:'b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7'}
allowed=set()
events=[]
def guard(event,args):
    if event!='open' or not isinstance(args[0],(bytes,str,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    w=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    local=p.is_relative_to(R)
    ok=(local and (not w or mode!='check' or p.is_relative_to(log))) or (not w and p in allowed)
    if mode=='costcheck' and local and not p.is_relative_to(log):
        ok=ok and p.parent==R and p.name in {'run.py','plan.md','tradeoffs.md','layout.py','estimate.py','costcheck.py','placement.csv','layout.json','split.csv','config.json','residual_check.csv'}
        if w and p.name!='residual_check.csv':ok=False
    if mode=='severity' and local and not p.is_relative_to(log):
        ok=ok and ((p.parent==R and p.name in {'run.py','plan.md','layout.py','estimate.py','placement.csv','layout.json','split.csv','config.json'})
            or (p.parent==X and p.name in {'infer.py','templates.json','stations.csv','observed.json'})
            or (p.parent in {X/'measured',X/'templates'} and p.stem in graphs and p.suffix=='.npz')
            or (p.parent==V and p.name in {'plan.md','integrate.py','validation.csv','proposal.csv','receipt.json'}))
        if w and p.parent!=V:ok=False
    if mode in ('predict','layout') and local and not p.is_relative_to(log):
        ok=ok and p.name in {'run.py','plan.md','layout.py','estimate.py','placement.csv','layout.json','proposal.csv','submitted.json','split.csv','config.json'}
    if mode=='trace' and local and not p.is_relative_to(log):
        ok=ok and not w and p.parent==R and p.name in {'run.py','plan.md','trace.py','layout.py','estimate.py','placement.csv',
            'layout.json','split.csv','config.json','thresholds.csv','submitted.json'}
    if mode=='records' and local and not p.is_relative_to(log):
        ok=ok and ((p.parent==R and p.name in {'run.py','plan.md','config.json','layout.py','placement.csv','layout.json',
            'split.csv','estimate.py','proposal.csv','submitted.json','thresholds.csv'}) or
            (p.parent==J and p.name in {'publish.py','README.md','decisions.csv','comparison.csv','boundary.csv','receipt.json'}))
        if w and p.parent!=J:ok=False
    if mode in ('axdesign','axprep','axinfer') and local and not p.is_relative_to(log):
        use={'run.py','plan.md','layout.py','estimate.py','placement.csv','layout.json','config.json'}
        if mode=='axdesign':use|={'design.py','templates.json','stations.csv','energy.csv','union.csv','design_checks.csv'}
        if mode=='axprep':use|={'observed.py','templates.json','union.csv','observed.json','generation.csv'}
        if mode=='axinfer':use|={'infer.py','templates.json','stations.csv','union.csv','observed.json','proposal.csv','submitted.json'}
        folders={'axdesign':['templates','distances'],'axprep':['measured','templates'],'axinfer':['measured','templates']}
        ok=ok and ((p.name in use and (p.parent==R or p.parent==X)) or
           (p.parent.parent==X and p.parent.name in folders[mode] and p.stem in graphs and p.suffix=='.npz'))
        if w and not p.is_relative_to(X):ok=False
    if mode=='envelope' and local and not p.is_relative_to(log):
        ok=ok and ((p.parent==R and (p.name in {'plan.md','run.py'} or (p.name.startswith('D0_') and p.suffix=='.npy'))) or
            p.parent==Y or p==X/'templates.json' or (p.parent in {X/'templates',X/'distances'} and p.stem in graphs and p.suffix=='.npz'))
        if w and p.parent!=Y:ok=False
    if mode=='demo' and local and not p.is_relative_to(log):
        ok=ok and ((p.parent==R and p.name in {'run.py','plan.md','demo_build.py','thresholds.csv','demo.zip'}) or
           p.parent==R/'demo' or (p.parent.parent==R/'logs' and p.parent.name in
             {'trace_20261223_163549_024955','trace_20261223_163549_690520'} and p.name in {'observation.json','session.json','trace.json'}))
        if w and p.parent!=R/'demo' and p!=R/'demo.zip':ok=False
    events.append([p.relative_to(ROOT).as_posix(),'w' if w else 'r',int(ok)])
    if not ok:raise PermissionError(p)
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p,vs,names=None,volatile=False):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=names or list(vs[0]))
    w.writeheader()
    w.writerows(vs)
    save(p,f.getvalue().encode())
def save(p,b):
    assert p.resolve()==p and p.is_relative_to(R)
    if p.exists():assert p.read_bytes()==b,('replay changed',p)
    else:
        if mode=='check' and not p.is_relative_to(log):raise FileNotFoundError(p)
        with p.open('xb') as f:f.write(b)
def dump(p,obj):save(p,(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def threads():
    np.eye(2)@np.eye(2)
    lib=threadpoolctl.threadpool_info()
    assert lib and all(v['num_threads']==1 for v in lib)
    return lib
def request(p):
    rp=p.resolve()
    assert rp.is_relative_to(B) and p==rp
    allowed.add(p)
def upstream(root,names):
    m=root/'manifest.csv'
    request(m)
    assert sha(m)==pins[root]
    catalog=rows(m)
    hashes={v.get('file',v.get('path')):v['sha256'] for v in catalog}
    assert len(hashes)==len(catalog)
    for name in names:
        p=root/name
        assert name in hashes and p.is_relative_to(root)
        request(p)
        assert sha(p)==hashes[name],p
        info['inputs'][p.relative_to(B).as_posix()]=hashes[name]
def readcfg():
    upstream(A,['split.csv'])
    split={v['g']:v for v in rows(A/'split.csv')}
    assert list(split)==graphs and len(set(v['parent'] for v in split.values()))==30
    assert Counter(v['fold'] for v in split.values())=={'0':10,'1':10,'2':10}
    assert all(v['role']=='dev' and v['tag'].startswith('dev_') for v in split.values())
    return split
def sourced(p):
    info['code'][p.name]=sha(p)
    exec(compile(p.read_bytes(),str(p),'exec'),globals())
def tms():return time.perf_counter()*1000
def submit_ok():
    obj=json.loads((R/'submitted.json').read_bytes())
    for n,h in obj['inputs'].items():assert sha(R/n)==h,n
    assert obj['sha256']==sha(R/'proposal.csv')
    return obj
info=dict(at=now().isoformat(),command=[sys.executable,'-I','-B',*sys.argv],python=sys.version,
    cpu=platform.processor(),numpy=np.__version__,scipy=scipy.__version__,pools_start=threads(),inputs={},
    code={k:sha(R/k) for k in ('plan.md','run.py')})
try:
    if mode not in ('seal','check'):
        if mode in ('score','limits','report','axscore','mechanics','sensitivity','audit','tradeoffs','severity_score'):submit_ok()
        split=readcfg()
        if mode=='records':
            submit_ok()
            upstream(A,[f'cache/{g}.npz' for g in graphs])
            upstream(H,['split.csv','oof.csv','thresholds.csv'])
        if mode in ('costcheck','severity'):
            upstream(A,[f'cache/{g}.npz' for g in graphs])
            upstream(C,[f'registry/{g}.npz' for g in graphs])
        if mode=='demo':upstream(C,['registry/25.npz'])
        if mode=='trace':
            g=sys.argv[2]
            if g not in graphs or not sys.argv[3].isdigit():raise ValueError('Only registered development keys are supported')
            upstream(A,[f'cache/{g}.npz'])
            upstream(C,[f'registry/{g}.npz'])
        if mode in ('layout','predict','limits','inspect','axdesign','axprep','axinfer','axscore','mechanics'):
            upstream(A,[f'cache/{g}.npz' for g in graphs])
        if mode in ('layout','predict','limits','inspect','axdesign','axprep','axscore','mechanics'):
            upstream(C,[f'registry/{g}.npz' for g in graphs])
        if mode in ('predict','limits','inspect','axdesign','axprep','mechanics'):
            upstream(A,['gauges.csv'])
            gauges=rows(A/'gauges.csv')
        if mode in ('score','limits','axscore','axprep','mechanics'):upstream(A,['truth.csv'])
        if mode=='axprep':upstream(A,['streams.csv'])
        if mode=='axscore':
            upstream(A,['split.csv'])
            upstream(H,['split.csv'])
        if mode=='score':
            upstream(A,['cases.csv','thresholds.csv','conditions.csv','results.csv'])
            upstream(H,['split.csv','oof.csv','thresholds.csv'])
        for name in codes[mode]:sourced(R/(name+'.py'))
        globals()['do_'+mode]()
    else:
        parts=[]
        for p in sorted(R.rglob('*')):
            if p.is_file() and not p.is_relative_to(R/'logs') and p!=R/'manifest.csv':
                assert p.resolve()==p and p.suffix!='.pyc'
                parts.append(dict(path=p.relative_to(R).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
        table(R/'manifest.csv',parts)
        info.update(n_files=len(parts),archive_sha256=sha(R/'manifest.csv'))
        print(len(parts),'items',sha(R/'manifest.csv'))
    info['ok']=True
except BaseException:
    info.update(ok=False,error=traceback.format_exc())
    raise
finally:
    info.update(peak_MiB=psutil.Process().memory_info().peak_wset/2**20,seconds=time.perf_counter()-start,
        pools_end=threads(),denied=sum(v[-1]==0 for v in events))
    table(log/'access.csv',[dict(zip(['path','mode','ok'],v)) for v in events[:]],['path','mode','ok'])
    info['access_sha256']=sha(log/'access.csv')
    dump(log/'session.json',info)
    print(log.name,round(info['seconds'],2),'sec',round(info['peak_MiB'],2),'MiB')
