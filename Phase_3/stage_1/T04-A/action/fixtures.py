"""Synthetic-only negative controls. No historical reads and no observation access."""
from pathlib import Path
import hashlib,sys,os,json,time,datetime
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[var]='1'
import numpy as np,threadpoolctl,psutil
d=Path(__file__).resolve().parent
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
t=time.perf_counter()
events=[]
def guard(e,args):
    if e!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if d.parents[3] not in p.parents:return
    assert p in [d/'fixtures.py',d/'engine.py',d/'fixtures.json']
    events.append(p.name)
sys.addaudithook(guard)
src=(d/'engine.py').read_bytes()
exec(compile(src,'engine.py','exec'),globals())
x=dict(sigma=np.array([1.,1.]),p=1,rho=np.full(5,.25),names=np.array(['11','12','13','14','15']),
       a=np.ones(5),matrix=np.tile([1.,0.],(5,1)),T=np.full((5,2),np.sqrt(2)),n=2,q=2)
good=(np.array([[np.sqrt(2),0.]]),x['sigma'],np.ones(2,bool))
base=observe(x,good)
passed=[]
for name,case in [('invalid mask',(good[0],good[1],np.array([1,0]))),('wrong scale',(good[0],2*good[1],good[2])),
        ('missing load',(good[0][:,:1],good[1],good[2])),('nan',(np.full((1,2),np.nan),good[1],good[2]))]:
    try:observe(x,case)
    except AssertionError:passed.append(name)
    else:raise AssertionError(name)
r,top,c=proj(x,base)
assert (r['group_n'],r['first'],r['top'])==(5,'','');passed.append('no split of tie group size 5')
assert decide(x,top,c,'independent','active',.33)[0]==1;passed.append('zero span geometric tie')
nothing=observe(x,(good[0]*0,good[1],good[2]))
r,top,c=proj(x,nothing)
assert not r['tol_ok'] and r['score']==0;passed.append('zero response')
for shared,expect in [(True,4/3),(False,2)]:
    a,b,y=augment(x,good,base,0,np.sqrt(2),shared)
    assert np.allclose(a,expect) and np.allclose(b,expect) and np.isclose(y,expect)
    passed.append('shared joint precision' if shared else 'independent joint precision')
r=dict(command=[sys.executable,'-I','-B',*sys.argv],engine_sha256=hashlib.sha256(src).hexdigest(),
       source_sha256=hashlib.sha256((d/'fixtures.py').read_bytes()).hexdigest(),checks=passed,
       time=datetime.datetime.now().astimezone().isoformat(),seconds=time.perf_counter()-t,
       peak_bytes=psutil.Process().memory_info().peak_wset,threads=threadpoolctl.threadpool_info(),events=events)
output=d/'fixtures.json'
if output.exists():
    v=json.loads(output.read_text(encoding='utf8'))
    for k in ('engine_sha256','source_sha256','checks'):assert r[k]==v[k]
else:
    with output.open('x',encoding='utf8') as f:json.dump(r,f,indent=2)
print(len(passed),'checks PASS')
