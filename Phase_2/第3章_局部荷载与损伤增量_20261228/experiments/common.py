"""Only open training/development examples or the Chapter 4 published nominal structures."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'solver'))
from core import *
from core import ROOT as ENGINE
ROOT=ENGINE.parent
INPUT=ROOT/'inputs'
RES=ROOT/'results'
DEVROOT=INPUT/'dev'
from measures import numeric,pressure,vrel
from model_io import parse,Case
from response import weights,solve,coverage
import scipy
import scipy.linalg as la
from time import perf_counter as clock
import argparse
idx={Path(row['file']).stem:row for row in read(DEVROOT/'index.csv') if row['loads']=='54'}
TAGS=sorted(idx)
ID=[t for t in TAGS if meta(t)['cohort']=='ID']
LARGE=[t for t in TAGS if meta(t)['cohort']=='large']
assert len(ID)==18 and len(LARGE)==12
def get(t):
    r=idx[t]
    z=load(DEVROOT/r['file'],r['sha'])
    assert r['keys'].split()==list(z['keys'])
    assert set(z)==set(GEOM)|{'node_ids','member_ids','keys','base8'}
    z['node_ids']=z['node_ids'].astype(int);z['member_ids']=z['member_ids'].astype(int)
    return z
def subset(v,j):return [q[j] for q in v]
def minus(y,z):return [a-b for a,b in zip(y,z)]
def shape(x):
    return len(x['xyz_m']),len(x['area_m2']),len(x['free'])
def addcols(pre,vs):
    return {pre+k:v for k,v in vs.items()}
def paired(t,val,seed=3104,rep=2000):
    """Stratified resampling of parent structures, not individual loads."""
    v=np.array(val,dtype=float)
    assert len(set(t))==len(t)==len(v) and np.isfinite(v).all()
    cells=defaultdict(list)
    for i,k in enumerate(t):
        k=k.split('_')
        cells[(k[1],k[2])] .append(i)
    rng=np.random.default_rng(seed)
    picks=np.column_stack([rng.choice(a,(rep,len(a))) for a in cells.values()])
    b=v[picks];a,c=np.quantile(b.mean(1),[.025,.975]);d,e=np.quantile(np.median(b,axis=1),[.025,.975])
    return dict(n=len(t),mean=v.mean(),lo=a,hi=c,median=np.median(v),medlo=d,medhi=e,positive=int((v>0).sum()),negative=int((v<0).sum()))
def provenance(path,files=()):
    import platform,datetime
    d=dict(start_or_end=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),platform=platform.platform(),python=platform.python_version(),
           numpy=np.__version__,scipy=scipy.__version__,threads={n:os.getenv(n) for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
           artifacts={os.path.relpath(Path(f).resolve(),ROOT).replace(os.sep,'/'):sha(f) for f in files})
    dump(path,d)
def group(xs,*keys):
    ans=defaultdict(list)
    for row in xs:ans[tuple(row[k] for k in keys)].append(row)
    return ans
def col(rows,name):return np.array([float(r[name]) for r in rows])
def assert_fresh(path):
    if not __debug__:raise RuntimeError('Use Python without -O.')
    if path.exists():raise FileExistsError(path)
    path.mkdir(parents=True)

