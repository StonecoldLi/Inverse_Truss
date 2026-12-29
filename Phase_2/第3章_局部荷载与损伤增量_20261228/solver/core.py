"""Shared mechanical definitions. SI units, loads along rows. No blind-set loader."""
import os,sys,csv,json,hashlib,io,time,gzip
from pathlib import Path
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from numpy.linalg import norm
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
S=ROOT.parent/'stage_3'
DEV=S/'07/dev'
COND=S/'04/condition'
BASE=ROOT/'01_combo_loss'
NET=ROOT/'02_data_gnn'
BAS=ROOT/'03_basis_v4'
GRAD=ROOT/'04_grad_transfer'
SOFT=ROOT/'05_software'
DEMO=ROOT/'06_examples'
EVAL=ROOT/'07_evaluation'
PAPER=ROOT/'08_chapter'
SEEDS=(11,29,47)
FLOOR=np.array([1e-12,1e-6,1.])
GEOM=('xyz_m','connectivity','member_role','length_m','E_Pa','area_m2','free','fixed','F')
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()
def load(path,check=None):
    if check: assert sha(path)==check,path
    with np.load(path,allow_pickle=False) as z:return dict(z)
def read(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def jread(path):return json.loads(Path(path).read_bytes())
def dump(path,obj):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x: x.tolist() if hasattr(x,'tolist') else str(x)),encoding='utf8')
def table(path,rs,keys=None):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    rs=list(rs); keys=keys or list(dict.fromkeys(k for r in rs for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rs)
def view(mode):
    assert mode in ('train','select','dev')
    sys.path.insert(0,str(S/'02'))
    from view02 import View
    return View(mode)
def vals(y):return [y[q] for q in 'uNR']
def meta(t):
    _,f,s,h=t.split('_')
    return dict(tag=t,family=f,scale=s,cohort='ID' if int(s[1:])<=3 else 'large')
def devbook():
    rs=[r for r in read(DEV/'inputs.csv') if r['role']=='main']
    assert len(rs)==30 and len(set(r['parent'] for r in rs))==30
    return rs
def devget(r):
    t=r['tag'];keys=r['keys'].split()
    assert t.startswith('dev_') and len(keys)==54
    x=load(DEV/'inputs'/(t+'.npz'),r['sha'])
    ids=load(DEV/'ids'/(t+'.npz'),r['ids_sha'])
    checks={w['tag']:w['y_sha'] for w in read(DEV/'stability.csv')}
    y=vals(load(DEV/'references'/(t+'.npz'),checks[t]))
    return x,ids,keys,y
def axial(x):
    p=x['xyz_m'];i,j=x['connectivity'].T;m=len(i);l=x['length_m']
    d=(p[j]-p[i])/l[:,None]
    assert np.max(np.abs(norm(d,axis=1)-1))<1e-9
    k=x['E_Pa']*x['area_m2']/l
    idx=(3*x['connectivity'][:,:,None]+np.arange(3)).reshape(m,6)
    B=sp.csr_matrix((np.c_[-d,d].ravel(),idx.ravel(),np.arange(0,6*m+1,6)),shape=(m,p.size))
    return B,k
def system(x):
    B,k=axial(x);bf=B[:,x['free']];bc=B[:,x['fixed']]
    K=(bf.T@bf.multiply(k[:,None])).tocsc()
    return bf,bc,k,K
def factor(K):
    lu=splu(K,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True})
    diag=lu.U.diagonal()
    if (not np.all(np.isfinite(diag))) or min(diag)<=max(abs(diag))*1e-13 or not np.array_equal(lu.perm_r,lu.perm_c):
        raise ValueError('unstable structure or numerically singular stiffness')
    return lu
def from_u(x,F,u,bf,bc,k):
    N=(bf@u.T).T*k
    return [u,N,(bc.T@N.T).T-F[:,x['fixed']]]
def exact(x,F=None,return_lu=False):
    F=x['F'] if F is None else F
    bf,bc,k,K=system(x); lu=factor(K)
    u=lu.solve(F[:,x['free']].T.copy()).T
    Y=from_u(x,F,u,bf,bc,k)
    if return_lu:return Y,(bf,bc,k,K,lu)
    return Y
def relative(a,b,eps=1e-12):
    return float(norm(a-b)/max(norm(b),eps))
def combine(C,Y):return [C@q for q in Y]
def coeffs():
    a=read(ROOT.parent/'stage_2/02/coefficients.csv')[:30]
    assert [r['case'] for r in a]==[f'C{i:02}' for i in range(1,31)]
    keys=['D','Lr','W+X','W-X','W+Y','W-Y','S_half','S_full']
    return keys,np.array([[float(r[k]) for k in keys] for r in a])
def basic(x):
    F=x['F'];keys,C=coeffs()
    f=np.vstack([F[0],F[1]-F[0],F[50:54],(F[2:4]-F[0])/.7])
    assert relative(C@f,F[:30])<1e-12
    return f,C
def bootstrap(tags,n=2000,seed=3104):
    rng=np.random.default_rng(seed)
    cells=defaultdict(list)
    for i,t in enumerate(tags):cells[tuple(t.split('_')[1:3])].append(i)
    assert all(len(a)==2 for a in cells.values())
    return np.column_stack([rng.choice(a,(n,len(a))) for a in cells.values()])
def nearzero(v,eps=1e-12):return np.maximum(eps,v)
def fmt(v):return '%.12g'%v
