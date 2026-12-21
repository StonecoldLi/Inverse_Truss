"""stage 3 / 07. Paths refer to the run tree, never to the caller's cwd."""
import sys,os,io,json,csv,hashlib,time
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[v]='1'
sys.dont_write_bytecode=True
import numpy as np
from numpy.linalg import norm
R=Path(__file__).resolve().parent
S=R.parent
root=S.parents[1]
sys.path[:0]=[str(S/j) for j in ['03','02','04','06/hard_B','06','00']]+[str(root)]
assert __debug__
seeds=(11,29,47)
arms=('B00','B01','B10','B11','M','recovered','hard','energy','balance')
Q='uNR'
floors=(1e-12,1e-6,1.)
modes=('fixed','best')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads(Path(p).read_bytes())
def load(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def write(p,data):
    p=Path(p);assert p.resolve().is_relative_to(R)
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        assert p.read_bytes()==data,('immutable',p)
        return
    temp=p.with_suffix(p.suffix+'.tmp')
    with temp.open('wb') as f:f.write(data)
    temp.rename(p)
def table(p,rows,fields=None):
    rows=list(rows)
    if fields is None:fields=list(dict.fromkeys(k for row in rows for k in row))
    assert fields
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=fields);w.writeheader();w.writerows(rows)
    write(p,buf.getvalue().encode('utf-8-sig'))
def pack(p,**z):
    b=io.BytesIO();np.savez(b,**z);write(p,b.getvalue())
def dump(p,z):write(p,json.dumps(z,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist()).encode())
def rel(a,b,fl=1e-12):return norm(a-b)/max(norm(b),fl)
def stage(d):
    assert d in ['dev','test']
    if d=='test':
        assert js(R/'dev/pass.json')['passed']
        assert js(R/'release.json')['dev_pass']==sha(R/'dev/pass.json')
        assert all(sha(R/p)==v for p,v in js(R/'release.json')['frozen'].items())
    return R/d
def spec(d):
    return {r['key']:r for r in read(S/'02/load_plan.csv') if r['part']==d}
def book(d):
    D=stage(d)
    rows=read(D/'inputs.csv')
    assert len(rows)==len(set(a['tag'] for a in rows))==(30 if d=='dev' else 69)
    return rows
def inputs(D,row):
    p=D/'inputs'/(row['tag']+'.npz')
    assert sha(p)==row['sha']
    z=load(p)
    fields=['xyz_m','connectivity','member_role','length_m','E_Pa','area_m2','fixed','free','F']
    if set(z)!=set(fields):raise PermissionError('input contains missing or unapproved fields')
    assert z['F'].shape==(int(row['nkeys']),z['xyz_m'].size)
    return z
def register(d,tag,x,ids,keys,meta):
    D=stage(d)
    assert list(keys)==[k for k,s in spec(d).items() if meta['role']=='main' or s['group']=='X']
    p=D/'inputs'/(tag+'.npz');pack(p,**x)
    i=D/'ids'/(tag+'.npz');pack(i,**ids)
    r=dict(tag=tag,**meta,nkeys=len(keys),keys=' '.join(keys),sha=sha(p),ids_sha=sha(i))
    inputs(D,r)
    return r
