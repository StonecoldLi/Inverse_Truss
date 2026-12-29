"""SI throughout. 0-based arrays, one-based IDs in field-facing exports."""
import numpy as np,sys,os,time,math,csv,json,hashlib
from pathlib import Path
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import splu
from types import SimpleNamespace as NS
DIR=Path(__file__).resolve().parents[1]
P=DIR.parent
S=P/'stage_3'
OUT=Path(os.environ.get('INV_OUT',str(DIR))).resolve()
for sub in ('plans','models','audit','logs','runs','figures','tables','example','papers','handoff','_qa'):
 (OUT/sub).mkdir(parents=True,exist_ok=True)
def sha(f):
 h=hashlib.sha256()
 with open(f,'rb') as fp:
  for b in iter(lambda:fp.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def tag(a):return hashlib.sha256(np.ascontiguousarray(a).view('u1')).hexdigest()
def readj(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def dump(f,d):
 Path(f).write_text(json.dumps(d,ensure_ascii=False,indent=2,default=lambda z:z.tolist() if hasattr(z,'tolist') else str(z),allow_nan=False),encoding='utf-8')
def tab(f,rows):
 rows=list(rows)
 if not rows:return
 with open(f,'w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def readt(f):
 with open(f,encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def get(f):
 with np.load(f,allow_pickle=False) as x:return NS(**dict(x))
def area(x,c):
 dst=x[c[:,1]]-x[c[:,0]]
 L=np.linalg.norm(dst,axis=1)
 n=dst/L[:,None]
 b=csr_matrix((np.c_[-n,n].ravel(),((np.arange(len(c))[:,None]+np.zeros(6,int)).ravel(),(3*c[:,:,None]+np.arange(3)).ravel())),shape=(len(c),x.size))
 return L,b
def prep(x,c,free,E,A,role,F,z,g,load,ref=None):
 m=len(c); L,b=area(x,c);B=b[:,free]; k=E*A/L
 K=(B.T@diags(k)@B).tocsc(); lu=splu(K); U=lu.solve(F)
 V=lu.solve(B.T.toarray(order='F'))
 rho=k*np.asarray(B.multiply(V.T).sum(axis=1)).ravel()
 N=k[:,None]*(B@U)
 ij=np.arange(m); aa=np.unique(role,return_inverse=True,return_counts=True)
 w=1/(3*aa[2][aa[1].ravel()]); assert len(aa[0])==3
 u=k*.10/(1-.10*rho)*np.einsum('ij,ij->j',V,V)
 d=u**.5
 assert (rho>-1e-9).all() and (rho<1+1e-8).all()
 assert np.array_equal(np.sort(z),np.flatnonzero(free%3==2))
 xyz=np.searchsorted(free,free[z,None]+np.arange(-2,1))
 assert (free[xyz]==free[z,None]+np.arange(-2,1)).all()
 end=(role=='web') & np.any((x[c,0]<=x[:,0].min()+1e-6)|(x[c,0]>=x[:,0].max()-1e-6),1)
 group=np.where(end,'end_web',np.where(role=='web','inner_web',role))
 lower=ij[role=='lower_chord']
 e=dict(g=g,m=m,nZ=len(z),nfree=len(free),equil=np.max(abs(K@U-F)),KV=np.max(abs(K@V-B.T.toarray())),trace_err=abs(rho.sum()-len(free)),min_r=rho.min(),max_r=rho.max())
 assert e['KV']<1.e-7 and e['trace_err']<1.e-5
 if ref is not None:
  for key,p,q in [('N',N[:,:2],ref['N']),('G',V.T,ref['G']*.001),('rho',rho,ref['rho']),('L',L,ref['length_m'])]:
   e['err_'+key]=np.max(abs(p-q))
   assert e['err_'+key]<1e-7*max(abs(q).max(),1.e-12),(g,key,e)
 # Reuse the archived Green operator, member factors, and nominal N for exact baseline indexing.
  V=np.ascontiguousarray(ref['G'].T*.001);rho=ref['rho'];N[:,:2]=ref['N']
 M=NS(g=g,x=x,c=c,free=free,E=E,A=A,L=L,k=k,role=role,group=group,F=F,load=load,z=z,xyz=xyz,V=V,rho=np.maximum(0,rho),U=U,N=N,w=w,lower=lower)
 return M,e
def inputs(g):
 assert 25<=g<=54
 fold='pilot' if g in (35,44,53) else 'design'
 a=P/f'stage_1/T03-A/registry/{g}.npz'; b=P/f'stage_2/S2-03/work/artifacts/{fold}/g{g}/operator.npz'
 return [a,b]+([S/f'S3-04/work/design/G{g}.npz'] if g<35 else [])
def build(g):
 fs=inputs(g)
 with np.load(fs[0],allow_pickle=False) as a,np.load(fs[1],allow_pickle=False) as b:
  x,c,f,E,A,role,F=[a[k] for k in 'xyz_m connectivity free E_Pa area_m2 member_role force'.split()]
  assert F.shape==(2,len(x),3)
  F=F.reshape(2,-1).T[f];z=b['100_z']
  load=np.array(['C06','WX'])
  if g<35:
   y=get(fs[2]); assert np.array_equal(y.F_N[:,:2],F) and np.array_equal(y.free0,f)
   assert np.array_equal(y.conn0,c) and np.array_equal(y.xyz_m,x) and np.array_equal(y.z_order0,z)
   F=y.F_N; load=y.load_id
   assert list(load)==['C06','WX','WY','AY','skew30','skew45','skew60'] and np.max(abs(np.linalg.norm(F[:,1:],axis=0)/np.linalg.norm(F[:,1])-1))<1e-10
  M,e=prep(x,c,f,E,A,role,F,z,g,load,dict(G=b['G'],rho=a['rho'],N=a['N'],length_m=a['length_m']))
 if g<35:
  assert np.array_equal(M.xyz,y.xyz_rows0) and np.array_equal(M.lower,y.lower0) and np.allclose(M.w,10*y.w_primary)
  st=strain(M,M.lower,M.U); rr=y.strain_rows0
  t=np.einsum('ijk,ij->ik',M.U[rr.clip(0)],np.where(rr<0,0,y.strain_coef_per_m))
  e['strain_check']=abs(st-t).max();assert e['strain_check']<1e-11
 return M,e
def strain(M,i,X):
 return (area(M.x,M.c[i])[1][:,M.free]@X)/M.L[i,None]
def model(g):
 return get(OUT/f'models/g{g}.npz')
def start():
 sys.path[:0]=[str(S/'S3-02/work/v1_2'),str(S/'S3-01/work/v1_2/evaluation')]
 import gate,fixture_score as fs
 scorer,_=gate.load_checked()
 assert float(fs.full_l1(5,5,1,.15))==.35 and float(fs.full_l1(5,5,5,.15))==.05
 assert scorer.rank(np.array([1.,0.,0.,0.,-1.]))[1]==[1]
 assert scorer.rank(np.zeros(5))[1]==[]
 assert scorer.calibrate(np.arange(100.))['tau']==95
 lib=S/'S3-04/work/v1_1/library.json';cat=readj(lib)
 for r in cat['graphs']: assert sha(lib.parent/r['file'])==r['sha256']
 ff=[lib,Path(__file__),DIR/'plans/01.md',Path(gate.__file__),Path(fs.__file__),*[gate.BASE/k for k in gate.PINS]]
 ff+=[j for i in range(25,55) for j in inputs(i)]
 dump(OUT/'audit/source.json',{str(f.relative_to(P)):sha(f) for f in ff})
 print('input SHA, S3-01 last member, S3-02 prior/scoring, S3-04 library OK',flush=True)
 rows=[]
 for g in range(25,55):
  t=time.time();M,e=build(g)
  np.savez(OUT/f'models/g{g}.npz',**vars(M))
  e['seconds']=time.time()-t;rows.append(e);print(e,flush=True)
  tab(OUT/'audit/nominal.csv',rows);del M
if __name__=='__main__':start()
