"""Portable, paired-frame linear single-bar inference. NumPy and SciPy only.
The inference command does not read validation loads, truth, or evaluation files.
"""
from pathlib import Path
import argparse,csv,hashlib,json,math
import numpy as np
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import splu
from scipy.stats import truncnorm
from scipy.special import logsumexp
from scorer import Model,release,calibrate
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def save(f,v):
 Path(f).write_text(json.dumps(v,ensure_ascii=False,indent=2,default=lambda x:x.tolist(),allow_nan=False),encoding='utf-8')
def check(v,s):
 if not v:raise ValueError(s)
def csv_in(f):
 with open(f,encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def mask(rows):return [(r['load'],r['kind'],int(r['id1']),r['axis'],r['unit'],float(r['sd_frame'])) for r in rows]
def reading_count(rows):
 total=0
 for r in rows:
  a=int(r.get('n_healthy',1));b=int(r.get('n_current',1))
  check(min(a,b)>0,'invalid frame count')
  total+=a+b
 return total
def fingerprint(model,rows):
 return hashlib.sha256(json.dumps([model,mask(rows)],sort_keys=True,separators=(',',':')).encode()).hexdigest()
class Structure:
 def __init__(self,x):
  check(x.get('units')=='m,N,Pa' and x.get('positive_Z')=='up','Require SI and +Z up')
  self.x=np.array(x['xyz_m'],float);self.n=len(self.x)
  check(self.x.shape==(self.n,3) and np.isfinite(self.x).all(),'node coordinates')
  raw=np.asarray(x['ends1'])
  check(raw.dtype.kind in 'iu' and np.asarray(x['free_dof0']).dtype.kind in 'iu','node and DOF indices must be integers')
  self.c=np.array(x['ends1'],int)-1;m=len(self.c)
  check(self.c.shape==(m,2) and (self.c>=0).all() and (self.c<self.n).all(),'end nodes')
  self.free=np.asarray(x['free_dof0'],int);check(self.free.ndim==1 and len(self.free)>0 and self.free.min()>=0 and self.free.max()<self.x.size and (np.diff(self.free)>0).all(),'free DOF ordering')
  self.role=np.array(x['roles']);check(self.role.ndim==1 and set(self.role)=={'upper_chord','lower_chord','web'} and len(self.role)==m,'member classes')
  dx=self.x[self.c[:,1]]-self.x[self.c[:,0]];self.L=np.linalg.norm(dx,axis=1)
  ea=np.array(x['EA_N'],float)
  check(ea.shape==(m,) and np.all(np.isfinite(ea)&(ea>0)) and (self.L>0).all(),'length or stiffness')
  e=dx/self.L[:,None];self.k=ea/self.L
  B=csr_matrix((np.c_[-e,e].ravel(),(3*self.c[:,:,None]+np.arange(3)).ravel(),np.arange(m+1)*6),shape=(m,self.x.size))
  self.B=B[:,self.free];self.lu=self.factor(self.k)
  self.V=self.lu.solve(self.B.T.toarray(order='F'))
  self.rho=self.k*np.asarray(self.B.multiply(self.V.T).sum(1)).ravel()
  check(abs(self.rho.sum()-len(self.free))<1.e-5 and self.rho.min()>-1e-9 and self.rho.max()<=1+1e-9,'mechanism, ill-conditioning or inconsistent model')
  self.rho=self.rho.clip(0,1)
  self.F={k:np.array(v,float) for k,v in x['forces_N'].items()}
  check(bool(self.F) and all(v.shape==(len(self.free),) and np.isfinite(v).all() for v in self.F.values()),'load dimensions')
  self.N={k:self.k*(self.B@self.lu.solve(f)) for k,f in self.F.items()}
 def factor(self,k):return splu((self.B.T@diags(k)@self.B).tocsc())
 def response(self,f,member=None,d=0.):
  k=self.k.copy()
  if member is not None:
   check(1<=member<=len(k) and 0<=d<1,'invalid effective update')
   k[member-1]*=1-d
  U=self.factor(k).solve(np.asarray(f,float))
  return U,(k[:,None] if U.ndim>1 else k)*(self.B@U)
 def channels(self,rows):
  keys=mask(rows);check(len(keys)>0 and len(set(k[:4] for k in keys))==len(keys),'duplicate or missing measurement')
  idx={b:a for a,b in enumerate(self.free)}
  X=[];Y=[]
  for (l,kind,id1,axis,unit,sig),z in zip(keys,rows):
   check(l in self.N and np.isfinite(sig) and sig>0,'load or standard deviation')
   if kind=='node':
    check(axis in ['X','Y','Z'] and unit=='um','node units must be um')
    pos=3*(id1-1)+'XYZ'.index(axis);check(pos in idx,'fixed/nonexistent DOF')
    v=self.V[idx[pos]]
   else:
    check(kind=='strain' and unit=='ue' and axis=='axial' and 1<=id1<=len(self.k),'strain fields')
    v=(self.B[id1-1]@self.V).ravel()/self.L[id1-1]
   X.append(v*self.N[l]*1e6/(math.sqrt(2)*sig))
   Y.append((float(z['current'])-float(z['healthy']))/(math.sqrt(2)*sig))
  check(np.isfinite(Y).all(),'missing paired frame')
  return Model(np.array(X).T,self.rho,self.role),np.array(Y)
def supplementary(s,rows,X,candidates,cs):
 # Different budgets remain separate. Maximize worst incremental squared
 # separation of the leading hypothesis from alternatives, and from healthy.
 if not len(candidates):return []
 v=s.V[:,candidates];tests=list(dict.fromkeys(r['load'] for r in rows))
 old=set(k[:4] for k in mask(rows));sd=np.median([float(r['sd_frame']) for r in rows if r['kind']=='node'] or [1.25])
 eps=np.median([float(r['sd_frame']) for r in rows if r['kind']=='strain'] or [1.])
 F=s.free;scores=[]
 node_rows=[t for t in rows if t['kind']=='node']
 pairs={(int(t.get('n_healthy',1)),int(t.get('n_current',1))) for t in node_rows}
 # Reuse a homogeneous per-load frame schedule, otherwise quote an equivalent pair.
 nh,nc=next(iter(pairs)) if len(pairs)==1 else (1,1)
 def contrast(u):return np.c_[u[:,0],u[:,1:]-u[:,0,None]]**2
 P=np.array([s.N[l][candidates]*cs for l in tests])
 available=sorted({f//3 for f in F if all(3*(f//3)+i in F for i in range(3))})
 v3=np.array([np.searchsorted(F,3*j+np.arange(3)) for j in available],int)
 valid=np.array([all((l,'node',j+1,a) not in old for l in tests for a in 'XYZ') for j in available],bool)
 if valid.any():
  z=sum(contrast(v*forces*1e6/(math.sqrt(2)*sd))[v3].sum(1) for forces in P)
  gain=z.min(1);gain[~valid]=-1;j=gain.argmax()
  scores.append(dict(type='new_XYZ_station',node1=available[j]+1,loads=tests,cost=3*(nh+nc)*len(tests),sd_um=sd,gain_D2=gain[j]))
 ids=np.where(s.role=='lower_chord')[0];vs=(s.B[ids]@v)/s.L[ids,None]
 gain=sum(contrast(vs*f*1e6/(math.sqrt(2)*eps)) for f in P).min(1)
 for j,h in enumerate(ids):
  if any((l,'strain',h+1,'axial') in old for l in tests):gain[j]=-1
 if gain.max()>=0:
  j=gain.argmax();scores.append(dict(type='new_lower_strain',member1=ids[j]+1,loads=tests,cost=2*len(tests),sd_ue=eps,gain_D2=gain[j]))
 if valid.any() and (nh,nc)!=(1,1):scores[0].update(n_healthy=nh,n_current=nc,raw_sd_um=sd/math.sqrt((1/nh+1/nc)/2))
 other=[];mask0=[dict(r) for r in rows if r['load']==tests[0]]
 for l in s.N:
  if l in tests:continue
  a,_=s.channels([dict(q,load=l) for q in mask0])
  z=contrast(a.T[candidates].T*cs).sum(0).min()
  other.append(dict(type='new_load_first_mask',load=l,cost=reading_count(mask0),gain_D2=z))
 if other:scores.append(max(other,key=lambda q:q['gain_D2']))
 return scores
def infer(s,model,rows,cal,*,supplement=True,method='B'):
 check(cal.get('method','B')==method,'wrong calibration family')
 check(fingerprint(model,rows)==cal['fingerprint'],'model, channel order or precision changed; recalibrate')
 arch,y=s.channels(rows);pr=arch.score(y,method='B',return_moments=False)
 out=release(pr,float(cal['alarm']),float(cal['strict']))
 res=dict(score=pr['score'],alarm_threshold=cal['alarm'],write_threshold=cal['strict'],alarm=out['alarm'],readings=reading_count(rows),suspects=[],write_member1=out['write'],d_write=out['d_hat'],decision='update' if out['write'] else 'inspect' if out['alarm'] else 'retain',next_tests=[])
 inds=np.array(out['issued'],int)-1
 if out['alarm'] and len(inds)<min(3,len(pr['logw'])):
  res['unresolved_boundary_size']=len(next(g for g in pr['groups'] if g[0] not in out['issued']))
 if not len(inds):
  res['note']='Alarm but unresolved tie' if out['alarm'] else 'No alarm. Damage cannot be excluded.'
  return res
 cs=[];pr0=np.exp(pr['logw']-pr['log_norm'])
 for j in inds:
  h=arch.s[j];b=arch.T[j]@y;r=s.rho[j];lo=arch.lo[j];hi=arch.hi[j]
  if h>0:
   loc=b/h**2;c=np.clip(loc,lo,hi);z=truncnorm.ppf([.025,.975],(lo-loc)*h,(hi-loc)*h,loc=loc,scale=1/h)
   interval=z/(1+r*z);dm=c/(1+r*c)
  else:c=lo;dm=None;interval=None
  cs.append(c)
  res['suspects'].append(dict(member1=j+1,ends1=s.c[j]+1,role=s.role[j],mass_given_single=pr0[j],estimate=dm,conditional95=interval))
 res['mass_outside_list']=max(0.,1-pr0[inds].sum())
 if supplement:res['next_tests']=supplementary(s,rows,arch,inds,np.array(cs))
 res['note']='Conditional on one affected member and the specified prior. Review boundaries, load repeatability, and costs before use.'
 return res
def calibrate_only(s,model,rows,n,seed):
 check(n>=200,'at least 200 calibration draws')
 # Ignore frame values. A blank template must be sufficient for synthetic calibration.
 a,_=s.channels([dict(q,healthy=0.,current=0.) for q in rows]);rg=np.random.default_rng(seed);scores=[]
 for _ in range(n):scores.append(a.score(rg.standard_normal(a.shape),return_moments=False)['score'])
 return dict(fingerprint=fingerprint(model,rows),alarm=calibrate(scores,.04)['tau'],strict=calibrate(scores,.005)['tau'],n=n,seed=seed,scope='single design, simulated independent Gaussian healthy pairs')
def main():
 parser=argparse.ArgumentParser();parser.add_argument('command',choices=('infer','calibrate'));parser.add_argument('directory',type=Path);parser.add_argument('--out',type=Path);parser.add_argument('--n',type=int,default=10000);parser.add_argument('--seed',type=int,default=72601)
 a=parser.parse_args();r=a.directory;model=read(r/'model.json');rows=csv_in(r/'readings.csv');s=Structure(model)
 if a.command=='infer':out=infer(s,model,rows,read(r/'calibration.json'))
 else:
  check(a.n>=200,'at least 200 to distinguish the two empirical quantiles')
  out=calibrate_only(s,model,rows,a.n,a.seed)
 if a.out:save(a.out,out)
 else:print(json.dumps(out,ensure_ascii=False,indent=2,default=lambda v:v.tolist(),allow_nan=False))
if __name__=='__main__':main()

