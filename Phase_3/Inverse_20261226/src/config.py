"""A channel is addressed by the same physical row for every arm. SI."""
from base import *
def config(M,spec):
 s=NS(**dict(arm='R',pct=35,axes='XYZ',sd=1.25,eps=1.,prior='B',project='',shift='',**{}))
 for k,v in spec.items():setattr(s,k,v)
 g=int(M.g); arm=s.arm
 n=len(M.z);p=(n*s.pct+99)//100
 order=np.arange(n);ld=[0,1];scale=[1.,1.];de=[];me=[]
 if arm in ('P_opt','P','J','JS','JG','L','JE'):
  h=readj(OUT/f'models/layout{g}.json')
  if arm=='P_opt':order=np.asarray(h['orderP'])
  elif arm!='L':order=np.asarray(h['orderJ'])
  if arm not in ('P_opt','P'):ld[1]=h['j']
  if arm=='JE':scale[1]=h['escale']
  if arm in ('JS','JG'):
   de,me,_,_=zip(*h['sub'][arm[1]][:spec.get('mix',4)])
 if arm in ('Tcut','TY'):p=2*p//3
 if arm in ('TY','TYplus'):ld.append(2);scale.append(1.)
 if arm=='ONE':ld=[0];scale=[1.]
 if arm=='REPEAT':ld=[0,1,0,1];scale=[1.]*4
 if arm=='Xonly':ld=[1];scale=[1.]
 rows=M.xyz[order[:p]][:,[('XYZ'.index(v)) for v in s.axes]].ravel()
 if len(de):rows=rows[~np.isin(rows,de)]
 me=np.array(me,int);cols=np.r_[rows,len(M.free)+me]
 if arm=='FULL':rows=cols=np.arange(len(M.free))
 sig=np.r_[np.full(len(rows),s.sd*1e-6),np.full(len(me),s.eps*1e-6)]
 cost=len(ld)*2*len(cols)
 assert len(np.unique(cols))==len(cols)
 if arm in ('JS','JG','J','P_opt','L','P','JE'):assert cost==2*len(ld)*p*len(s.axes)
 return NS(s=s,ld=np.array(ld),scale=np.array(scale),p=p,rows=rows,me=me,cols=cols,sig=sig,cost=cost)
def H(M,c,X):
 return np.vstack((X[c.rows],strain(M,c.me,X))) if len(c.me) else X[c.rows]
def template(M,c):
 V=H(M,c,M.V)/c.sig[:,None]/np.sqrt(2)
 return np.ascontiguousarray((M.N[:,c.ld,None]*c.scale[None,:,None]*V.T[:,None,:]).reshape(len(M.c),-1))
def maskrecord(M,c):
 return dict(g=int(M.g),station_count=c.p,eligible=len(M.z),load=[str(v) for v in M.load[c.ld]],scale=c.scale.tolist(),nodes1=(M.free[c.rows]//3+1).tolist(),directions=''.join('XYZ'[i%3] for i in M.free[c.rows]),strain_members1=(c.me+1).tolist(),reference_readings=c.cost//2,current_readings=c.cost//2,load_cycles=2*len(c.ld),raw_cost=c.cost,frame_sd_um=c.s.sd,frame_sd_ue=c.s.eps,order='load then displacement then strain, identical for each frame',F_sha=tag(M.F[:,c.ld]*c.scale),row_sha=tag(c.cols),spec=vars(c.s))
def project(X,Q):
 return X-(X@Q)@Q.T if Q is not None else X
def signal(M,c,t,d,alt=None):
 t=t.clip(0)
 if alt is None:
  return (H(M,c,M.V[:,t]).T[:,None,:]*(M.N[t][:,c.ld]*c.scale*(d/(1-d*M.rho[t]))[:,None])[:,:,None]/c.sig/np.sqrt(2)).reshape(len(d),-1)
 return alt(M,c,t,d)
