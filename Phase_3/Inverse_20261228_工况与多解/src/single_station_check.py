"""Independent dense element assembly and positive Gauss integration of scores for the matched one-station supplement."""
from pathlib import Path
from core import J,tab,digest,dum,ROOT
import argparse,math,numpy as np
from scipy.special import logsumexp,roots_legendre,bdtr,betainc
from scipy.stats import binom
from single_station_grade import check,BASE
from design import templ
import csv
def dense(plan):
 with np.load(ROOT/'input/G100.npz')as m:
  x=m['x'];c=m['c'];free=m['free'];EA=m['E']*m['A'];role=m['role']
 diff=x[c[:,1]]-x[c[:,0]];length=np.linalg.norm(diff,axis=1)
 V=np.zeros((75,x.size))
 for i,ends in enumerate(c):
  for sign,node in zip([-1,1],ends):V[i,3*node:3*node+3]=sign*diff[i]/length[i]
 V=V[:,free]
 elem=np.einsum('m,mi,mj->mij',EA/length,V,V)
 K=np.sum(elem,axis=0)
 rho=np.diag((V@np.linalg.solve(K,V.T)))*(EA/length)
 L=plan['designs'][1]['load_nodes1'];C=[L.index(x)for x in plan['designs'][0]['load_nodes1']]
 F=np.zeros((x.size,len(L)))
 for i,j in enumerate(L):F[3*(j-1)+2,i]=-1.e4
 F=F[free,:];s=[list(free).index(i) for i in (33,34,35)]
 U=np.linalg.solve(K,F);stat=[];h=np.empty((75,len(L),3))
 def direct(j,d):
  A=K-d*elem[j];W=np.linalg.solve(A,F)
  return ((W-U)[s].T*1e6),float(abs(A@W-F).max())
 for j in range(75):
  resp,e=direct(j,.175)
  h[j]=resp*(1/.175-rho[j]);errors=[e];err=0.
  for d in [.10,.25]:
   dx,e=direct(j,d);errors.append(e);err=max(err,float(abs(dx-h[j]/(1./d-rho[j])).max()))
  stat.append(dict(member1=j+1,role=role[j],max_balance_N=max(errors),endpoint_max_um=err))
 assert max(r['max_balance_N']for r in stat)<1e-7 and max(r['endpoint_max_um'] for r in stat)<1.e-7
 T=[h[:,C].reshape(75,12),h.reshape(75,24)]
 for i,d in enumerate(plan['designs']):
  ref=templ(d)*1.25*np.sqrt(2/d['r'])
  assert np.max(abs(T[i]-ref))<1e-7
  for j,a in enumerate(stat):a['max_k'+str(d['k'])+'_um']=np.max(abs(T[i][j]-ref[j]))
 weights=np.array([1/(3*(role==q).sum())for q in role])
 return C,rho,T,weights,direct,stat
def solve(Y,T,rho,w,order):
 x,gw=roots_legendre(order)
 lo=1/(10-rho);hi=1/(4-rho)
 grid=((hi-lo)[:,None]*x+(hi+lo)[:,None])/2
 lp=(Y@T.T)[:,:,None]*grid-.5*np.sum(T*T,1)[:,None]*grid**2
 val=logsumexp(lp+np.log(gw*.5),axis=2)+np.log(w)
 pos=np.argsort(-val,kind='stable')[:,:4]
 z=np.take_along_axis(val,pos,axis=1)
 size=np.max(((z[:,:3]-z[:,1:])>1.e-8)*[1,2,3],axis=1)
 return logsumexp(z[:,:3],axis=1),np.where(np.arange(3)<size[:,None],pos[:,:3]+1,0)
def loadrows(p):
 with p.open(encoding='utf-8-sig',newline='')as fp:return list(csv.DictReader(fp))
def audit(folder,results,save):
 p,names=check(folder);common,rho,T,w,direct,stat=dense(p)
 n=16;checks=[]
 def generator(*args):
  return np.random.default_rng([20261228,p['main'],*args])
 with np.load(folder/'calibration.npz')as ca:
  bias=ca['threshold'];caS=ca['stat'][:n]
 for phase in range(5):
  gen=generator(phase,100)
  if phase==2:
   ids=gen.choice(75,p['population'],p=w)[:n];d=gen.uniform(.1,.25,n)
  elif phase==3:
   ids=gen.permutation(np.repeat(np.arange(75,dtype=np.int16),p['permember']))[:n];d=gen.uniform(.1,.25,n)
  elif phase==4:ids=np.full(n,37);d=np.full(n,.175)
  else:ids=np.zeros(n,dtype=int);d=np.zeros(n)
  if phase:
   with np.load(folder/f'action{phase}.npz',allow_pickle=False)as dat:
    aS=dat['score'][:n].copy();aN=dat['names'][:n].copy();aA=dat['alarm'][:n].copy()
  raw=np.array([direct(j,dd)[0] for j,dd in zip(ids,d)])
  noise=generator(phase,201);batch=p['batch']
  early=noise.normal(size=(batch,8,3))[:n]
  late=noise.normal(size=(batch,4,3))[:n]
  shock=noise.normal(size=(batch,8,3))[:n]
  for u,rule in enumerate(names):
   mode=rule[0];k=int(rule[1]);r=64//k
   if not phase and mode!='R':continue
   eta=0 if mode=='I' else .10
   # Sum raw means on the shared and additional blocks before forming a difference.
   def raw_noise(x,s):return 1.25*np.sqrt(2)*(np.sqrt((1-eta)/8)*x+np.sqrt(eta)*s)
   first=raw_noise(early,shock)
   if k==8:signal=raw;err=first
   else:signal=raw[:,common];err=(first[:,common]+raw_noise(late,shock[:,common]))/2
   sd=1.25*np.sqrt(2/r)*np.sqrt(1+(r-1)*(.1 if mode=='R'else 0))
   y=(signal+err).reshape(n,-1)/sd;tpl=T[0 if k==4 else 1]/sd
   a,an=solve(y,tpl,rho,w,160);b,bn=solve(y,tpl,rho,w,320)
   ref=aS[:,u]if phase else caS[:,int(k==8)]
   assert np.max(abs(a-b))<1.e-7 and np.max(abs(b-ref))<1.e-7,(rule,max(abs(a-b)),max(abs(b-ref)))
   if phase:
    yes=b>bias[u];bn[~yes]=0
    assert np.array_equal(yes,aA[:,u]) and np.array_equal(bn,aN[:,u])
   for i in range(n):
    checks.append(dict(phase=phase,row0=i,method=rule,stored=ref[i],direct=b[i],delta_abs=abs(b[i]-ref[i]),quadrature_abs=abs(a[i]-b[i]),decision_and_list='calibration'if not phase else 'matched'))
 # A competing rod spans the straight segment between its two directly solved endpoints.
 # Check one-based labels against this segment search, independently of the analytical coefficients.
 da=loadrows(results/'diagnostic.csv');close=[];amb=0
 solutions={d:np.array([direct(j,d)[0]for j in range(75)])for d in (.1,.175,.25)}
 for u in ('I4','I8','R4','R8'):
  k=int(u[1]);s=1.25*np.sqrt(2*(1+(64//k-1)*(.10 if u[0]=='R'else 0))/(64//k))
  L=common if k==4 else list(range(8))
  a,v,b=[solutions[d][:,L,:].reshape(75,-1)/s for d in (.1,.175,.25)]
  seg=b-a
  for r in (x for x in da if x['method']==u):
   j=int(r['member1'])-1;y=int(r['near_member1'])-1
   assert 0<=j<75 and 0<=y<75 and j!=y
   d=v[j]-a;w=np.sum(d*seg,axis=1)/np.maximum(np.sum(seg*seg,axis=1),1e-200)
   dis=np.linalg.norm(d-np.clip(w,0,1)[:,None]*seg,axis=1);dis[j]=np.inf
   assert dis[y]<=dis.min()+1.e-7,(u,j+1,y+1,dis.argmin()+1)
   amb+=int(np.sum(dis<=dis.min()+1.e-7)>1)
   close.append(max(abs(dis[y]-float(r['separation'])),abs(np.linalg.norm(v[j])-float(r['signal_norm']))))
 assert len(close)==300 and max(close)<1.e-7
 # Independent reconstruction of reported intervals from successes and denominators.
 rows=loadrows(results/'conditional.csv');pairs=loadrows(results/'paired.csv');errors=[]
 for data,fields in [(rows,[('success','')]),(pairs,[('gain','gain_'),('loss','loss_')])]:
  n0=np.array([int(i['n'])for i in data])
  for field,prefix in fields:
   h=np.array([int(i[field])for i in data]);a=np.array([float(i[prefix+'lo'])for i in data]);b=np.array([float(i[prefix+'hi'])for i in data]);tail=.05/7260
   # Symmetry of beta inversion, evaluated in the opposite direction to the grade script.
   ll=beta_rebuild(h,n0,tail);uu=1.-beta_rebuild(n0-h,n0,tail)
   errors.extend(np.maximum(abs(a-ll),abs(b-uu)))
 assert len(errors)==3630 and max(errors)<2.e-12 and len(checks)==416
 save.mkdir(exist_ok=False,parents=True)
 tab(save/'dense.csv',stat);tab(save/'score.csv',checks)
 qc=dict(assemblies=225,additional_endpoint_and_midpoint_solves=225,nearest_rows=len(close),nonunique_at_1e_7=amb,max_diagnostic_error=max(close),max_balance_N=max(r['max_balance_N']for r in stat),max_endpoint_um=max(r['endpoint_max_um']for r in stat),
   max_raw_template_um=max(max(r['max_k4_um'],r['max_k8_um'])for r in stat),scores=len(checks),
   max_score_error=max(r['delta_abs']for r in checks),max_quadrature_error=max(r['quadrature_abs']for r in checks),
   decisions=sum(t['decision_and_list']=='matched'for t in checks),intervals=len(errors),max_interval_difference=max(errors))
 dum(save/'checks.json',qc);print(qc)
def beta_rebuild(h,n,tail):
 # Invert exact binomial survival by bisection to within double precision.
 l=np.zeros(len(h));u=np.ones(len(h))
 for i in range(59):
  c=(l+u)/2.;left=binom.sf(h-1,n,c)<tail;l=np.where(left,c,l);u=np.where(left,u,c)
 return np.where(h==0,0.,(l+u)/2)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--sealed',type=Path,required=True);ap.add_argument('--tables',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 a=ap.parse_args();audit(a.sealed,a.tables,a.out)

