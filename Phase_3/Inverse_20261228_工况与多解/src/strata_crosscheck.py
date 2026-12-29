"""Independent dense reassembly, inverse-mapping and probability checks for B22.
Uses raw coordinates, floating SI and the prescribed noise. No latent likelihood solver used here.
"""
from core import *
from scipy.special import xlogy,ndtri
from scipy.optimize import brentq
def assemble(s,l):
 m=base_model(100)
 free=m.free;fixed=np.setdiff1d(np.arange(m.x.size),free)
 G=np.zeros((75,m.x.size));k=np.zeros(75)
 for i,(a,b)in enumerate(m.c):
  v=m.x[b]-m.x[a];L=np.linalg.norm(v)
  G[i,3*a:3*a+3]=-v/L;G[i,3*b:3*b+3]=v/L
  k[i]=m.E[i]*m.A[i]/L
 def solve(a,force,S):
  B=G[:,free];gi=G[:,fixed]@S
  u=np.linalg.solve(B.T@(a[:,None]*B),force-B.T@(a[:,None]*gi))
  return u,a[:,None]*(B@u+gi)
 b=G[:,free];K0=b.T@(k[:,None]*b)
 H=np.linalg.solve(K0,b.T);rho=k*(H.T*b).sum(1)
 load=np.zeros((m.x.size,8));load[np.array(l)*3-1,np.arange(8)]=-9950.
 poses=np.ravel(3*(np.array(s)[:,None]-1)+np.arange(3))
 site=np.searchsorted(free,poses);assert np.array_equal(free[site],poses)
 delta=1.e-6*1.375*math.sqrt(2*(1.+.1*7)/8)
 S=np.zeros((len(fixed),4));S[fixed%3==2]=np.eye(4)*1.e-6
 u0,N=solve(k,load[free],S@np.zeros((4,8)))
 z,J=solve(k,np.zeros((len(free),4)),S)
 A=np.r_[np.tile(z[site]/delta,(8,1)),np.eye(4)*.5]
 y=H[site]/delta
 t=np.vstack([y*line for line in N.T]+[np.zeros((4,75))])
 r=np.vstack([y]*8+[np.zeros((4,75))])
 h=np.linalg.lstsq(A,t,rcond=1.e-13)[0];e=np.linalg.lstsq(A,r,rcond=1.e-13)[0]
 return NS(**locals())
def readids(a):return [int(n)for n in a.split()]
def check_equilibrium(z,seed):
 r=rng(862,seed);items=[]
 for i in range(75):
  d=r.uniform(.1,.15);u=r.choice([-1.,1.],4)*r.uniform(20.,100.,4)
  k=z.k.copy();k[i]*=1.-d
  U,N=z.solve(k,z.load[z.free],np.repeat((z.S@u[:,None]),8,1))
  x=np.r_[((U-z.u0)[z.site]/z.delta).T.ravel(),u*.5]
  c=d/(1-d*z.rho[i])
  G=np.eye(4)+c*np.outer(z.e[:,i],z.J[i]);y=G@u+c*z.h[:,i]
  w=np.linalg.solve(G,y-c*z.h[:,i])
  J=np.linalg.det(G)
  x1=z.A@y+c*(z.t[:,i]-z.A@z.h[:,i]+(z.r[:,i]-z.A@z.e[:,i])*(z.J[i]@w))
  err=np.abs(x1-x).max()
  items.append(dict(member1=i+1,d=d,jac=J,jacerr=abs(J-1.-c*z.J[i]@z.e[:,i]),inv_um=np.max(abs(u-w)),normerr=err))
 assert max(i['normerr'] for i in items)<1.e-6 and min(q['jac']for q in items)>.9
 return items
def check_mean(z,row):
 n=int(row['n']);pop=int(row['pop']);N=8192;w=np.zeros(75)
 for k,role in zip(('mixU','mixL','mixW'),('upper_chord','lower_chord','web')):
  g=z.m.role==role;w[g]=float(row[k])/g.sum()
 assert abs(w.sum()-1.)<1.e-13 and n%N==0
 charge=float(row['charge']);acc=0.
 x0=z.t-z.A@z.h;x1=z.r-z.A@z.e
 a=(x0*x0).sum(0);b=(x0*x1).sum(0);g=(x1*x1).sum(0)
 for p in range(n//N):
  gen=rng(4841,pop,p)
  y=gen.uniform(20,100,(N,4))*gen.choice([-1.,1.],size=(N,4));eps=gen.normal(size=(N,76));frac=gen.random(N)
  s0=eps@x0;s1=eps@x1
  total=0.
  for j in range(3):
   c=1/(1/(.1+.05*(frac[:,None]+j)/3)-z.rho)
   c1=c/(1+c*np.diag(z.J@z.e))
   v=y@z.J.T-c*np.diag(z.J@z.h)
   u=[y[:,k,None]-c*z.h[k]-v*c1*z.e[k]for k in range(4)]
   ok=np.logical_and.reduce([(abs(f)>20)&(abs(f)<100)for f in u])
   lam=sum(q*z.J[:,k]for k,q in enumerate(u))
   lr=c*(s0+lam*s1)-c**2*(a/2+b*lam+g*lam**2/2)
   total+=np.where(ok,np.exp(np.minimum(lr,30))*c1/c,0.)@w
  acc+=np.minimum(total/3,charge).sum()/n
 diff=abs(acc-float(row['mean']))
 assert diff<1.e-8,(diff,row)
 return dict(id_design=row['id_design'],round=row['round'],n=n,mean=float(row['mean']),direct_mean=acc,err=diff)
def main():
 hist=rows(K/'B22_三站支座逐轮.csv');final=rows(K/'B22_三站支座上界.csv')
 interval=[];physical=[];check=[]
 assert len(final)==8219
 active={t['id_design'] for t in final};fixed={}
 for r in sorted({int(x['round']) for x in hist}):
  block=[a for a in hist if int(a['round'])==r]
  ids={t['id_design']for t in block};assert ids==active and len(ids)==len(block)
  for a in block:
   n=int(a['n']);b=float(a['charge']);p=float(a['mean'])/b
   h=lambda q:p*math.log(p/q)+(1-p)*math.log((1-p)/(1-q))-math.log(8219*5/.005)/n
   q=brentq(h,1.e-60,p,xtol=1.e-15)
   ub=1+.05*b-b*q+1.e-7
   assert abs(ub-float(a['upper']))<1.e-11
   assert int(a['excluded'])==int(ub<.7999999)
   interval.append(abs(ub-float(a['upper'])))
   fixed[a['id_design']]=min(fixed.get(a['id_design'],2),ub)
  active={u['id_design']for u in block if u['excluded']=='0'}
  chosen=sorted(block,key=lambda x:-float(x['upper']))[:3]
  for k,rec in enumerate(chosen):
   z=assemble(readids(rec['stations']),readids(rec['loads']))
   physical.extend(dict(id_design=rec['id_design'],round=r,**v) for v in check_equilibrium(z,r*100+k))
   if k==0 or int(rec['n'])<=65536:check.append(check_mean(z,rec))
  print('checked',r,len(block),len(active),len(check),flush=True)
 for u in final:assert abs(fixed[u['id_design']]-float(u['upper']))<1.e-11
 tab(K/'B22_三站平衡重组.csv',physical);tab(K/'B22_密度积分复核.csv',check)
 s=dict(n_bounds=len(hist),max_bound_error=max(interval),assemblies=len(physical),max_x_err=max(r['normerr']for r in physical),
        max_integral_error=max(r['err']for r in check),max_upper=max(fixed.values()),remaining=len(active))
 dum(K/'B22_三站独立核查.json',s);print(s)
if __name__=='__main__':main()
