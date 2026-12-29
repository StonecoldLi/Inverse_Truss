"""B. SI equilibrium basis. Parameter units: force error in percent, temperature in K, settlement in micrometres."""
from core import *
from design import *
def layouts():
 out=[]
 for g in anchors:
  if g==100:d=next(i for i in J(L/'Amin.json')['designs'] if i['compare']=='disjoint')
  else:d=J(R/f'pilot/G{g}_P50_s1.25_XYZ_k4_r4.json')['main']
  m,s,l,P,axes,sig,r=parse(d);z=Design(m,P,sig,axes,r)
  ss=greedy(z.A*z.B[l].sum(0),z.w,max(6,len(s)*2),seed=s)
  for tag,site in [('lean',s),('plus',ss)]:out.append(dict(key=f'G{g}_{tag}',tier=tag,**z.asdict(site,l)))
 return out
def frozen(g,tier='plus'):
 return pick(J(L/'B_layouts.json'),g=g,tier=tier)
def setting(d):
 m,s,l,P,axes,sig,r=parse(d)
 M=model(d['g']);q=len(l);p=findrows(m,s,axes);h=len(p);n=q*h
 # Parameter order: q force scales (percentage points), T0, Tg, vertical supports, Tu(time).
 iz=np.flatnonzero(M.fixed%3==2);nz=len(iz);k=q+2+nz+1;ids=np.arange(q,q+2+nz)
 names=[f'dF{i+1}_pct' for i in range(q)]+['T_K','G_K']+[f'z{int(f//3)+1}_um'for f in M.fixed[iz]]+['slope_K']
 tau=np.r_[np.full(q,.05),.05,.05,np.full(nz,2.),.05]
 a=(np.arange(q)-(q-1)/2)*2/(q-1)
 grad=(M.role=='upper_chord').astype(float)-(M.role=='lower_chord')
 temp=12.e-6*M.L[:,None]*np.stack([np.ones(M.m),grad],axis=1)
 U0,N0=direct(M,forces(m,l,d['down_kN']))
 S=np.zeros((len(M.fixed),nz+2));S[iz,np.arange(nz)+2]=1.e-6
 therm=np.pad(temp,((0,0),(0,nz)))
 U,Z=direct(M,np.zeros((len(M.free),nz+2)),thermal=therm,support=S)
 delta=sig*np.sqrt(2/r)*1.e-6
 Ld=np.zeros((q,h,k));Jx=np.zeros((M.m,q,k))
 for t in range(q):
  Ld[t,:,t]=U0[p,t]*.01
  Ld[t,:,q:-1]=U[p]
  Ld[t,:,-1]=a[t]*U[p,0]
  Jx[:,t,t]=.01*N0[:,t]
  Jx[:,t,q:-1]=Z
  Jx[:,t,-1]=a[t]*Z[:,0]
 A=Ld.reshape(n,k)/delta
 V=M.V[p].T/delta
 T0=(N0[:,:,None]*V[:,None,:]).reshape(M.m,n)
 assert np.max(abs(T0-fullT(m,s,l,P,axes,sig,r,d['down_kN'])))<1e-7
 return NS(M=M,m=m,d=d,s=s,l=l,p=p,P=P,q=q,h=h,n=n,k=k,nz=nz,iz=iz,a=a,grad=grad,tau=tau,names=names,temp=temp,
           delta=delta,A=A,V=V,Jx=Jx,N0=N0,U0=U0,T0=T0)
def verify(z,number=64):
 M=z.M;gen=rng(777,z.d['g']);d=z.d
 maxerr=np.zeros(3)
 for t in range(number):
  u=gen.normal(size=z.k);u[:z.q]*=.5;u[z.q+2:-1]*=45
  ix=gen.integers(M.m);a=gen.uniform(.10,.25)
  S=np.zeros((len(M.fixed),z.q));S[z.iz]=u[z.q+2:-1,None]*1.e-6
  temp=z.temp[:,0,None]*(u[z.q]+z.a*u[-1])[None,:]+z.temp[:,1,None]*u[z.q+1]
  F=forces(z.m,z.l,np.asarray(d['down_kN'])*(1+.01*u[:z.q]))
  U,N=direct(M,F,thermal=temp,support=S)
  Ud,Nd=direct(M,F,[ix],[a],thermal=temp,support=S)
  n=z.N0[ix]+z.Jx[ix]@u;c=a/(1-M.rho[ix]*a)
  y=(z.A@u).reshape(z.q,z.h)+c*n[:,None]*z.V[ix][None,:]
  err=[np.max(abs(n-N[ix])),np.max(abs((U-z.U0)[z.p].T/z.delta-(z.A@u).reshape(z.q,z.h))),np.max(abs((Ud-z.U0)[z.p].T/z.delta-y))]
  maxerr=np.maximum(maxerr,err)
 assert np.max(maxerr)<1e-5,maxerr
 return dict(key=d['key'],n=number,Nerr_N=maxerr[0],clean_Zmax=maxerr[1],damaged_Zmax=maxerr[2])
scenarios=('clean','force','temp','support','all','drift')
def cases(z,n,pop,scenario,part):
 # Same noise, member, severity and active disturbance values across comparable scenarios and tiers per g.
 # Draw a common block width for both tiers to preserve identical noise on shared stations.
 g=z.d['g'];gen=rng(932,pop,g,part)
 phi=np.zeros((n,z.k));h=z.q
 def signed(lo,hi,k):return gen.uniform(lo,hi,(n,k))*gen.choice([-1.,1.],(n,k))
 phi[:,:h]=signed(.1,.5,h)
 phi[:,h:h+1]=signed(.25,1.25,1);phi[:,h+1:h+2]=signed(.15,.65,1)
 phi[np.arange(n),h+2+gen.integers(z.nz,size=n)]=signed(20,100,1).ravel()
 phi[:,-1]=signed(.10,.35,1).ravel()
 if scenario=='clean':phi[:]=0
 elif scenario=='force':phi[:,h:]=0
 elif scenario=='temp':phi[:,:h]=0;phi[:,h+2:]=0
 elif scenario=='support':phi[:,:h+2]=0;phi[:,-1]=0
 elif scenario=='all':phi[:,-1]=0
 else:assert scenario=='drift'
 i=gen.choice(len(z.m.w),size=n,p=z.m.w);d=gen.uniform(.10,.25,size=n)
 if part!=2:d[:]=0
 return NS(i=i,d=d,phi=phi)
def obs(z,t,pop,part,batch=512):
 g=z.d['g']
 # Independent standardized errors for each of four loads, then separate auxiliary errors.
 ey=[rng(933,pop,g,part,j)for j in range(z.q)];eg=rng(934,pop,g,part);width=z.noise_width if hasattr(z,'noise_width') else frozen(g,'plus')['p']*3
 for a in range(0,len(t.d),batch):
  ix=slice(a,a+batch);i=t.i[ix];d=t.d[ix];ph=t.phi[ix];c=d/(1-z.m.rho[i]*d)
  n=z.N0[i]+np.einsum('iqk,ik->iq',z.Jx[i],ph)
  noise=np.concatenate([e.standard_normal((len(d),width))[:,:z.h]for e in ey],axis=1)
  y=noise+ph@z.A.T+((n*c[:,None])[:,:,None]*z.V[i,None,:]).reshape(len(i),z.n)
  aux=ph+eg.standard_normal((len(i),z.k))*z.tau
  yield y,aux
if __name__=='__main__':
 if not (L/'B_layouts.json').exists():dum(L/'B_layouts.json',layouts())
 out=[]
 for d in J(L/'B_layouts.json'):
  z=setting(d);out.append(verify(z));print(out[-1])
 tab(K/'B_完整刚度检验.csv',out)

