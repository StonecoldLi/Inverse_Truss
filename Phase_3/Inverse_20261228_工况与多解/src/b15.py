"""Check displacement and nominal stress budgets for simultaneous load, thermal and single support changes."""
from core import *
from conditions import frozen
from ccases import basis,heldout
def setup(M):
 iz=np.flatnonzero(M.fixed%3==2);nf=len(iz)+2
 t=np.zeros((M.m,nf));t[:,0]=12.e-6*M.L
 t[:,1]=t[:,0]*((M.role=='upper_chord').astype(int)-(M.role=='lower_chord'))
 v=np.zeros((len(M.fixed),nf));v[iz,np.arange(nf-2)+2]=1.e-6
 U,N=direct(M,np.zeros((len(M.free),nf)),thermal=t,support=v)
 w=np.sqrt(M.k);W=M.V*w
 P=w[:,None]*(M.B@W)
 assert np.max(abs(P-P.T))<1.e-10 and np.max(abs(P@P-P))<1.e-9
 return NS(m=M,t=t,v=v,U=U,N=N,iz=iz,w=w,W=W,Q=P-np.eye(M.m))
def abs_env(A,tmax):
 return np.abs(A[:,0])*tmax+.65*np.abs(A[:,1])+100*np.abs(A[:,2:]).max(1)
def top(A,c):
 return np.sqrt(np.partition(A*A,-c,axis=1)[:,-c:].sum(1))
def uniform(z,F,title,c,env=0.):
 m=z.m;u,n=direct(m,F)
 def ab(a,b):
  return abs(a)*1.005+abs_env(b,env)[:,None]if env else abs(a)
 au,an=ab(u,z.U),ab(n,z.N);w=z.w
 force=top(an.T/w,c)
 up=(au+np.outer(top(z.W,c),force)/3)*1.e3
 sn=(an+np.outer(top(z.Q,c)*w,force)/3)/m.A[:,None]/1.e6
 a=max(float(up.max()),.10 if env else 0.)
 return dict(g=m.g,title=title,changes=c,k=F.shape[1],T_K=env,displ_mm=a,stress_MPa=sn.max(),within=int(a<=8. and sn.max()<=80.),
    location1=np.argmax(up.max(0))+1,component0=m.free[up.max(1).argmax()],stress_index1=np.argmax(sn.max(0))+1,stress_member1=sn.max(1).argmax()+1)
def verify(z,n=96):
 m=z.m;g=rng(2260,m.g);check=[];x=m.Nsite
 f=forces(m,np.arange(x),9.95)
 for j in range(n):
  c=1+j%3;I=g.choice(m.m,c,False);d=g.uniform(.01,.25,c)if j%4 else np.full(c,.25)
  k=g.integers(x);F=f[:,[k]]*(1+g.uniform(-.005,.005));r=np.zeros((z.t.shape[1],1))
  r[:2,0]=g.uniform(-1,1,2)*[1.6,.65];r[2+g.integers(len(z.iz)),0]=g.uniform(-100.,100.)
  u,b=direct(m,F,thermal=z.t@r,support=z.v@r);w=z.w
  ud,bd=direct(m,F,I,d,z.t@r,z.v@r)
  y=np.linalg.solve(np.diag(1/d-1)-z.Q[np.ix_(I,I)],b[I]/w[I,None])
  eu=abs(ud-u-z.W[:,I]@y).max()*1e6
  en=abs(bd-b-w[:,None]*(z.Q[:,I]@y)).max()
  assert eu<1.e-5 and en<1.e-5
  check.append(dict(g=m.g,case=j,changes=c,node1=m.nodes[k]+1,check_um=eu,check_N=en,
    u_mm=abs(ud).max()*1.e3,stress_MPa=(abs(bd)/m.A[:,None]).max()*1.e-6))
 return check
def exact(z,limit=8.):
 m=z.m;g=m.g;d=frozen(g,'lean');q=d['k'];ids=indices(m,d)[1]
 F=forces(m,ids,1.)
 u,n=direct(m,F);X=np.hstack([u,z.U]);B=np.hstack([n,z.N])
 # Rows combine displacement in mm and axial stress in MPa, no reduction in the area denominator.
 Y=np.vstack([X*1000,B/m.A[:,None]*1.e-6])
 C=np.vstack([m.V*1000,z.Q*z.w[:,None]/z.w[None,:]/m.A[:,None]*1.e-6])
 nf=len(u);budget=np.r_[np.full(nf,limit),np.full(m.m,80.)]
 coeff=.25/(1.-.25*m.rho);tlim=1.25+.35*abs(np.linspace(-1.,1.,q))
 A=np.zeros((m.m+1,q,2));info=np.zeros_like(A,dtype=int)
 base=np.zeros((m.m+1,q));i0=base.astype(int)
 raw=np.asarray(d['down_kN'])
 def shifted(i):return Y if i==0 else Y+(C[:,[i-1]]*coeff[i-1])*B[i-1]
 for i in range(m.m+1):
  y=shifted(i)
  low=.65*abs(y[:,q+1])+100.*abs(y[:,q+2:]).max(1)
  extra=low[:,None]+np.outer(abs(y[:,q]),tlim)
  assert (extra<budget[:,None]).all()
  ad=abs(y[:,:q])*1.005
  val=ad*raw+extra
  for idx,x in enumerate([val[:nf],val[nf:]]):
   A[i,:,idx]=x.max(0);info[i,:,idx]=x.argmax(0)+idx*nf
  arg=(budget[:,None]-extra)/np.maximum(1.e-18,ad)
  base[i]=arg.min(0);i0[i]=arg.argmin(0)
 maximum=np.minimum(base.min(0),d['P_kN']/1.005)
 floored=np.floor(maximum*100.)/100.
 worst=np.zeros((2,q));audit=[];out=[]

 for i in range(m.m+1):
  y=shifted(i)
  extra=.65*abs(y[:,q+1])+100.*abs(y[:,q+2:]).max(1)
  val=abs(y[:,:q])*1.005*floored+extra[:,None]+np.outer(abs(y[:,q]),tlim)
  worst=np.maximum(worst,np.vstack([val[:nf].max(0),val[nf:].max(0)]))
 assert np.max(worst[0])<=limit and np.max(worst[1])<=80.
 def sign(x):return np.where(x>=0,1.,-1.)
 for k in range(q):
  for idx in (0,1):
   for group,i in [('health',0),('all',A[:,k,idx].argmax())]:
    j=info[i,k,idx];y=shifted(i)[j];s=sign(y[k]);supp=np.argmax(abs(y[q+2:]))
    th=np.zeros(z.t.shape[1]);th[:2]=s*sign(y[q:q+2])*[tlim[k],.65]
    th[2+supp]=100.*s*sign(y[q+2+supp])
    UD,ND=direct(m,F[:,[k]]*raw[k]*1.005,[i-1]if i else[],[.25]if i else[],z.t@th[:,None],z.v@th[:,None])
    actual=np.r_[UD[:,0]*1e3,ND[:,0]/m.A*1.e-6]
    e=abs(abs(actual[j])-A[i,k,idx]);assert e<1.e-7
    audit.append(dict(g=g,k1=k+1,load1=d['load_nodes1'][k],group=group,quantity=['mm','MPa'][idx],member1=i,
      response1=m.free[j]//3+1 if j<nf else j-nf+1,direction='XYZ'[m.free[j]%3]if j<nf else 'axial',
      kN=raw[k]*1.005,T_K=th[0],G_K=th[1],support1=m.fixed[z.iz[supp]]//3+1,z_um=th[2+supp],value=actual[j],error=e))
  i=base[:,k].argmin();j=i0[i,k]
  out.append(dict(g=g,order1=k+1,load1=d['load_nodes1'][k],initial_kN=raw[k],healthy_mm=A[0,k,0],worst_mm=A[:,k,0].max(),worst_MPa=A[:,k,1].max(),
    cap_mech_kN=base[i,k],cap_force_kN=d['P_kN']/1.005,adjusted_kN=floored[k],max_actual_kN=floored[k]*1.005,final_mm=worst[0,k],final_MPa=worst[1,k],
    controls='force'if maximum[k]<base[i,k]else 'mm'if j<nf else'MPa',critical1=i))
 return out,audit
def main():
 wide=[];check=[];cases=[];proof=[]
 for g in anchors:
  m=model(g);z=setup(m)
  a,b=exact(z);cases+=a;proof+=b
  if g==45:
   alt,_=exact(z,7.50)
   tab(T/'B15_reserve.csv',alt)
  verify0=verify(z);check+=verify0
  for c in (1,2,3):
   v=uniform(z,forces(m,np.arange(m.Nsite),9.95),'all9.95',c,1.6)
   assert all(r['u_mm']<=v['displ_mm']and r['stress_MPa']<=v['stress_MPa']for r in verify0 if r['changes']==c)
   wide.append(v)
  d=frozen(g,'lean');f=forces(m,indices(m,d)[1],d['down_kN'])
  if g in [35,100]:
   wide.append(uniform(z,f,'C1',2))
   wide.append(uniform(z,heldout(basis(d)).F,'C1-test',2))
  if g==100:
   wide.append(uniform(z,f,'E',2,1.70))
   wide.append(uniform(z,f,'C1e',3))
   spec=J(L/'C4.json')['designs'][0]
   wide.append(uniform(z,forces(m,indices(m,spec)[1],spec['down_kN']),'C4',3,1.60))
   wide.append(uniform(z,heldout(basis(spec)).F,'C4-test',3))
  print(g,[round(r['worst_mm'],3)for r in a],[r['adjusted_kN']for r in a],flush=True)
 tab(T/'B15.csv',cases);tab(T/'B15_energy.csv',wide);tab(K/'B15_控制工况.csv',proof);tab(K/'B15_多杆平衡复算.csv',check)
if __name__=='__main__':main()
