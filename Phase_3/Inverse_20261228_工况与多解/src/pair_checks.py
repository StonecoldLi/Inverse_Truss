"""Checks of EC and ED using whole equilibrium and concatenated whitened likelihoods."""
from joint_aux import *
from invert import parameters
def checkEC():
 from local_pairs import stream,config
 from local_check import independent
 p=config();samples=[]
 path=R/'observed/EC';checkdir(path,J(K/'EC_动作摘要.json')['actions'])
 for g in p['g']:
  z=settingEB(g)
  for part in [1,2]:
   v=vars(npz(path/f'G{g}_{part}.npz'))
   for start,k,mode,y,m,w,s in stream(z,p,part):
    if start:break
    q=accept(z,m,w,mode,s,True)
    for i in range(4):
     j=m.j[i];ref=independent(z,y[i],j,None,s[i],mode)
     diff=np.max(np.abs(q['logs'][i]-ref))
     err=abs(v[f'{k}_{mode}_score'][i]-q['score'][i])
     assert np.array_equal(v['ask'][i],j+1)
     for key in ('member','kind','strong'):assert v[f'{k}_{mode}_{key}'][i]==q[key][i]
     assert max(diff,err)<1.e-7
     samples.append(dict(g=g,form=k,r=int(mode[1:]),row0=i,all_log_diff=diff,score_diff=err))
 tab(K/'EC_联合得分.csv',samples)
 print('EC',len(samples),max(r['all_log_diff'] for r in samples))
def full(z,t):
 # Physical loading at all eight positions, member thermal extensions, simultaneous moving supports
 a=z.M
 force=np.asarray(z.d['down_kN'])*(1.+.01*t[:8]);assert np.max(force)<=10.0
 F=forces(z.m,z.l,force)
 T=z.temp[:,0,None]*(t[8]+z.a*t[-1])[None,:]+z.temp[:,1,None]*t[9]
 S=np.zeros((len(a.fixed),8));S[z.iz]=t[10:14,None]*1.e-6
 return F,T,S
def trial(z,t,i,d):
 F,T,S=full(z,t);a=z.M
 u,n=direct(a,F,[i],[d],T,S)
 # Directly introduce a force-free internal joint displacement, accounting also for thermal strain and prescribed ends.
 B=a.B.toarray();k=a.k[i];b=B[i]
 e=T-a.Bfull[:,a.fixed]@S;h=len(a.free)
 K1=np.empty((h+1,h+1));K1[:h,:h]=a.K.toarray();K1[h,h]=k/d
 K1[h,:h]=K1[:h,h]=-k*b
 rhs=np.vstack([F+B.T@(a.k[:,None]*e),-k*e[i]])
 x=np.linalg.solve(K1,rhs)
 N=a.k[:,None]*(B@x[:-1]-e);N[i]-=k*x[-1]
 c=d/(1.-a.rho[i]*d);v=c*(z.N0[i]+z.Jx[i]@t)
 y=z.A@t+(v[:,None]*z.V[i]).ravel()
 e1=abs(y-(u-z.U0)[z.p].T.ravel()/z.delta).max()
 e2=abs((x[:-1]-u)*1.e6).max()
 e3=abs(n-N).max()
 e4=abs((x[-1]-v/k)*1.e6).max()
 res=abs(K1@x-rhs).max()
 assert max(e1,e2,e3,e4,res)<1.e-6,(e1,e2,e3,e4,res)
 return dict(member1=i+1,d=d,normalized=e1,disp_um=e2,axial_N=e3,slip_um=e4,equilibrium_N=res)
def explicit(z,y,b,h,j,r,H):
 B=z.M
 # Extract off-diagonal covariance by direct Cholesky, not ED's inverse quadratic expansion.
 n=z.N0+z.Jx@b
 a=np.linalg.solve(H,(n[:,:,None]*z.V[:,None,:]).reshape(B.m,-1).T).T
 t=np.linalg.solve(H,y-z.A@b)
 s=1.375*np.sqrt(2*(.1+.9/r));v=np.r_[t,h.ravel()/s];values=[]
 for k in (0,1,2):
  m=np.zeros((B.m,3,2,8))
  if k:m[j,np.arange(3),k-1]=n[j]*(1.e6/B.k[j,None])
  mat=np.column_stack([a,m.reshape(B.m,-1)/s]);ll,_=parameters(B,mat,v);values.append(ll)
 return np.r_[values[0],np.logaddexp(values[1],values[2])-math.log(2)]-math.log(2)
def checkED(test=False):
 from joint_aux_trial import simulate,generate,protocol
 p=protocol(test);tag='EDtest'if test else'ED'
 path=R/'observed'/tag;checkdir(path,J(K/(tag+'_动作摘要.json'))['actions'])
 phys=[];samples=[]
 for d in p['designs']:
  k0=d['key'];z=setED(d)
  phi=simulate(z,p,'drift_4',2).phi
  for i in range(z.M.m):
   h=trial(z,phi[i],i,[.1,.175,.25][i%3]);phys.append(dict(key=k0,**h))
  H=np.linalg.cholesky(np.eye(z.n)+z.A@np.diag(z.tau**2)@z.A.T)
  for sc in p['conditions']:
   for part in [1,2]:
    with np.load(path/f'{k0}_{sc}_{part}.npz')as data:
     for start,k,r,y,b,m,w,s in generate(z,p,sc,part):
      if start:break
      i=0;j=m.j[i];assert np.array_equal(j+1,data['ask'][i])
      vals=decide(z,m,w,r,s,True);ref=explicit(z,y[i],b[i],s[i],j,r,H)
      u=abs(vals['logs'][i]-ref).max();v=abs(vals['score'][i]-data[f'{k}_{r}_score'][i])
      for name in ('member','kind','strong'):assert vals[name][i]==data[f'{k}_{r}_{name}'][i]
      assert max(u,v)<1e-6,(k0,u,v)
      samples.append(dict(key=k0,sc=sc,form=k,r=r,row0=i,all_log_diff=u,score_diff=v))
  print(k0,'tested',len(samples),flush=True)
 print(tag,len(phys),len(samples),max(t['all_log_diff']for t in samples))
 if not test:
  tab(K/'ED_联合得分.csv',samples);tab(K/'ED_逐杆复算.csv',phys)
if __name__=='__main__':
 if '--ec'in sys.argv:checkEC()
 if '--ed'in sys.argv:checkED('--test'in sys.argv)

