"""Independent nonlinear member libraries. No case data, no reuse of historical measurements."""
from multi import basis,frozen
from ccases import heldout
from core import *
from beam_core import _Grid5
DL=np.r_[0,np.linspace(.10,.25,7)]
DT=np.array([0,.108,.138,.162,.188,.212,.242])
RL=np.array([0,.0005,.001,.002,.003,.005,.007,.009,.011,.013,.015,.017,.019,.020])
RT=np.array([0,.00075,.0015,.0024,.004,.006,.008,.010,.012,.014,.016,.018,.0195])
def mechanics(z):
 D=np.where(z.m0.role=='web',.114,.159);t=np.where(z.m0.role=='web',.004,.006)
 A=np.pi/4*(D**2-(D-2*t)**2)
 I=np.pi/64*(D**4-(D-2*t)**4)
 assert abs(A-z.A).max()<1e-12
 EA=z.E*z.A;EI=z.E*I;kap=np.where(D<.12,.5011,.50128)
 ks=kap*EA/(2*1.3);rest=z.k*(1/z.rho-1)
 h=heldout(z)
 F=np.hstack([z.N,h.N]);n=F.shape[1]
 p=np.repeat(np.array([z.L,D/2,EA,EI,ks,rest]),n,axis=1)
 P=(F/z.rho[:,None]).ravel()
 return p,P,F
def beam(s,p,d,P):
 data={}
 for j in range(0,len(P),160):
  result,v=s.solve(p[:,j:j+160],float(d),P[j:j+160])
  for k,y in result.items():data.setdefault(k,[]).append(y)
 return {k:np.concatenate(v)for k,v in data.items()}
def library(z,key,dd,rr):
 f=R/'beam';f.mkdir(exist_ok=True);p,P,N=mechanics(z);n=N.shape[1]
 diagnostics=[];x0=1000000*N/(z.E*z.A)[:,None];store_all=[]
 for r in rr:
  ta=time.perf_counter()
  s16=_Grid5(16,r);s8=_Grid5(8,r)
  for d in dd:
   a=beam(s16,p,d,P);b=beam(s8,p,d,P)
   res=a['residual'].max();force=a['eq_N'].max();moment=a['moment_Nm'].max()
   stability=a['stability'].min();peak=a['peak'].max()
   passed=(a['residual']<2.e-12)&(a['eq_N']<1.e-6)&(a['moment_Nm']<.01)&(a['stability']>0)&(a['peak']<=.002)
   X=z.k[:,None]*a['dx_mm'].reshape(N.shape)*.001-a['reaction_N'].reshape(N.shape)
   err=0.
   if r==0:err=np.max(abs(X-N*(d/(1-z.rho[:,None]*d))))
   def md(name):return np.max(abs(a[name]-b[name]))
   C=a['center_ue'];F=a['flex_ue'];O=a['offset']
   amp=F+O*C;mean=C+.5*O*amp
   # For cosines u and v of two orthogonal gauge pairs, u²+v²=1.
   # Pair half-difference D(u)=u(F+oC)/(1-o²u²).
   # Four-gauge mean equals C + o*(F+oC)/2*[u²/(1-o²u²)+v²/(1-o²v²)].
   ea=np.max(abs(amp)*O**2/(1-O**2));em=np.max(.5*abs(O*amp)*O**2/(1-O**2))
   diagnostics.append(dict(library=key,r=r,d=d,states=len(P),valid=int(passed.sum()),eq_N=force,moment_Nm=moment,residual=res,iterations=a['iterations'].max(),stability=stability,peak=peak,
      dx_delta_mm=md('dx_mm'),N_delta_N=md('reaction_N'),mid_delta_mm=md('mid_mm'),plus_delta_ue=md('plus_ue'),minus_delta_ue=md('minus_ue'),
      straight_err_N=err,approx_half_bound_ue=ea,approx_mean_bound_ue=em))
   store_all.append((r,d,X,C.reshape(N.shape),F.reshape(N.shape),O.reshape(N.shape),mean.reshape(N.shape)-x0,amp.reshape(N.shape)))
  print(key,r,'sec',round(time.perf_counter()-ta,2),flush=True)
  tab(K/f'C2_{key}_梁核核验.csv',diagnostics)
 assert all(v['valid']==len(P)for v in diagnostics),[v for v in diagnostics if v['valid']!=len(P)][:1]
 assert max(v['straight_err_N']for v in diagnostics)<1.e-5
 data={k:np.stack(a)for k,a in zip(('r','d','X','C','F','O','mean','amp'),zip(*store_all))}
 data['kind']=(data['d']>0).astype(int)+2*(data['r']>0)
 data['N']=N
 np.savez_compressed(f/(key+'.npz'),**data)
def build():
 z=basis(frozen(35,'lean'))
 library(z,'design',DL,RL)
 library(z,'cases',DT,RT)
 dum(K/'C2_梁核结果摘要.json',integrity(R/'beam'))
if __name__=='__main__':build()

