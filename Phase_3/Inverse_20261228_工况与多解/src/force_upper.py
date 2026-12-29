"""Necessary minimum force precision for deciding a sparse load anomaly, even given all structural observations."""
from conditions import *
from scipy.integrate import quad
from scipy.stats import norm
from scipy.optimize import minimize_scalar

def elements(d):
 m=base_model(d['g'])
 K=np.zeros((m.x.size,m.x.size));EA=np.broadcast_to(m.E*m.A,len(m.c))
 for j,(a,b) in enumerate(m.c):
  r=m.x[a]-m.x[b];length=np.linalg.norm(r)
  dof=(3*np.array([[a],[b]])+np.arange(3)).ravel();axis=np.r_[r,-r]/length
  K[np.ix_(dof,dof)]+=np.outer(axis,axis)*EA[j]/length
 k=K[np.ix_(m.free,m.free)]
 f=np.zeros((m.x.size,8));f[3*(np.asarray(d['load_nodes1'])-1)+2,np.arange(8)]=-1000*np.asarray(d['down_kN'])*.001
 u=np.zeros_like(f);u[m.free]=np.linalg.solve(k,f[m.free])
 assert np.max(abs(k@u[m.free]-f[m.free]))<1.e-8
 sd=d['frame_sd']*1.e-6*math.sqrt(2*(d['eta']+(1.-d['eta'])/d['r']))
 return u[(3*(np.asarray(d['stations1'])[:,None]-1)+np.arange(3)).ravel()]/sd

def bound(D,lam):
 k=len(D)
 t=np.arccosh(np.maximum(1.,k*lam*np.exp(.5*D**2)))/D
 e=2*ndtr(-t)+(ndtr(t-D)-ndtr(-t-D))/(k*lam)
 return 1.+lam*(.05-1.+np.prod(1.-e)),t,e
def integrate_error(w,lam,x):
 t=math.acosh(max(1.,lam*8*math.exp(.5*w*w)))/w
 f=lambda z:min(1.,math.exp(-.5*w*w)*math.cosh(w*z)/(8.*lam))*math.sqrt(2./math.pi)*math.exp(-.5*z*z)
 val=quad(f,0.,14.,points=[t]if 0<t<14 else None,epsabs=1.e-13,epsrel=2.e-13)[0]
 return abs(x-val)
def main():
 rec=[];records=[];details=[]
 for d in J(L/'B27.json')['designs']:
  if not d['key'].endswith('single'):continue
  z=setting(d);g=d['g'];assert z.q==8 and np.allclose(.05,z.tau[:8])
  V=elements(d);F=.10*z.A[:,:8];D0=np.linalg.norm(F,axis=0)
  assert np.max(abs(F.T@F-np.diag(D0**2)))<1.e-10
  dev=max(abs(V-F.reshape(8,z.h,8)[np.arange(8),:,np.arange(8)].T).ravel())
  assert dev<1.e-9
  for j,w in enumerate(D0):
   details.append(dict(g=g,slot=j+1,node1=d['load_nodes1'][j],D_disp=w,from_direct=np.linalg.norm(V[:,j]),effect_um=w*z.delta*1.e6))
  for q in range(1,15):
   W=np.sqrt(D0**2+4.*q)
   sol=minimize_scalar(lambda t:bound(W,math.exp(t))[0],method='bounded',bounds=(-20.,3.))
   lam=math.exp(sol.x);up,th,eg=bound(W,lam)
   step=max(integrate_error(float(w),lam,x)for w,x in zip(W,eg))
   assert step<2.e-11
   up=min(1.,up+1.e-7)
   tag=dict(g=g,p=d['p'],q=q)
   hit=np.mean(ndtr(W-norm.isf(.025))+ndtr(-W-norm.isf(.025)))
   rec.append(dict(**tag,force_sd_pct=.05/math.sqrt(q),delta_um=z.delta*1.e6,D_disp_min=D0.min(),D_disp_max=D0.max(),
       D_min=W.min(),D_max=W.max(),given_slot_upper=hit,lam=lam,upper=up,excluded=int(up<.95)))
   records.append(dict(**tag,max_difference=dev,max_integral_error=step))
  print(g,[(v['q'],v['upper'])for v in rec if v['g']==g and v['q']<=5])
 tab(T/'B28_force_bound.csv',rec);tab(T/'B28_force_signal.csv',details)
 tab(K/'B28_载位功效复算.csv',records)
if __name__=='__main__':main()
