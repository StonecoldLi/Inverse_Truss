from config import *
from invert import Solver,ci
from scorer import Model,rank,calibrate
from scipy.stats import truncnorm
def test():
 rng=np.random.default_rng(20261226000);rr=[]
 for g in (25,32,34,35,45):
  M=model(g)
  for arm in (['R','J','JS','JG','P_opt','L','TY','JE'] if g<35 else ['R']):
   c=config(M,dict(arm=arm));T=template(M,c);r=M.rho
   ref=Model(T,r,M.role)
   test=Solver(T,r,M.w)
   i=rng.integers(len(T),size=12);d=rng.uniform(.1,.25,len(i));d[:6]=0
   Y=rng.normal(size=(len(i),T.shape[1]))+signal(M,c,i,d)
   # Reassemble an independently weakened FE member. No template construction.
   L,B=area(M.x,M.c);B=B[:,M.free]
   k=M.k.copy();k[i[-1]]*=1-d[-1]
   diff=H(M,c,splu((B.T@diags(k)@B).tocsc()).solve(M.F[:,c.ld]*c.scale)-M.U[:,c.ld]*c.scale)
   err=abs((diff/c.sig[:,None]/np.sqrt(2)).T.ravel()-signal(M,c,i,d)[-1]).max()
   assert err<1e-5,err
   for method in (['B','C'] if arm=='R' else ['B']):
    z=test.solve(Y,method,method=='B',True);e=[];a=[]
    for h,y in enumerate(Y):
     q=ref.score(y,method,return_moments=False)
     assert [v for v in z['pre'][h] if v]==q['pre'] and z['lead'][h]==(q['leader'] or 0)
     assert abs((q['point'] or 0)-z['dhat'][h])<1.e-10
     e.append(abs(z['score'][h]-q['score']));a.append(q['score'])
     if method=='B':
      assert abs(z['logs'][h]-q['logw']).max()<1e-5
      h0=z['lead'][h]-1
      if h0>=0:
       s=ref.s[h0];b=z['b'][h,h0];rho=r[h0];loc=b/s**2
       A=(ref.lo[h0]-loc)*s;Hh=(ref.hi[h0]-loc)*s
       w=truncnorm.mean(A,Hh,loc=loc,scale=1/s)
       check=w*np.exp(q['logw'][h0]-np.logaddexp(q['log_norm'],np.log(99.)))
       assert abs(z['soft'][h,h0]-check)<1e-7
    tau=calibrate(a[:6],alpha=.2)['tau'];tau2=calibrate(z['score'][:6],alpha=.2)['tau']
    assert np.array_equal(np.array(a)>tau,z['score']>tau2) and max(e)<1e-5
    rr.append(dict(g=g,arm=arm,prior=method,n=len(a),err=max(e),direct=err,side_match=True))
   print(g,arm,rr[-1],flush=True)
   del test
 for scale in (0,1e-155,1e-9,.5):
  T=np.full((9,4),scale);R=np.ones(9)*.5;w=np.ones(9)/9
  q=Solver(T,R,w).solve(np.ones((2,4)))
  assert not q['lead'].any() and not q['pre'].any()
 tab(OUT/'audit/check.csv',rr)
if __name__=='__main__':test()
