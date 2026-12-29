from conditions import *
from condition_score import *
from score import cat
def validate():
 details=[]
 for d in J(L/'B_layouts.json'):
  z=setting(d);n=24
  t=cases(z,n,40,'drift',2)
  y,aux=next(obs(z,t,40,2))
  for mode in methods:
   f=Profile(z,mode)
   o,b=f.solve(y,aux);X=f.input(y,aux)
   k=f.k
   if k:
    resid=X-b@f.A.T
    assert np.max(abs(resid@f.A))/np.max(abs(f.A))<1.e-7
   else:resid=X
   serr=0.;perr=0.;derr=0.
   if f.adapt:beta,dh=f.refit(X,b,o,np.ones(n,bool))
   switched=0
   for a in range(4):
    N=f.N.copy()
    if f.adapt:N+=f.M@b[a]
    T0=(f.U*N[:,:,None]).sum(1)
    TT=T0-(T0@f.A)@f.pinv
    expected=Solver(TT,z.m.rho,z.m.w).solve(resid[a:a+1],1)
    serr=max(serr,abs(expected['score'][0]-o['score'][a])/max(1.,abs(o['score'][a])))
    switched+=int(not np.array_equal(expected['pre'][0],o['pre'][a]))
    if set(expected['pre'][0])!=set(o['pre'][a]) or expected['lead'][0]!=o['lead'][a]:
     print('mismatch',d['key'],mode,a,expected['pre'],o['pre'][a],expected['score'],o['score'][a],expected['edgegap'],o['edgegap'][a],expected['gap'],o['gap'][a])
     print('norms',np.linalg.norm(TT,axis=1)[np.unique(np.r_[expected['pre'][0],o['pre'][a]])-1])
     raise ValueError('list mismatch')
    if f.adapt and o['lead'][a]>0:
     j=o['lead'][a]-1;dd=o['dhat'][a]
     c=dd/(1-dd*f.r[j])
     for rnd in range(3):
      H=f.A+c*f.U[j].T@f.M[j]
      bdir=np.linalg.lstsq(H,X[a]-c*f.U[j].T@f.N[j],rcond=None)[0]
      if rnd<2:
       v=f.U[j].T@(f.N[j]+f.M[j]@bdir)
       c=np.clip((v@(X[a]-f.A@bdir))/max(v@v,1.e-15),.1/(1-.1*f.r[j]),.25/(1-.25*f.r[j]))
     perr=max(perr,np.max(abs(bdir-beta[a])))
     derr=max(derr,abs(c/(1+c*f.r[j])-dh[a]))
   assert max(serr,perr,derr)<1.e-5,(serr,perr,derr)
   details.append(dict(key=d['key'],method=mode,rank=f.rank,columns=k,cond=f.cond,retained=z.m.w@f.gain,equal_set_permutations=switched,score_relative_err=serr,param_scaled_err=perr,d_err=derr))
   del f
  print(d['key'],'ok')
 tab(K/'B_评分与重拟合检查.csv',details)
if __name__=='__main__':validate()

