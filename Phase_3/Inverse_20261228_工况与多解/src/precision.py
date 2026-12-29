from bounds import *
def run():
 out=[]
 for g in allg:
  t0=time.perf_counter();m=stage(g)
  H=[Power(m,l,228,52,16) for l in [.064,.132,.20,.29,.44]]
  for a in ['XYZ','Z']:
   A,B=inputs(m,10.,1.,4,a);U=B*A.sum(0)
   for k in ([4,8,16] if a=='XYZ'and g in anchors else [4]):
    def value(s):
     X=U/s**2
     return min([dict(**loadonly(X,k,h,32),lam=h.lam)for h in H],key=lambda x:x['upper'])
    lo=.01;hi=40.
    assert value(hi)['upper']<.8
    for _ in range(12):
     mid=(lo+hi)*.5
     if value(mid)['upper']<.8:hi=mid
     else:lo=mid
    result=value(hi)
    assert result['upper']<.8
    for sd in (1.25,5.,10.,50.):
     req=4*(sd/hi)**2
     lim=value(sd*np.sqrt(.4))
     out.append(dict(g=g,axes=a,P=10.,k=k,r0=4,sd4_excluded_from=hi,sd4_last_checked=lo,
          **result,sd=sd,effective_r_must_exceed=req,indep_r_at_least=int(math.floor(req)+1),
          upper_rinf_eta01=lim['upper'],eta01_excluded=int(lim['upper']<.80),lam_eta01=lim['lam'],iteration_eta01=lim['iteration']))
  tab(T/'precision.csv',out)
  print(g,round(time.perf_counter()-t0,2))
if __name__=='__main__':run()

