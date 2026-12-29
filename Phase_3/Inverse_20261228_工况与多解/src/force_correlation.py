"""B31. The optimal two-state healthy force check with a common count and correlated differences.
Truncated convolutions retain the likelihood mass in each bin, under both hypotheses. See plans/B31.md.
"""
from core import *
from scipy.signal import fftconvolve
from force_budget import problem
import argparse
# Trial-and-refine deterministic points, independent of B28 blind samples. Last two columns are limits.
ETAS=(0.,.02,.05,.1,.15,.2,.25,.5)
COUNTS={35:(5,5,6,7,11,28,None,None),100:(5,5,6,8,13,42,None,None),0:(5,6,6,9,14,69,None,None)}
def lowergrid(d,m,bins):
 x=np.arange(bins+1)/m
 u=np.arccosh(np.maximum(1.,x*8.*math.exp(.5*d*d)))/d
 # Under the shifted mixture, the density of |Z| is the folded normal.
 return 2*np.diff(ndtr(u)),np.diff(ndtr(u-d)-ndtr(-u-d))/8.
def bound(D,m,span=1.5):
 n=math.ceil(m*span)
 a=np.ones(1);b=np.zeros(1)
 def conv(x,y):return fftconvolve(x,y)[:n]
 for d in D:
  p,r=lowergrid(d,m,n)
  assert np.all(p>=-1.e-15)and np.all(r>=-1.e-15)
  b=conv(b,p)+conv(a,r);a=conv(a,p)
 assert min(a.min(),b.min())>-1.e-13
 # More accurate than repeated double-precision cumulative sums.
 s=np.cumsum(a,dtype=np.longdouble)
 i=int(np.searchsorted(s,.95000008));assert 10<i<n
 nonalarm=float(s[i]);miss=float(np.sum(b[:i+1],dtype=np.longdouble))
 threshold=i/m;delta=8./m
 # On S<=t, only t-delta < S <= t can have L>t.
 near=float(s[i]-s[i-8])
 est=1.-miss;guard=2.e-8
 low=est-guard;up=min(1.,est+threshold*(nonalarm-.95)+near*delta+guard)
 assert (1-nonalarm)+guard<.05 and 0.<low<=up<=1.
 return dict(scale=m,index=i,threshold=threshold,false=1.-nonalarm,power=est,lower=low,upper=up,
             near=near,upper_gap=up-low,passed=int(low>=.95),excluded=int(up<.95))
def effective(eta,q):
 if not 0.<=eta<=1.:raise ValueError('invalid repeat correlation')
 if q is None:return eta
 assert q>=1
 return eta+(1-eta)/q
def calc(g,e,q,V=None,m=65536):
 if V is None:d,V=problem(g)
 w=effective(e,q)
 D=np.sqrt((V*V).sum(0)+4./w)
 rec=bound(D,m,3.4 if e>.30 else (.77 if m>300000 else 1.55))
 return dict(g=g,eta=e,q='limit'if q is None else q,variance_factor=w,n_eff=1./w,**rec)
def decision(g,e,q,records,delta_um=None,scale=65536,index=None):
 # Threshold valid only for this g, fixed load arrangement, eta, q, and scale.
 if g not in COUNTS or e not in ETAS or q not in [k for k in (COUNTS[g][ETAS.index(e)],) if k is not None]:raise ValueError('use a verified finite count in B31.csv')
 d,V=problem(g);w=effective(e,q)
 v=np.asarray(records,float)
 if v.shape!=(8,q)or not np.isfinite(v).all():raise ValueError('expect 8 by q finite force differences')
 x=2.*v.mean(1)/(.05*w)
 if g:
  z=np.asarray(delta_um,float)
  if z.shape!=(8,d['p'],3)or not np.isfinite(z).all():raise ValueError('expect load, station and direction of displacement')
  sd=d['frame_sd']*math.sqrt(2.*(d['eta']+(1.-d['eta'])/d['r']))
  x+=np.sum(z.reshape(8,-1)*V.T,axis=1)/sd
 elif delta_um is not None:raise ValueError('force-only mode')
 dist2=(V*V).sum(0)+4./w
 if index is None:
  if g==0 and e==.2:scale=524288
  index=calc(g,e,q,V,scale)['index']
 logv=np.logaddexp(x,-x)-math.log(16.)-.5*dist2
 bins=np.floor(scale*np.exp(np.minimum(logv,math.log(index/scale+2.)))).astype(np.int64)
 return dict(two_healthy_states_only=True,g=g,q=q,eta=e,index=index,scale=scale,force_event=bool(bins.sum()>index))
def main():
 out=[];details=[]
 for g in (35,100,0):
  d,V=problem(g)
  for e,n in zip(ETAS,COUNTS[g]):
   items=[]
   for q in ([n-1,n]if n else[None]):
    m=524288 if e==.2 and g==0 else 65536
    r=calc(g,e,q,V,m)
    items.append(r);details.append(r)
    print(g,e,q,r['lower'],r['upper'],flush=True)
   prev,new=items[0],items[-1]
   assert prev['excluded']and (not n or new['passed'])
   # Compare with applying the B28 force screen while ignoring this correlation.
   v=3.64/math.sqrt(1+9.*e)
   health_error=1.-(2*ndtr(v)-1.)**8
   hit=1.-(ndtr(v-2./math.sqrt(e+(1.-e)/10))-ndtr(-v-2./math.sqrt(e+(1.-e)/10)))*(2*ndtr(v)-1.)**7
   out.append(dict(g=g,eta=e,minimum_per_load=n or '',total=8*n if n else '',through=prev['q'],previous_upper=prev['upper'],first_lower=new['lower']if n else '',first_upper=new['upper']if n else '',
       B28_force_only_fpr=health_error,B28_force_only_power=hit,all_excluded=int(not n)))
 tab(T/'B31.csv',out);tab(T/'B31_convolution.csv',details)
if __name__=='__main__':main()
