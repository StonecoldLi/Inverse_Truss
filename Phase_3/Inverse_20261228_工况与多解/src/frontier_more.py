"""Nonnegative alarm dual, combining an exact two-direction group and the other directions."""
from frontier import *
def overlap(x,y,d,t,r,n=8192):
 # Integrate one capped weight times an upper bound on the conditional other weight.
 # X at smaller marginal; equal-width bins on the standard normal axis, outer tails bounded by one.
 a=d[x];b=d[y];c=r[x,y];std=b*np.sqrt(1.-c*c)
 v=np.linspace(-9.,9.,n+1);u=np.diff(ndtr(v))
 loc=b*(c*(v[1:] if c>=0 else v[:-1])-t[y])
 cap=ndtr(loc/std)+np.exp(loc+.5*std*std)*ndtr(-loc/std-std)
 h=np.exp(np.minimum(0.,a*(v[1:]-t[x])))
 return np.sum(u*h*cap)+2*ndtr(-9.)
def stronger(k,z,m):
 s,l=[np.searchsorted(m.nodes,np.array(json.loads(z[q]))-1)for q in ['sites1','loads1']];d,r,y=pattern(m,s,l)
 ix=d.argsort()[:11];i,j=ix[:2];assert i+1==int(z['first']) and j+1==int(z['second'])
 t=d-ndtri(.80);t[i]=float(z['t1']);t[j]=float(z['t2'])
 lb=dual(d[[i,j]],r[i,j],t[[i,j]],262144)
 vals=[lb]
 for h,a in enumerate(ix[2:],2):
  add=ndtr(-t[a])
  rem=sum(overlap(a,b,d,t,r)for b in ix[:h])
  vals.append(vals[-1]+add-rem)
 return dict(k=k,first=i+1,second=j+1,pair=lb,lower=max(vals),nterms=int(np.argmax(vals))+2,all=vals,order1=(ix+1).tolist(),sites1=z['sites1'],loads1=z['loads1'])
def run():
 m=stage(100)
 for k in (12,13):
  x=rows(T/f'A8_pair{k}.csv')
  y=[stronger(k,z,m) for z in x if float(z['lower'])<=.0500001]
  tab(T/f'A8_more{k}.csv',y)
  print(k,len(y),'remaining',sum(v['lower']<=.0500001 for v in y),'lowest',min(y,key=lambda v:v['lower']))
if __name__=='__main__':run()
