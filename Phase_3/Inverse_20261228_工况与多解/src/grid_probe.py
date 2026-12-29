"""B24. Independent-record pilot; fresh validation is required. Supports 8-column and 16-column layouts."""
from grid_gate import active,filtered
from grid_exchange import Grid
from nested import *
class Gated:
 def __init__(self,z):
  self.z=z;self.cache={}
 def solve(self,y,b):
  h=active(self.z,b)
  out=dict(score=np.zeros(len(y)),pre=np.zeros((len(y),3),dtype=np.int16))
  for code in np.unique(h):
   if code not in self.cache:self.cache[code]=Reduced(filtered(self.z,code))
   mask=h==code
   v=self.cache[code].solve(y[mask],b[mask])
   for k in out:out[k][mask]=v[k]
  return out
def runonce(d,n0=16000,n2=42000,seed=2750,groups=('clean','force','support','drift'),compare=True):
 z=setting(d);z.noise_width=3*d['p'];lean=Gated(z);full=Reduced(z) if compare else None
 engines={'gate':lean}
 if full:engines['full']=full
 out={k:{}for k in engines}
 for group in groups:
  for part,n in [(0,n0),(2,n2)]:
   a=cases(z,n,seed,group,part)
   batch={key:[]for key in engines}
   for y,b in obs(z,a,seed,part,4096):
    for key,f in engines.items():
     w=f.solve(y,b);batch[key].append(dict(score=w['score'],pre=w['pre']))
   for key in engines:
    agg=cat(batch[key])
    out[key].setdefault(group,{})[part]=(agg['score'],(agg['pre']==1+a.i[:,None]).any(1))
 records=[]
 for key,tests in out.items():
  for qt in [.955,.96]:
   cutoff=max(float(np.quantile(t[0][0],qt,method='higher'))for t in tests.values())
   rates={g:np.mean((t[2][0]>cutoff)&t[2][1])for g,t in tests.items()}
   records.append(dict(key=d['key'],g=d['g'],p=d['p'],method=key,seed=seed,ncal=n0,nd=n2,qt=qt,threshold=cutoff,worst=min(rates.values()),**rates))
 return records
def main():
 path=K/'B24_网架测量筛查预试.csv';start=time.time();records=[]
 for g,p in [(35,27),(25,60),(45,21),(35,25),(45,19),(25,56)]:
  x=Grid(g);u=pick(rows(K/'B24_网架局部预选.csv'),g=g,p=p)
  s,l=x.fromrow(u);d=x.cfg(s,l);d['key']=f'pilot_{g}_{p}'
  a=runonce(d,24000,45000,2750,('clean','support','drift'))
  print(g,p,*[[round(float(r[k]),5)for k in ['clean','support','drift']]for r in a],round(time.time()-start,1),flush=True)
  records+=a;tab(path,records)
if __name__=='__main__':main()
