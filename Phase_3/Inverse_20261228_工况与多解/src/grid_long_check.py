"""Independent random tests before registering the long-menu experiment."""
from grid_long_score import *
from grid_gate import filtered
def asdesign(u,key):
 g=int(u['g']);n=int(u['p']);k=int(u['k']);r=int(u['r']);eta=float(u['eta']);m=stage(g)
 s,l=[np.searchsorted(m.nodes,np.fromstring(u[j],dtype=int,sep=' ')-1)for j in ('stations','loads')]
 a=Design(m,9.95,1.25*math.sqrt(1+(r-1)*eta),'XYZ',r,k)
 d=dict(key=key,eta=eta,frame_sd=1.25,rule='gate',noise_width=3*n,**a.asdict(s,l))
 assert n==len(s) and len(l)==k and len(set(s)|set(l))==n+k and k*r==64 and max(d['down_kN'])==9.95
 return d
def compare():
 st=time.perf_counter();out=[]
 for g,k,eta in [(35,32,0.),(45,64,0.),(25,32,.1),(25,64,0.)]:
  rec=next(r for r in rows(ROOT/'核查/B25_站数预选.csv')if int(r['g'])==g and int(r['k'])==k and float(r['eta'])==eta)
  d=asdesign(rec,'check');z=setting(d);z.noise_width=d['noise_width']
  f=LongScore(z)
  for phase in (1,2):
   for sc in scenarios:
    a=cases(z,5,2820,sc,phase)
    y,b=next(observations(z,a,2820,phase,5))
    y0,b0=next(obs(z,a,2820,phase,5))
    err0=abs(y-y0).max();assert err0<1.e-6 and np.array_equal(b,b0)
    o=f.solve(y,b);xi,temp,s=diagnose(z,b)
    code=s+(z.nz+1)*temp;mask=code==code[0]
    v=Reduced(filtered(z,code[0])).solve(y0[mask],b0[mask])
    err=abs(o['score'][mask]-v['score'])/np.maximum(1.,abs(v['score']))
    assert np.max(err)<1.e-6 and all(sorted(i)==sorted(j)for i,j in zip(o['ids'][mask],v['pre']))
    out.append(dict(g=g,k=k,p=d['p'],eta=eta,phase=phase,scenario=sc,n=mask.sum(),raw_error=err0,score_error=err.max()))
  tab(K/'B25_分块消元复核.csv',out)
  print(g,k,max(t['score_error']for t in out),sum(t['n']for t in out),round(time.perf_counter()-st,1),flush=True)
  del f,z
  torch.cuda.empty_cache()
if __name__=='__main__':compare()
