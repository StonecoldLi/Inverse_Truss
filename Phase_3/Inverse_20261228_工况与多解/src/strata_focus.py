"""B22 pilot sensitivity. No pilot cases enter confirmatory estimates."""
from strata_pilot import *
def candidate(p,k=0):
 a=[r for r in rows(K/'B22_载序预试.csv')if int(r['p'])==p]
 return aslay(sorted(a,key=lambda x:-float(x['lo']))[k])
def branch(z,settings):
 upper,prior,slope=settings
 f=copy(z);f.A=z.A.copy();f.Jx=z.Jx.copy()
 if not slope:
  f.A[:,[8,9,14]]=0.;f.Jx[:,:,[8,9,14]]=0.
 b=Reduced(f);b.lw=tt(np.log(weights(z,prior)))
 b.u=tt(upper/(1.-upper*z.m.rho))
 return b
def test(z,sc,p,settings):
 funcs=[branch(z,t)for t in settings];res=[]
 for mode in (0,2):
  v=simulate(z,p,sc,mode)
  v.d/=3
  if mode==2:v.d+=.2/3
  scores=[[]for _ in funcs];hits=[[]for _ in funcs];flag=[]
  i=0
  for a,b in obs(z,v,p['pop'],mode,4096):
   flag.append(np.linalg.norm(b[:,8:10]/.05,axis=1)>=3.6)
   for j,f in enumerate(funcs):
    r=f.solve(a,b)
    scores[j].append(r['score'])
    if mode==2:hits[j].append((r['pre']==v.i[i:i+len(a),None]+1).any(1))
   i+=len(a)
  s0=np.stack([np.concatenate(a) for a in scores]);use=np.concatenate(flag)
  # Last two options are adjusted for independently measured temperature.
  s0[-1]=np.where(use,s0[-2],s0[-1])
  if mode==0:
   thresholds=np.quantile(s0,.954,axis=1,method='higher');continue
  h0=np.stack([np.concatenate(a) for a in hits])
  h0[-1]=np.where(use,h0[-2],h0[-1])
  for j,(u,pr,full) in enumerate(settings):
   hit=(s0[j]>thresholds[j])&h0[j]
   rates=[np.mean(hit[z.M.role[v.i]==role])for role in ROLE]
   res.append(dict(sc=sc,index=j,upper=u,prior=' '.join(map(str,pr)),select=int(not full),
       pop=p['pop'],ncal=p['n0'],nD=p['n2'],lo=min(rates),threshold=thresholds[j],upper_chord=rates[0],lower_chord=rates[1],web=rates[2]))
 return res
def trial():
 t=time.time()
 p=dict(pop=2493,n0=48000,n2=120000);out=[]
 for n in [4,5,3,6]:
  d=candidate(n);z=station(d)
  v=(.11,.245,.645) if n!=5 else (.18,.27,.55)
  settings=[(.25,(1/3,1/3,1/3),True),(.25,v,True),(.15,v,True),(.15,v,False)]
  for sc in ('clean','support_4','temp','drift_4'):
   res=test(z,sc,p,settings)
   for row in res:out.append(dict(p=n,sites=' '.join(map(str,d['stations1'])),loads=' '.join(map(str,d['load_nodes1'])),**row))
   print(n,sc,[[round(r[k],4)for k in ('lo','upper_chord','lower_chord','web','threshold')]for r in res],round(time.time()-t,1),flush=True)
   tab(K/'B22_得分预试.csv',out)
if __name__=='__main__':trial()
