"""G100 B22 explorations only. Separate samples for searching the load and observation menu."""
from supports import *
from nested import Reduced,tt,npy,dev,torch,cat
from strata_bounds import ROLE

def layout(s,l,key='pilot'):
 d=J(L/'B21.json')['designs'][0];n=len(s)
 assert len(set(s+l))==len(l)+len(s) and len(l)==8
 d.update(stations1=s,load_nodes1=l,key=key,origin='B22',p=n,noise_width=18,scalar_reads=n*384,boost=0.,center=0.)
 return d
def station(d):
 z=setting(d);z.noise_width=d['noise_width']
 assert z.h==3*d['p'] and z.h<=z.noise_width and z.n==24*d['p']
 return z
def ranked(z,base,pop,n,sc,part):
 a=simulate(z,dict(pop=pop,**{'n'+str(part):n}),sc,part)
 r=cat([base.solve(y,b) for y,b in obs(z,a,pop,part,4096)])
 return a,r
def weights(z,prior):
 # Do not change the simulation law when changing the inference weights.
 return np.array([prior[ROLE.index(k)] for k in z.M.role])*3*z.m.w
def pilot(d,round0,priors):
 z=station(d);base=Reduced(z)
 out=[];pop=2490+round0
 n=[7200,36000,100000][round0];m=[18000,105000,240000][round0]
 # Focus on the 10–15% stratum. The change is confined to these pilots.
 a=simulate(z,dict(n2=m,pop=pop),'clean',2);a.d=.10+(a.d-.10)/3
 for prior in priors:
  base.lw=tt(np.log(weights(z,prior)))
  _,h=ranked(z,base,pop,n,'clean',0)
  val=np.quantile(h['score'],.958 if round0==0 else .956,method='higher')
  r=cat([base.solve(y,b) for y,b in obs(z,a,pop,2,4096)])
  hit=(r['score']>val)&(r['pre']==a.i[:,None]+1).any(1)
  rates=[np.mean(hit[z.M.role[a.i]==role])for role in ROLE]
  out.append(dict(p=d['p'],round=round0,sites=' '.join(map(str,d['stations1'])),loads=' '.join(map(str,d['load_nodes1'])),prior=' '.join(map(str,prior)),
       pop=pop,ncal=n,nD=m,lo=min(rates),threshold=val,upper_chord=rates[0],lower_chord=rates[1],web=rates[2]))
 return out
def lst(x):return [int(t)for t in x.split()]
def aslay(u):return layout(lst(u['sites']),lst(u['loads']))
def choose():
 choices=rows(K/'B22_名义预选.csv')
 t0=time.time();rec=[]
 for p in [3,4,5,6]:
  seen=set()
  for q in [0,1]:
   items=[u for u in choices if int(u['p'])==p and int(u['objective'])==q]
   for u in items[:14]:
    ht=u['sites'],u['loads']
    if ht in seen:continue
    seen.add(ht)
    rec+=pilot(aslay(u),0,[(1/3,1/3,1/3),(.08,.16,.76)])
  sub=lambda r:sorted([x for x in rec if x['round']==r and x['p']==p],key=lambda q:-q['lo'])
  print('pilot',p,len(seen),sub(0)[0],round(time.time()-t0,2),flush=True)
  extra=[]
  for x in sub(0):
   if x['sites'] in extra:continue
   extra.append(x['sites'])
   rec+=pilot(aslay(x),1,[(1/3,1/3,1/3),(.08,.16,.76),(.03,.10,.87)])
   if len(extra)==5:break
  print('pilot2',p,sub(1)[0],round(time.time()-t0,2),flush=True)
  tab(K/'B22_布置预试.csv',rec)
if __name__=='__main__':choose()
