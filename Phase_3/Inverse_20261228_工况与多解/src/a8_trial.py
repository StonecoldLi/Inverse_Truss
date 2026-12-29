"""Issue and independently grade the locked K=13, p=8 robust-list experiment."""
from a8_select import prepare_design
from core import *
from a8_rule import rule,optimized
from guarantee import pattern
from guarantee_check import full
def lock():
 z=prepare_design(1);t=J(R/'A7/a8_sel1.json')
 v=dict(g=100,P_kN=10.,load_nodes1=(z.m.nodes[z.l]+1).tolist(),down_kN=[10.]*13,stations1=(z.m.nodes[z.s]+1).tolist(),
    axes='XYZ',key='A8_k13',p=8,k=13,r=4,sigma=1.25,raw=2496,threshold=t['t'],bias=t['b'])
 cfg=L/'A8.json'
 p=dict(pop=113,nh=5000000,nd=2500000,block=50000,alpha=.0495,M=76,designs=[v])
 if cfg.exists():assert J(cfg)==p
 else:dum(cfg,p)
 print('locked',digest(cfg))
def order(p,q):return rng(p['pop'],q,2).permutation(75)
def batch(p,start,part):
 n=min(p['block'],p[part]-start)
 return n,rng(p['pop'],start,11 if part=='nh'else 12)
def run():
 cfg=L/'A8.json';p=J(cfg);path=R/'observed/A8';path.mkdir(parents=True,exist_ok=True)
 m=stage(100);spec=p['designs'][0];s,l=indices(m,spec)
 d,c,u=pattern(m,s,l);t=np.array(spec['threshold']);b=np.array(spec['bias'])
 a,r,v=full(s,l);off=(a[:,None]*v)@u.T
 err=max(abs(a-d).max(),abs(v-u).max(),abs(off-d[:,None]*c).max())
 assert err<1.e-8
 st=time.perf_counter();P=(c>1.e-8).astype(np.float64)
 for part in ('nh','nd'):
  for start in range(0,p[part],p['block']):
   file=path/(part+f'_{start:08d}.npz')
   if file.exists():continue
   n,gen=batch(p,start,part)
   mu=np.zeros((1,75))if part=='nh'else off[order(p,start)]
   out=np.empty((len(mu),n,3),dtype=np.uint8);h=hashlib.sha256()
   for pos in range(0,n,2500):
    nn=min(n-pos,2500)
    e=gen.standard_normal((nn,u.shape[1]))@u.T
    for j,m0 in enumerate(mu):
     Y=e+m0;acts=optimized(Y,d,P,t,b)
     if pos==0:
      ids,val=rule(Y[:48],d,c,t,b)
      assert np.array_equal(ids+128*val,acts[:48])
      h.update(Y[:48].tobytes())
     out[j,pos:pos+nn]=acts
   store(file,results=out,head=h.hexdigest())
   if start%500000==0 or part=='nd':print(part,start+n,round(time.perf_counter()-st,2),flush=True)
 data=dict(plan=digest(cfg),full_equilibrium_error=err,actions=integrity(path))
 f=K/'A8_动作摘要.json'
 if f.exists():assert J(f)['plan']==data['plan'] and J(f)['actions']==data['actions']
 else:dum(f,data)
def grade():
 cfg=L/'A8.json';p=J(cfg);folder=R/'observed/A8';seal=J(K/'A8_动作摘要.json')
 checkdir(folder,seal['actions']);assert seal['plan']==digest(cfg)
 m=stage(100)
 q=np.zeros((76,4),dtype=np.int64)
 for part in ['nh','nd']:
  for start in range(0,p[part],p['block']):
   x=npz(folder/(part+f'_{start:08d}.npz')).results
   n,_=batch(p,start,part);ix=[0]if part=='nh'else order(p,start)+1
   assert x.shape==(len(ix),n,3)
   for i,v in zip(ix,x):
    ids=v%128;alarm=ids[:,0]>0
    assert (ids[~alarm]==0).all()and (ids[alarm]>0).all()
    hits=(ids==i).any(1) if i else alarm
    stable=(v==i+128).any(1) if i else alarm
    q[i]+=[n,alarm.sum(),hits.sum(),stable.sum()]
 d=[]
 for i,(n,alarm,hits,safe)in enumerate(q):
  assert n==p['nd'if i else'nh']
  lo,hi=cp(safe,n,p['alpha']/(2*p['M']))
  d.append(dict(key='A8_k13',member1=i,role=m.role[i-1]if i else'healthy',n=n,alarms=alarm,hits=hits,target=safe,rate=safe/n,lo=lo,hi=hi,
       met=int(lo>=.8 if i else hi<=.05)))
 tab(T/'A8.csv',d)
 print('rate',d[0]['rate'],d[0]['hi'],min(i['lo']for i in d[1:]),sum(r['met'] for r in d))
if __name__=='__main__':
 for arg in sys.argv[1:]or ['run','grade']:
  {'lock':lock,'run':run,'grade':grade}[arg]()
