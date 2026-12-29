"""A8a. A bounded Gaussian integral certificate for the common alarm event."""
from dual_probe import *
from guarantee_check import full
def fixed():
 g=stage(100);p=J(R/'A7/dual_pilot.json');v=[]
 for rank in range(4):
  c=prep(g,12,rank);v0=c.row
  assert float(v0['lower'])<=.0500001
  if rank<2:
   d=pick(p,k=12,idx=rank);assert d['members1']==(c.x+1).tolist();t=d['t']
  else:t=pilot(c,19,81).tolist()
  v.append(dict(row0=rank,sites1=json.loads(c.row['sites1']),loads1=json.loads(c.row['loads1']),order1=(c.x+1).tolist(),t=t))
 assert float(rows(T/'A8_pair12.csv')[4]['lower'])>.0500001
 cfg=L/'A8dual.json';o=dict(pop=110,alpha=.0005,n=2**25,designs=v)
 if cfg.exists():assert J(cfg)==o
 else:dum(cfg,o)
 print('fixed',digest(cfg))
def validate():
 cfg=L/'A8dual.json';p=J(cfg)
 g=stage(100);out=[];n=p['n']
 for j,x in enumerate(p['designs']):
  c=prep(g,12,j)
  assert list(c.x+1)==x['order1'] and list(g.nodes[c.s]+1)==x['sites1']and list(g.nodes[c.l]+1)==x['loads1']
  a,b,u=full(c.s,c.l);err=max(np.max(abs(a[c.x]-c.d)),np.max(abs((u[c.x]@u[c.x].T)-c.r)))
  assert err<1.e-8
  t=np.array(x['t']);d=c.d
  w=np.exp(d*(.5*d-t))
  gen=rng(p['pop'],j,10);root=np.linalg.cholesky(c.r).T
  assert np.max(abs(root.T@root-c.r))<1.e-11
  print('case',j,digest(cfg),flush=True);ts=time.perf_counter()
  sm=[];ss=[]
  for _ in range(n//32768):
   Z=gen.standard_normal((32768,len(t)))@root
   X=np.exp(np.minimum((Z-t)*d,0.))
   val=X.sum(1).clip(0,1)
   assert np.isfinite(val).all()
   sm.append(val.sum());ss.append(np.dot(val,val))
  assert len(sm)*32768==n
  cost=.2*w.sum();v=math.fsum(sm)/n;penalty=np.sqrt(np.log(len(p['designs'])/p['alpha'])/(2*n))
  out.append(dict(row0=j,k=12,p=8,sites1=x['sites1'],loads1=x['loads1'],n=n,mean=v,cost=cost,estimate=v-cost,epsilon=penalty,safety=1.e-7,
     lower=v-cost-penalty-1.e-7,std=np.sqrt(math.fsum(ss)/n-v*v),assembly_error=err,config=digest(cfg)))
  print(round(time.perf_counter()-ts,2),out[-1]['lower'],flush=True)
 tab(T/'A8_dual12.csv',out)
if __name__=='__main__':
 if 'lock'in sys.argv[1:]:fixed()
 validate()
