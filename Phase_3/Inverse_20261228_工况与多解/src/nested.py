"""Prospective validation for each prefix of the nested designs. Monitored nuisance, conservative numerical ties."""
from conditions import *
from condition_score import tt,npy,dev,torch,Profile,dynevidence
from score import cut96,cat,finish
class Reduced:
 def __init__(self,z):
  self.q=q=z.q;self.h=z.h;self.n=z.n;self.k=k=z.k;self.m=m=len(z.m.w)
  A=z.A*z.tau
  U,s,V=np.linalg.svd(np.vstack([A,np.eye(k)]),full_matrices=False)
  assert s.min()>.99
  self.A=tt(A);self.pinv=tt((V.T/s)@U.T)
  self.tau=z.tau
  self.E=tt(z.V)
  self.t0=tt(z.N0);self.mat=tt((z.Jx*z.tau).reshape(m*q,k))
  # q by q Gram per member. Subtract the projection onto the fitted nuisance basis.
  a=np.einsum('mi,qik->mqk',z.V,U[:z.n].reshape(q,z.h,k))
  G=np.einsum('mi,mi->m',z.V,z.V)[:,None,None]*np.eye(q)[None]-a@a.transpose(0,2,1)
  self.gram=tt(G);self.r=z.m.rho
  self.l=tt(.1/(1-.1*self.r));self.u=tt(.25/(1-.25*self.r));self.lw=tt(np.log(z.m.w))
 def solve(self,y,aux):
  X=tt(np.hstack((y,aux/self.tau)))
  b=X@self.pinv.T
  R=X[:,:self.n]-b@self.A.T
  N=(b@self.mat.T).view(len(y),self.m,self.q)+self.t0
  T=(R.reshape(-1,self.h)@self.E.T).reshape(len(y),self.q,self.m).transpose(1,2)
  B=(T*N).sum(2)
  A=(N*(N.transpose(0,1)@self.gram).transpose(0,1)).sum(2)
  logs,_=dynevidence(A,B,self.l,self.u,self.lw)
  z,ix=torch.topk(logs,4,sorted=True);z=npy(z);ix=npy(ix)
  assert np.isfinite(z).all()
  o=finish(z,ix)
  cut=(z[:,:3]-z[:,1:])>1.e-8;n=np.max(cut*np.arange(1,4),axis=1)
  pre=np.where(np.arange(3)<n[:,None],ix[:,:3]+1,0).astype(np.int16)
  lead=np.where(cut[:,0],ix[:,0]+1,0).astype(np.int16)
  return dict(score=o['score'],pre=pre,lead=lead,changeL=(lead!=o['lead']),change3=(pre!=o['pre']).any(1))
def designs(tag):
 out=[]
 for g in anchors:
  if tag=='B2':
   a,b=[frozen(g,k)for k in ('lean','plus')]
   assert a['stations1']==b['stations1'][:a['p']]
   m,s,l,P,axes,sig,r=parse(b);z=Design(m,P,sig,axes,r)
   periods=range(a['p'],len(s)+1)
  else:
   d=pick(J(L/'Budget.json')['designs'],g=g,compare='search_k8')
   m,s,l,P,axes,sig,r=parse(d);z=Design(m,P,sig,axes,r,8)
   p=len(s);q=min(len(m.nodes),max(4,math.ceil(p*1.5)))
   periods=(p,q);s=greedy(z.A*z.B[l].sum(0),z.w,q,seed=s)
  for n in periods:
   out.append(dict(key=f'{tag}_G{g}_p{n}',noise_width=3*len(s),**z.asdict(s[:n],l)))
 return out
def check(z,F):
 t=cases(z,20,60,'all',2);y,x=next(obs(z,t,60,2));o=F.solve(y,x)
 ref=Profile(z,'track');a,_=ref.solve(y,x)
 err=np.max(abs(o['score']-a['score'])/np.maximum(1.,abs(a['score'])))
 assert err<1.e-6,err
 return err
def evaluate(z,F,p,group,part):
 n=p['n'+str(part)];t=cases(z,n,p['pop'],group,part)
 rec=cat([F.solve(y,x)for y,x in obs(z,t,p['pop'],part,768)])
 return rec
def do(tag):
 cfg=L/(tag+'.json');folder=R/'observed'/tag;folder.mkdir(exist_ok=True,parents=True)
 items=designs(tag);M=len(items)*12;assert M=={'B2':564,'B3':96}[tag]
 p=dict(pop=51 if tag=='B2'else 52,n0=40000,n1=30000,n2=40000,M=M,qt=.96,main='track',ties=1.e-8,designs=items)
 if cfg.exists():assert J(cfg)==p
 else:dum(cfg,p)
 print('locked',tag,dev,digest(cfg),flush=True)
 for item in items:
  dest=folder/(item['key']+'.npz')
  if dest.exists():continue
  ts=time.perf_counter();z=setting(item);z.noise_width=item['noise_width'];f=Reduced(z);err=check(z,f)
  data={'err':err};cuts=[]
  for sc in ('clean','all','drift'):
   x=evaluate(z,f,p,sc,0)['score'];data[sc+'_cal']=x;cuts.append(cut96(x))
  u=data['threshold']=max(cuts)
  for sc in scenarios:
   H=evaluate(z,f,p,sc,1);A=evaluate(z,f,p,sc,2)
   data[sc+'_H']=H['score']
   for k,v in A.items():data[sc+'_'+k]=v
  store(dest,**data)
  print(item['key'],round(u,3),round(err,12),'sec',round(time.perf_counter()-ts,1),flush=True)
  del data,z,f;torch.cuda.empty_cache()
 dum(K/(tag+'_动作摘要.json'),dict(plan=digest(cfg),actions=integrity(folder)))

def grade(tag):
 cfg=L/(tag+'.json');folder=R/'observed'/tag;seal=J(K/(tag+'_动作摘要.json'))
 p=J(cfg);assert seal['plan']==digest(cfg);checkdir(folder,seal['actions']);details=[];out=[]
 for x in p['designs']:
  key=x['key'];d=vars(npz(folder/(key+'.npz')));z=setting(x)
  u=float(d['threshold']);assert u==max(cut96(d[y+'_cal'])for y in ('clean','all','drift'))
  group=[]
  for sc in scenarios:
   i=cases(z,p['n2'],p['pop'],sc,2).i
   a=d[sc+'_score']>u;first=a&(d[sc+'_lead']==i+1)
   hits=a&(d[sc+'_pre']==i[:,None]+1).any(1)
   fa=(d[sc+'_H']>u)
   r=dict(key=key,g=x['g'],p=x['p'],n=x['n'],k=x['k'],r=x['r'],P=x['P_kN'],aux=z.k,raw=x['scalar_reads'],threshold=u,err=d['err'].item(),overlap=len(set(x['stations1'])&set(x['load_nodes1'])))
   row=dict(**r,scenario=sc,**metric(fa.sum(),hits.sum(),len(fa),len(hits),p['M']),first=first.mean(),alarm=a.mean(),
     lead_changed=int((a&d[sc+'_changeL']).sum()),list_changed=int((a&d[sc+'_change3']).sum()))
   details.append(row);group.append(row)
  out.append(dict(**r,low=min(q['lo']for q in group),high=max(q['ahi']for q in group),alpha_max=max(q['alpha']for q in group),r3_min=min(q['R3']for q in group),
    worst_r3=min(group,key=lambda i:i['R3'])['scenario'],passes=sum(q['joint']for q in group),all6=int(all(q['joint']for q in group))))
 tab(T/(tag+'_six.csv'),details);tab(T/(tag+'.csv'),out)
 for g in anchors:print(g,[q['p']for q in out if q['g']==g and q['all6']])
if __name__=='__main__':
 for tag in sys.argv[1:]or['B2','B3']:
  do(tag);grade(tag)

