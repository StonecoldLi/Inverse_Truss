"""Sequentially discard fixed layouts using simultaneous numerical upper confidence bounds."""
from tilted import *
levels=[.05,.2,.6,1.8,5.,15.]
sizes=[8192*4**i for i in range(6)]
delta=.005/(8839*6*7)
def lower(mn,u,b,n):
 a=[kl_lower(mn,b,n,delta)];crit=math.log(1/delta)
 assert np.all(u+1.e-10>=mn*mn) and np.all(mn>=0.) and (mn<=b).all()
 for t in levels:
  lo=mn*0.;hi=np.minimum(mn,.999/t)
  for step in range(44):
   p=.5*(lo+hi)
   e=t*(mn-p)-.5*t*t*(u-2.*p*mn+p*p)/(1.-t*p)
   reject=n*e>crit+1.e-6
   lo=np.where(reject,p,lo);hi=np.where(reject,hi,p)
  a.append(lo)
 vals=np.asarray(a)
 return vals.max(0),vals.argmax(0)
def prep():
 q=dict(sizes=sizes,levels=levels,delta=delta,digest=digest(L/'A10.md'),pops=[159+i for i in range(6)],
        lambda_P2=.21,lambda_Z4=.145,cap=[.5,1.5,4.],h=[192,384,768],bins=[96,192,384],limit=.7999999)
 f=L/'A10.json'
 if f.exists():assert J(f)==q
 else:dum(f,q)
 return q
def desc(m,z,v):
 i=v['i'];c=z.C[i]
 return {**v,'type':('2站4分向'if z.P[i]==2 else'4竖向'),'sensors':' '.join(str(m.nodes[q//3]+1)+'XYZ'[q%3]for q in c),
     'loads':' '.join(str(a)for a in m.nodes[z.L[i]]+1),'simple_upper':z.UB[i]}
def check():
 plan=prep();m=stage(100);z=select();t=time.perf_counter()
 ids=np.arange(len(z.P));hist=[];results={};total=[]
 for stageid,n in enumerate(sizes):
  if not len(ids):break
  pop=plan['pops'][stageid];num=stageid//2;cap=plan['cap'][num];h=plan['h'][num];bins=plan['bins'][num]
  used=0;acc=[np.zeros(len(ids)) for _ in range(3)];bs=[72,48,24][num]if use_cuda else 8
  l=np.where(z.P[ids]==2,plan['lambda_P2'],plan['lambda_Z4'])
  while used<n:
   count=min(n-used,524288)
   y=draws(count,pop,used//524288)
   for k in range(0,len(ids),bs):
    ix=slice(k,k+bs)
    vals=calc(m,z,ids[ix],h,bins,l[ix],np.full_like(l[ix],cap),y,not k and not used)
    for q,v in zip(acc,vals):q[ix]+=v*(count/n)
    if k%(bs*30)==0:print('part',stageid,len(ids),used,k,'time',round(time.perf_counter()-t,2),flush=True)
   del y
   used+=count
  base,mn,u=acc
  lb,col=lower(mn,u,np.full_like(l,cap),n)
  ub=1+.15*l-base-lb
  for j,i in enumerate(ids):
   item=dict(i=i,round=stageid+1,n=n,h=h,bins=bins,lambda0=l[j],cap=cap,baseline=base[j],mc=mn[j],m2=u[j],L=lb[j],test=col[j],upper=ub[j],excluded=int(ub[j]<plan['limit']))
   hist.append(item)
   if i not in results or ub[j]<results[i]['upper']:results[i]=item
  for p in [2,4]:
   ok=z.P[ids]==p
   if ok.any():
    rec=dict(round=stageid+1,p=p,n=n,layouts=int(ok.sum()),survivors=int(np.sum(ub[ok]>=plan['limit'])),max_upper=ub[ok].max(),
                    max_point=(1+.15*l-base-mn)[ok].max(),time=round(time.perf_counter()-t,1))
    total.append(rec);print(rec,flush=True)
  tab(K/'A10_历轮.csv',hist);tab(T/'A10.csv',total)
  ids=ids[ub>=plan['limit']]
 rr=[desc(m,z,results[i])for i in range(len(z.P))]
 tab(K/'A10_共同报警上界.csv',rr)
 for p in [2,4]:
  data=[r for r in rr if z.P[r['i']]==p]
  print('max',max(data,key=lambda a:a['upper']),flush=True)
def jointly():
 v=[]
 for tag in ['A9','A11']:
  for d in rows(T/(tag+'.csv')):
   lo=cp(int(d['hits']),int(d['nd']),.045/22)[0];hi=cp(int(d['fa']),int(d['nh']),.045/22)[1]
   v.append(dict(key=d['key'],p=d['p'],channels=d['channels'],sensors=d['sensors'],loads=d['loads'],overlap=d['overlap'],raw=d['raw'],alpha=d['alpha'],R3=d['R3'],ahi_all=hi,lo_all=lo,joint_all=int(hi<=.05 and lo>=.8)))
 assert len(v)==11
 tab(T/'A9_A11联合校正.csv',v)
if __name__=='__main__':
 if '--join'not in sys.argv:check()
 if (T/'A11.csv').exists():jointly()

