"""B40. A fixed-size independent accuracy check on all initially close five-station bounds."""
from trend_limit import *
def official():
 a=rows(ROOT/'核查/受压桁架_趋势上界.csv')
 assert len(a)==9009
 return [v for v in a if float(v['upper'])>=.798]
def deps():
 return {**stamps(),**{k:digest(ROOT/k) for k in ['plans/B40.md','plans/B37.json','核查/受压桁架_趋势上界.csv','src/trend_recheck.py']}}
def lock40():
 a=official();assert len(a)==46 and all(x['p']=='5'for x in a)
 path=L/'B40.json';assert not path.exists()
 dum(path,dict(inputs=deps(),conditions=[{k:v[k]for k in ('sequence','index0','loads','stations','upper')}for v in a],
        n=2097152,rate=J(L/'B37.json')['rates'],bins=8,seed=3230,block=8192,budget=.005))
 print(digest(path))
def full():
 cfg=J(L/'B40.json');assert cfg['inputs']==deps()
 p0=J(L/'B37.json');a=cfg['conditions'];rates=np.array(cfg['rate']);h=cfg['block'];blocks=cfg['n']//h
 assert blocks*h==cfg['n'] and len(a)==46 and len(rates)==9
 delta=cfg['budget']/(len(a)*len(rates));allparts=[];full=[]
 clock=time.perf_counter()
 for ix,loads in enumerate(p0['orders']):
  group=[r for r in a if int(r['sequence'])==ix+1]
  z=model0(loads);ss=np.array([np.fromstring(v['stations'],dtype=int,sep=' ')for v in group]);n=len(ss)
  assert all(v['loads']==label(loads)for v in group)
  obj=setup(z,ss,-1);means=np.zeros(n);terms=np.zeros((n,9));mx=np.zeros(n)
  print('B40',dev,'group',ix+1,n,'blocks',blocks,flush=True)
  for b in range(blocks):
   data=samples(5,ix,cfg['seed'],b,h)
   v=evaluate_set(obj,data,cfg['bins'],b%64==0)
   x=v[:,0]+np.minimum(.60,v[:,1]);mean=x.mean(1);m=x.max(1)
   sums=np.column_stack([np.log1p(t*(x/.23-1)).sum(1) for t in rates])
   for j,g in enumerate(group):
    allparts.append(dict(sequence=ix+1,index0=g['index0'],block=b,n=h,mean=mean[j],maximum=m[j],**{'log'+str(i+1):sums[j,i]for i in range(9)}))
   terms+=sums;means+=mean/blocks;mx=np.maximum(mx,m)
   if (b+1)%64==0:print(ix+1,b+1,round(time.perf_counter()-clock,2),flush=True)
  hi,j0=assessment(terms,cfg['n'],delta,rates)
  for j,r in enumerate(group):
   bound=min(hi[j],float(r['upper']))
   full.append(dict(sequence=ix+1,loads=r['loads'],index0=r['index0'],stations=r['stations'],n=cfg['n'],bins=cfg['bins'],delta=delta,
    mean=means[j],maximum=mx[j],best_t=rates[j0[j]],old=r['upper'],new=hi[j],fresh_excluded=int(hi[j]<.7999999),upper=bound))
  print('fresh maximum',hi.max(),flush=True)
  tab(K/'受压桁架_五站加密分块.csv',allparts)
 assert len(full)==46 and len(allparts)==46*256
 tab(T/'受压桁架_五站加密复核.csv',full)
 old=rows(ROOT/'核查/受压桁架_趋势上界.csv')
 summaries=[]
 for i,seq in enumerate(p0['orders'],1):
  g=[r for r in old if int(r['sequence'])==i and r['p']=='5'];assert len(g)==2002
  sub=[r for r in full if r['sequence']==i]
  keep=[v for v in g if float(v['upper'])<.798];assert len(keep)+len(sub)==2002
  k=max(keep+sub,key=lambda t:float(t['upper']))
  summaries.append(dict(sequence=i,loads=label(seq),p=5,layouts=2002,refined=len(sub),original=max(float(v['upper'])for v in g),
    retained=max(float(v['upper'])for v in keep),fresh=max(v['new']for v in sub),upper=k['upper'],stations=k['stations']))
 tab(T/'受压桁架_五站复核汇总.csv',summaries)
 print('B40 finished',round(time.perf_counter()-clock,1),max(float(a['upper'])for a in summaries),flush=True)
if __name__=='__main__':
 if '--register'in sys.argv:lock40()
 else:full()
