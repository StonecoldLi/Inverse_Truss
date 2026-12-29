"""Effect of improving load, temperature and settlement records. Full projection on four supports."""
from support_precision import *
from score import torch
def plan():
 f=L/'B20.json';src=L/'B19.json'
 if f.is_file():
  v=J(f);assert v['protocol']==digest(L/'B20.md')and v['origin']==digest(src);return v
 specs=[]
 for a,f1,t,s in [(2,1,1,1),(2,2,1,1),(2,1,2,1),(2,1,1,2),(2,1,1,4),(2,2,2,2),(3,1,1,1)]:
  base=pick(J(src)['designs'],rule='all',p=a)
  specs.append(dict(base,force_sd=.05/f1,temp_sd=.05/t,support_sd=2./s,
   budget=8*f1*f1+3*t*t+4*s*s,key=f'B20_{len(specs)+1:03}',boost=0.,center=44.))
 cfg=dict(pop=2302,n0=160000,n1=180000,n2=250000,origin=digest(src),protocol=digest(L/'B20.md'),designs=specs,M=210,qt=.954,ties=1.e-8,
  conditions=[*scenarios,*[f'{s}_{j}'for j in [2,3,4]for s in ('support','all','drift')]])
 dum(f,cfg);return cfg
def run():
 p=plan();folder=R/'observed/B20';folder.mkdir(exist_ok=True,parents=True)
 print('B20',dev,digest(L/'B20.json'),flush=True)
 for d in p['designs']:
  t0=time.perf_counter()
  key=d['key'];z=setup20(d);f=Reduced(z);temp=folder/key;temp.mkdir(exist_ok=True)
  quant=[]
  def ev(sc,part):
   t=simulate(z,p,sc,part)
   return cat([f.solve(y,b)for y,b in obs(z,t,p['pop'],part,4096)])
  for sc in p['conditions']:
   dest=temp/(sc+'_cal.npz')
   if not dest.exists():store(dest,u=ev(sc,0)['score'])
   quant.append(float(np.quantile(npz(dest).u,p['qt'],method='higher')))
  threshold=max(quant)
  for j,sc in enumerate(p['conditions']):
   dest=temp/(sc+'_held.npz')
   if dest.exists():continue
   h=ev(sc,1)['score'];o=ev(sc,2)
   store(dest,h=h,u=o['score'],pre=o['pre'],threshold=threshold)
   if (j+1)%5==0:print(key,sc,round(threshold,7),round(time.perf_counter()-t0,2),flush=True)
  del f,z;torch.cuda.empty_cache()
 seal=dict(plan=digest(L/'B20.json'),actions=integrity(folder))
 info=K/'B20_动作摘要.json'
 if not info.exists():dum(info,seal)
 else:assert J(info)==seal
def grade():
 p=plan();folder=R/'observed/B20';seal=J(K/'B20_动作摘要.json')
 assert seal['plan']==digest(L/'B20.json');checkdir(folder,seal['actions'])
 all0=[];rep=[];base={};paired=[]
 for d in p['designs']:
  z=setup20(d);key=d['key'];tmp=folder/key
  threshold=max(float(np.quantile(npz(tmp/(sc+'_cal.npz')).u,p['qt'],method='higher'))for sc in p['conditions'])
  common=dict(key=key,p=d['p'],raw=d['scalar_reads'],aux=z.k,threshold=threshold,force_sd=d['force_sd'],temp_sd=d['temp_sd'],support_sd=d['support_sd'],budget=d['budget'])
  block=[]
  for sc in p['conditions']:
   x=npz(tmp/(sc+'_held.npz'));truth=simulate(z,p,sc,2)
   assert float(x.threshold)==threshold
   h=x.h>threshold;ok=(x.u>threshold)&(x.pre==truth.i[:,None]+1).any(1)
   if key=='B20_001':base[sc]=ok,h,truth.i
   else:
    o,b,j=base[sc];assert np.all(truth.i==j)
    paired.append(dict(key=key,scenario=sc,gain=int((ok&~o).sum()),loss=int((o&~ok).sum()),n=len(o),
                       more_fp=int((h&~b).sum()),less_fp=int((b&~h).sum()),nh=len(b)))
   r=dict(**common,scenario=sc,**metric(int(h.sum()),int(ok.sum()),len(h),len(ok),p['M']))
   block.append(r);all0.append(r)
  rep.append(dict(**common,high=max(x['ahi']for x in block),low=min(x['lo']for x in block),all15=int(all(x['joint']for x in block)),tested=sum(x['joint']for x in block),
     limiting_sc=min(block,key=lambda a:a['lo'])['scenario'],failure_sc=max(block,key=lambda a:a['ahi'])['scenario']))
  print(key,rep[-1]['high'],rep[-1]['low'],rep[-1]['tested'],flush=True)
 assert 2*len(all0)==p['M'];tab(T/'B20.csv',rep);tab(T/'B20_details.csv',all0);tab(T/'B20_paired.csv',paired)
if __name__=='__main__':
 if '--grade'not in sys.argv:run()
 grade()
