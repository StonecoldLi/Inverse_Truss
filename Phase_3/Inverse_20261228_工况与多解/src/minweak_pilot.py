"""B32 development only. Re-use B28 decision rule, change the layout and count. No validation samples."""
from response_pilot import *
from weak_run import evaluate
def candidate(key,origin,f=10,t=1,s=3,guard=1.25,cz=4.1,ct=8.,cf=3.64,remove=5.2):
 d=pick(J(L/(origin.split('_')[0]+'.json'))['designs'],key=origin)
 z=make(d['g'],[f,t,s],cf,ct,cz,remove,guard)
 z.update(**{k:d[k]for k in ('stations1','load_nodes1','down_kN','p','scalar_reads','noise_width')})
 z.update(key=key,origin=origin,rule='assisted')
 return z
def probe(d,n,dev,qs):
 z=configure(setting(d));sol=Assisted(z)
 p=dict(pop=dev+1,cal=dev,n0=n,n1=n,n2=n)
 cuts=np.max([np.quantile(evaluate(z,sol,p,sc,0).score,qs,method='higher')for sc in scenarios],axis=0)
 out=[]
 for sc in ALL:
  for phase in (1,2):
   v=evaluate(z,sol,p,sc,phase);gt=generate(z,n,p['pop'],sc,phase)
   correct=v.flags==classes(z,gt);ok=correct.all(1)
   for q,cut in zip(qs,cuts):
    ev=v.score<=cut if phase==1 else (v.score>cut)&(v.ids==gt.i[:,None]+1).any(1)
    out.append(dict(key=d['key'],origin=d['origin'],budget=d['budget'],dev=dev,n=n,q=q,cut=cut,scenario=sc,phase=phase,force=correct[:,0].mean(),T=correct[:,1].mean(),Z=correct[:,2].mean(),accuracy=ok.mean(),single=ev.mean(),joint=(ev&ok).mean()))
  print(d['key'],sc,n,[(q['phase'],*[round(q[k],4)for k in ['force','T','Z','accuracy','single','joint']])for q in (out[-len(qs)*2],out[-len(qs)])],flush=True)
 for q,cut in zip(qs,cuts):
  print('pilot',d['key'],q,cut,[min((u['joint'],u['scenario'])for u in out if u['q']==q and u['phase']==k)for k in [1,2]],flush=True)
 return out
if __name__=='__main__':
 n=int(sys.argv[1]);dev=int(sys.argv[2]);vec=[]
 for a in sys.argv[3:]:
  source,f,t,s,guard,cz,ct,cf=a.split(',')
  d=candidate('draft_'+a,source,int(f),int(t),int(s),float(guard),float(cz),float(ct),float(cf))
  vec.extend(probe(d,n,dev,[.962,.960,.957,.965,.972,.980]))
 tab(K/f'B32_选型_{dev}.csv',vec)
