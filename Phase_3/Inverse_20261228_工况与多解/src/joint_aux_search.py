"""ED exploratory placement. All post-selection tests use another population."""
from itertools import combinations
from joint_aux_trial import *
def shortlist(p):
 d=layoutED(p);m,ss,ll,P,a,f,r=parse(d);u=Design(m,P,f,a,r)
 sites=np.arange(u.n);ix=np.asarray(list(combinations(range(u.n-p),8)))
 rec=[];n=0
 for st in combinations(sites,p):
  st=list(st);s=np.setdiff1d(sites,st)
  x=u.B[s[ix]].sum(1)*u.A[st].sum(0)
  v=1.-(1./(1.+x))@u.w
  j=int(v.argmax());n+=len(v);rec.append((v[j],st,s[ix[j]]))
 print('enumerated',p,n,len(rec),flush=True)
 return [dict(d,key=f'scan_{p}_{k+1:03}',stations1=(1+m.nodes[s]).tolist(),load_nodes1=(1+m.nodes[l]).tolist(),proxy=float(u0),enum=n)for k,(u0,s,l)in enumerate(sorted(rec,key=lambda v:-v[0]))]
def score(d,rank):
 z=setED(d);p=dict(pop=2421+rank,n0=[2400,12000][rank],n2=[3200,17000][rank],repeats=[1])
 seq=['clean']if not rank else ['clean','drift_4','support_4']
 cal=[infer(z,p,s,0)['0_1_score']for s in seq]
 threshold=max(np.quantile(x,.96,method='higher') for x in cal)
 out=[]
 for s in seq:
  c=infer(z,p,s,2);t=simulate(z,p,s,2)
  for k in [1,2]:
   raw=f'{k}_1_';right=(c[raw+'member']==t.i+1)&(c[raw+'kind']==k)&(c[raw+'score']>threshold)
   out.append(right.mean())
 return min(out)
def main():
 t=time.perf_counter();rec=[]
 for p in [2,3]:
  chosen=shortlist(p)[:26]
  chosen.append(layoutED(p))
  a=[]
  for v in chosen:
   vals=dict(key=v['key'],p=p,scanned=v.get('enum',0),proxy=v.get('proxy',''),stations=' '.join(map(str,v['stations1'])),loads=' '.join(map(str,v['load_nodes1'])),first=score(v,0),second='')
   a.append((vals,v))
  print(p,'round 1',round(time.perf_counter()-t,2),flush=True)
  for i,(item,v)in enumerate(sorted(a,key=lambda x:-x[0]['first'])[:5]):
   item['second']=score(v,1)
   print(p,item['key'],item['stations'],item['second'],round(time.perf_counter()-t,2),flush=True)
  rec.extend(q[0]for q in a)
 tab(K/'ED_站载搜索.csv',rec)
if __name__=='__main__':main()
