"""Additional predeclared horizontal support sets and frame-pair sufficient statistics."""
from plans import *
from batch import job
from evaluate import check
import subprocess
def run():
 dic={a+'_'+s:dict(project=a,shift='' if s=='clean' else s) for a in ('first','both','full') for s in ('clean','other','third')}
 save('locations',607,list(range(25,55)),30000,dic,primary=list(dic))
 r=OUT/'runs/locations'
 if not r.exists():
  with open(OUT/'logs/locations.log','w',encoding='utf8') as log:
   subprocess.run([sys.executable,'-B','-u',str(DIR/'src/perturb3.py'),'locations'],check=True,stdout=log,stderr=subprocess.STDOUT)
 check(r);cuts=readj(r/'cuts.json')
 meta=[]
 for k,v in dic.items():
  assert abs(cuts[k+'_960']['tau']-cuts[v['project']+'_clean_960']['tau'])<1e-9
  for g in range(25,55):
   h=readj(r/f'channel/{k}_{g}.json')['meta']
   ok=h['support'] in h['allowed']
   if ok:assert h['residual_norm']<1.e-6
   meta.append(dict(g=g,key=k,included=int(ok),**h))
 tab(OUT/'tables/support_basis.csv',meta)
 rep={}
 for ax,ps,m in [('Z',[100],[2,3,4,6]),('Z',[70,85],[3,4,6]),('XYZ',[35,55,70],[2,3])]:
  for p in ps:
   for n in m:rep[f'{ax}{p}x{n}']=dict(axes=ax,pct=p,sd=1.25/np.sqrt(n),pairs=n,shared=False)
 rep['Z100_common']=dict(axes='Z',pct=100,sd=1.25*np.sqrt(.625),pairs=4,shared=True)
 assert len(rep)==17
 save('frames',608,families['cyl'],30000,rep,primary=list(rep))
 job('frames')
 rows=[];r=OUT/'runs/frames'
 for z in readt(r/'summary.csv'):
  s=rep[z['config']];mult=(s['pairs']+1)/2 if s['shared'] else s['pairs']
  c=[int(int(q['cost'])*mult) for q in readt(r/'by_graph.csv') if q['config']==z['config']]
  rows.append(dict(**s,min_read=min(c),mean_read=np.mean(c),max_read=max(c),**z))
 tab(OUT/'tables/repeats.csv',rows)
if __name__=='__main__':run()
