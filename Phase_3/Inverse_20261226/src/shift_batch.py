from plans import *
from evaluate import check
import subprocess
for key,name,graphs,arms in [(601,'shift',list(range(25,55)),['R']),(602,'hybrid',families['cyl'],['J','JG']),(603,'shiftT',families['truss'],['R'])]:
 specs={a+'_'+(p or 'raw')+'_'+(s or 'clean'):dict(arm=a,project=p,shift=s) for a in arms for p in ('','proj') for s in ('','load','temp','grad','support','all')}
 save(name,key,graphs,10000,specs)
 r=OUT/'runs'/name
 if not r.exists():
  with open(OUT/f'logs/{name}.log','w',encoding='utf8') as log:
   print(name,time.strftime('%T'),flush=True)
   subprocess.run([sys.executable,'-B','-u',str(DIR/'src/perturb.py'),name],check=True,stdout=log,stderr=subprocess.STDOUT)
 check(r)
 cuts=readj(r/'cuts.json');meta=[]
 for k in specs:
  base=k.rsplit('_',1)[0]+'_clean'
  assert abs(cuts[k+'_960']['tau']-cuts[base+'_960']['tau'])<1e-9
  for g in graphs:
   v=readj(r/f'channel/{k}_{g}.json')['meta']
   meta.append(dict(g=g,config=k,**v))
 tab(r/'retention.csv',meta)
