from plans import *
from batch import job
from evaluate import check
import subprocess
def main():
 dic={f'{p}_{s}':dict(shift=s if s!='clean' else '',project=p) for p,s in [('five','all'),('six','clean'),('six','all'),('six','other')]}
 save('coupled_bias',605,list(range(25,55)),30000,dic,primary=list(dic))
 r=OUT/'runs/coupled_bias'
 if not r.exists():
  with open(OUT/'logs/coupled_bias.log','w',encoding='utf8') as log:
   subprocess.run([sys.executable,'-B','-u',str(DIR/'src/perturb2.py'),'coupled_bias'],check=True,stdout=log,stderr=subprocess.STDOUT)
 check(r)
 for j,f in enumerate(['sphere','flat']):
  if not (OUT/f'runs/val_{f}/summary.csv').exists():continue
  a=readj(OUT/f'plans/val_{f}.json')['spec']
  spec={}
  for axis in ('Z','XYZ'):
   h=max(int(k[len(axis):]) for k in a if k.startswith(axis) and '_s' not in k)
   for k in pct:
    if k>h:spec[axis+str(k)]=dict(arm='R',pct=k,axes=axis)
  if not spec:continue
  save('further_'+f,610+j,families[f],30000,spec,primary=list(spec))
  job('further_'+f)
if __name__=='__main__':main()
