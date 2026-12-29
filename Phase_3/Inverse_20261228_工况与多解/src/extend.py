from pilot import *
from formal import freeze,score_family,grade
def tasks():
 b=rows(T/'四十座_站数上下界.csv') if (T/'四十座_站数上下界.csv').exists()else None
 if b is None:
  from summary_tables import a_matrix
  b=a_matrix()[0]
 return [(int(x['g']),float(x['P_kN']),float(x['sigma_um']))for x in b
    if (float(x['P_kN']),float(x['sigma_um']))in [(2.5,1.25),(80.,5.)]and int(x['excluded_through'])<int(x['n'])]
def prepare():
 (R/'pilot').mkdir(exist_ok=True)
 a=[];menu=tasks();print(len(menu),'unexcluded',dev,flush=True)
 for g,P,s in menu:
  a0=R/'pilot'/(stem(P,s,'XYZ',g)+'.json')
  if not a0.exists():design_case(stage(g),P,s,'XYZ')
  z=J(a0)
  a.append(('main',z['main']['origin'],z['main']))
  if z['adj']:a.append(('p_minus_1',z['adj']['origin'],z['adj']))
  torch.cuda.empty_cache()
 freeze('Extend',139,60000,50000,50000,a)
if __name__=='__main__':
 import torch
 if 'small' in sys.argv:
  (R/'pilot').mkdir(exist_ok=True)
  for g,P,s in tasks():
   if g>=100:design_case(stage(g),P,s,'XYZ')
  sys.exit(0)
 if not (L/'Extend.json').exists():prepare()
 if 'lock'in sys.argv:sys.exit(0)
 if 'subset'in sys.argv:
  from formal import getfolder,infer_one
  folder=getfolder('Extend');m=L/'Extend.json';p=J(m)
  for d in sorted(p['designs'],key=lambda d:d['n']):
   if d['n']>130:continue
   if (folder/(d['key']+'.npz')).exists():continue
   st=time.perf_counter();h=infer_one(d,p,folder)
   (folder/(d['key']+'.sha')).write_text(h+' '+digest(m),encoding='ascii')
   print(d['key'],d['g'],d['p'],dev,round(time.perf_counter()-st,1),flush=True)
  sys.exit(0)
 score_family('Extend');grade('Extend')
