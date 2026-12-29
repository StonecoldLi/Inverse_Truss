"""Independent infill along previously chosen nested layouts."""
from limit_test import run
from core import *
def lock():
 path=L/'B18.json'
 if path.is_file():
  assert J(path)['protocol']==digest(L/'B18.md')
  return
 out=[]
 for name,prefix,eta,frames in [
 ('B9_007',(45,50),0.,4),('B9_007',(59,65),.10,4),
 ('B9_013',(22,24),0.,4),('B9_013',(26,29),.10,4),
 ('B9_020',(21,24),0.,4),('B9_020',(26,29),.10,4),
 ('B6_G35_p50',(44,50),.10,8),('B6_G45_p40',(34,40),.10,8),
 ('B7_018',(11,16),0.,None),('B9_021',(6,8),0.,None),('B9_021',(17,24),.10,None)]:
  x=pick(J(L/(name.split('_')[0]+'.json'))['designs'],key=name)
  for j in range(prefix[0],prefix[1]+1):
   p=j if frames else 1;r=frames or j
   assert p<=len(x['stations1']) and x['frame_sd']==1.25 and x['P_kN']==9.95
   item=dict(x,key=f'B18_{len(out)+1:03}',origin=name,p=p,r=r,scalar_reads=6*p*r*x['k'],stations1=x['stations1'][:p],eta=eta,sigma=1.25*math.sqrt(1+(r-1)*eta))
   out.append(item)
 assert len(out)==59 and all(not set(d['stations1'])&set(d['load_nodes1'])for d in out)
 for d in J(L/'B9.json')['designs']:
  if d['g']==100:continue
  a=next(u for u in out if u['g']==d['g'] and u['k']==16)
  m=min(d['p'],a['p'])
  assert d['load_nodes1']==a['load_nodes1'] and a['stations1'][:m]==d['stations1'][:m]
 cfg=dict(pop=2280,n0=50000,n1=40000,n2=60000,M=708,qt=.96,main='track',ties=1.e-8,designs=out,protocol=digest(L/'B18.md'))
 dum(path,cfg)
def summary():
 a=J(L/'B18.json');results=rows(T/'B18.csv')
 groups={}
 for d in a['designs']:
  key=(d['g'],d['k'],d['eta'])
  c=(d['r'] if d['g']==100 else d['p'])
  groups.setdefault(key,[]).append((c,pick(results,key=d['key'])))
 items=[]
 for (g,k,eta),v in groups.items():
  good=[(c,r)for c,r in v if int(r['all6'])];c,w=min(good)if good else (None,{})
  adj=next((r for j,r in v if c and j==c-1),{})
  items.append(dict(g=g,k=k,eta=eta,choice='pairs'if g==100 else'stations',min_test=v[0][0],max_test=v[-1][0],
   first=c,key=w.get('key'),raw=w.get('raw'),extra=w.get('aux'),high=w.get('high'),low=w.get('low'),lower_adjacent=adj.get('low'),passed=len(good)))
  print(items[-1],flush=True)
 tab(T/'B18_first.csv',items)
if __name__=='__main__':
 lock()
 if '--lock'not in sys.argv:
  if '--summary'not in sys.argv:run('B18')
  summary()

