from formal import *
from pilot import stem,menu
def selected(g,P=50.,s=1.25,a='XYZ',k=4,r=4):
 return J(R/'pilot'/(stem(P,s,a,g,k,r)+'.json'))
def compare():
 a=[]
 for g in anchors:
  d=selected(g)['main']
  m,s,l,P,axes,sd,r=parse(d);p=len(s);z=Design(m,P,sd,axes,r)
  l0=spread(m);s0=far(m)[:p]
  ss=z.stations(l0,p,nswap=6);ll=z.loads(s0)
  for tag,st,ld in [('geo',s0,l0),('sites',ss,l0),('loads',s0,ll),('joint',s,l)]:
   a.append(('vs_'+tag,'geometry'if tag=='geo'else 'optimized',z.asdict(np.sort(st),np.sort(ld))))
 freeze('Compare',24,60000,60000,60000,a)
def budget():
 a=[]
 for g in anchors:
  for k,r in [(4,16),(8,8),(16,4)]:
   d=selected(g,10,1.25,'XYZ',k,r)['main']
   m,s,l,P,axes,sd,r=parse(d);z=Design(m,P,sd,axes,r,k)
   p=math.ceil(.35*len(m.nodes))
   ss,ll=z.improve(l,p,1.,2,4)
   a.append((f'vs_k{k}','35pct',z.asdict(np.sort(ss),np.sort(ll))))
   a.append((f'search_k{k}','main',d))
 freeze('Budget',25,60000,60000,60000,a)
def group(tag):
 a=[]
 for row in menu():
  g=int(row['g']);P=float(row['P']);sd=float(row['sigma']);ax=row['axes']
  t='Axis' if ax=='Z'else('Across'if (P,sd)==(50.,1.25)else'Other')
  if t!=tag:continue
  z=selected(g,P,sd,ax)
  a.append(('main',z['main']['origin'],z['main']))
  if z['adj'] and (t!='Other' or g in anchors or g>=100):a.append(('p_minus_1',z['adj']['origin'],z['adj']))
 freeze(tag,{'Across':22,'Other':23,'Axis':26}[tag],60000,50000,50000,a)
if __name__=='__main__':
 for arg in sys.argv[1:]:
  if arg=='Compare':compare()
  elif arg=='Budget':budget()
  else:group(arg)

