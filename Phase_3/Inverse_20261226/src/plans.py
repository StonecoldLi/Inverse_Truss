from base import *
families={'cyl':list(range(25,35)),'sphere':list(range(35,45)),'flat':list(range(45,55)),'truss':list(range(100,110))}
pct=[1,*range(5,61,5),70,80,90,100]
def save(name,key,graphs,n,spec,**opts):
 plan=dict(name=name,key=key,graphs=graphs,n=[n]*3 if isinstance(n,int) else n,spec=spec,**opts)
 f=OUT/f'plans/{name}.json'
 if f.exists():assert readj(f)==plan
 else:dump(f,plan)
def make():
 gg=list(range(25,55))
 for j,k in enumerate(['prior','binary']):
  save(k,201+j,gg,[60000,18000][j],dict(B={},C24=dict(prior='C')),primary=['B','C24'],**({} if not j else dict(levels=[.1,.25])))
 save('policy',203,gg,60000,dict(B=dict(bma=True)),primary=['B'])
 save('policyT',204,families['truss'],20000,dict(B=dict(bma=True)),primary=['B'])
 for j,(f,gs) in enumerate(families.items()):
  dic={}
  for arm,axis in [('R','Z'),('R','XYZ')]+([('P_opt','XYZ')] if f=='cyl' else []):
   for p in pct:
    key=('P' if arm=='P_opt' else '')+axis+str(p)
    dic[key]=dict(arm=arm,pct=p,axes=axis)
  save('grid_'+f,301+j,gs,10000,dic)
  disc={f'{axis}{p}_s{sd}':dict(axes=axis,sd=sd,pct=p,range=[.1,.99]) for axis,p in [('XYZ',35),('XYZ',100),('Z',55)] for sd in [1.25,10,50,100]}
  save('levels_'+f,501+j,gs,[12000,12000,30000],disc,levels=[.1,.25,.5,.8,.99])
def verifygrid(f):
 j=list(families).index(f)
 r=OUT/f'runs/grid_{f}';rows=readt(r/'summary.csv');spec=readj(r/'start.json')['plan']['spec']
 dic={}
 for pref in (['Z','XYZ','PXYZ'] if f=='cyl' else ['Z','XYZ']):
  point=[p for p in pct if any(a['config']==pref+str(p) and int(a['point']) for a in rows)]
  first=pct.index(point[0]) if point else len(pct)-1
  for idx in ([first-1,first] if first and point else [first]):
   k=pref+str(pct[idx]);dic[k]=spec[k]
  for p in (35,100):dic[pref+str(p)+'_s10']=dict(**spec[pref+str(p)],sd=10.)
 save('val_'+f,401+j,families[f],30000,dic,primary=list(dic))
if __name__=='__main__':make()
