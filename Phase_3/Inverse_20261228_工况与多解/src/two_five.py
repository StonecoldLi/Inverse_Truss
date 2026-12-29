"""Find a two-station five-channel witness for G100 and then freeze it.""" 
from channel_groups import *
from channel_trial import main as trial
def search():
 m,axes,A,B,L0=menu('mixed')
 pair=np.array(list(itertools.combinations(range(17),2)))
 c6=(pair[:,:,None]*3+np.arange(3)).reshape(-1,6)
 C=np.concatenate([np.delete(c6,i,axis=1)for i in range(6)])
 V=B[L0].sum(1);records={0:[],1:[]};t=time.perf_counter()
 for i,u in enumerate(A[C].sum(1)):
  a=ndtr(np.sqrt(u*V)/(1-.175*m.rho)-2.95)@m.w
  overlap=(L0[:,:,None]==(C[i]//3)[None,None,:]).any((1,2))
  for dis in [0,1]:
   j=np.where(overlap if not dis else ~overlap,a,-1).argmax()
   records[dis].append((a[j],i,j))
 seq={k:sorted(r,reverse=True)[:86]for k,r in records.items()}
 out=[]
 for level,size,nxt in [(11,4400,10),(12,32000,3),(13,120000,1)]:
  for dis,jobs in seq.items():
   a=[]
   for proxy,i,j in jobs:
    h=pilot(m,C[i],L0[j],size,level)
    item=dict(ic=i,jl=j,proxy=proxy,dis=dis,n=size,level=level,channels0=C[i],nodes1=m.nodes[C[i]//3]+1,
        axes=''.join('XYZ'[v%3]for v in C[i]),loads1=m.nodes[L0[j]]+1,**h)
    a.append(item)
   keep=sorted(a,key=lambda x:-x['r95'])[:nxt]
   seq[dis]=[(v['proxy'],v['ic'],v['jl'])for v in keep]
   print(level,len(jobs),dis,keep[0]['r95'],keep[0]['r96'],round(time.perf_counter()-t,2),flush=True)
   out+=a
  (R/'channels').mkdir(parents=True,exist_ok=True);dum(R/'channels/five.json',out)
 return out
def lock():
 m=stage(100);out=search();q=[]
 for dis in [0,1]:
  x=max((a for a in out if a['level']==13 and a['dis']==dis),key=lambda a:a['r95'])
  C=np.asarray(x['channels0'],dtype=int);l=np.searchsorted(m.nodes,np.asarray(x['loads1'],int)-1)
  st=np.unique(C//3);d=fixed_input(m,st,l,10.,'分向')
  v=dict(**d,channel_nodes1=(m.nodes[C//3]+1).tolist(),channel_axes=['XYZ'[j%3]for j in C],sigma=1.25,r=4,k=4,p=len(st),n=17,scalar_reads=len(C)*32)
  q.append(dict(**v,key='A11_'+str(dis+1).zfill(3),origin='p2_'+('disjoint'if dis else'overlap')))
 plan=dict(pop=155,ncal=500000,nH=500000,nD=500000,quantile=.953,M=2*len(q),designs=q,plan=digest(L/'A11.md'))
 file=L/'A11.json'
 if not file.exists():dum(file,plan)
 else:assert J(file)==plan
 print('A11 locked',len(q),digest(file),flush=True)
if __name__=='__main__':
 if not (L/'A11.json').exists() or '--search'in sys.argv:lock()
 if '--only'in sys.argv:sys.exit()
 trial('A11')

