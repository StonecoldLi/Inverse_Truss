from tight import *
def generate(n,bt):
 # Array of all increasing quadruples, blocked without storing a list of all designs.
 c=np.asarray(list(itertools.combinations(range(n),2)),dtype=np.int32)
 starts=np.searchsorted(c[:,0],np.arange(n)+1)
 valid=c[starts[c[:,1]]<len(c)]
 a=np.empty((bt,4),dtype=np.int32);pos=0
 for x,y in valid:
  tail=c[starts[y]:]
  while len(tail):
   nn=min(len(tail),bt-pos)
   a[pos:pos+nn,:2]=(x,y);a[pos:pos+nn,2:]=tail[:nn];tail=tail[nn:];pos+=nn
   if pos==bt:
    yield a;pos=0
 if pos:yield a[:pos]
def tables(m,hs):
 arr=[]
 for h in hs:
  y=np.empty((h.params[0]+1,len(m.w)))
  for ix,row in h.tab:y[:,ix]=row[:,None]
  arr.append(y)
 return arr
def run(g,sd,device):
 import torch
 torch.set_num_threads(2)
 E=R/'scan';E.mkdir(exist_ok=True)
 tag='G%d_s%g'%(g,sd);file=E/(tag+'.json')
 if file.exists():return J(file)
 t=time.perf_counter();m=stage(g)
 A,B=inputs(m,10.,sd,4);U=B*A.sum(0);n=len(A)
 hs=[Tight(m,l,416,96,20) for l in [.115,.215,.33]]
 def tt(x):return torch.as_tensor(x,dtype=torch.float64,device=device)
 pp=[tt(v)for v in tables(m,hs)];Ut=tt(U)
 cnt=0;remain=0;upper=-1;sam=[]
 for l in generate(n,min(16000,3700000//len(m.w))):
  I=torch.as_tensor(l,dtype=torch.long,device=device)
  x=((Ut[I[:,0]]+Ut[I[:,1]])+(Ut[I[:,2]]+Ut[I[:,3]]))
  it=torch.clamp(x.sqrt()*32,max=416.).long()
  res=torch.stack([torch.gather(y,0,it).sum(1)+.15*h.lam+1e-7 for h,y in zip(hs,pp)]).min(0).values
  v,j=torch.max(res,0);v=float(v);j=int(j)
  if v>upper:
   upper=v;idx=l[j].copy();nmax=cnt+j
  remain+=int((res>=.8).sum())
  if (cnt==0 or cnt+len(l)==math.comb(n,4)):
   pts=np.linspace(0,len(l)-1,20).astype(int)
   zz=U[l[pts]].sum(1)
   check=np.stack([h.bound(zz)for h in hs]).min(0)
   assert np.max(abs(check-np.minimum(1.,res.detach().cpu().numpy()[pts])))<1e-8
   sam.extend([(int(count+cnt),l[count].tolist(),float(bd))for count,bd in zip(pts,check)])
  cnt+=len(l)
 assert cnt==math.comb(n,4)
 out=dict(g=g,P=10.,sigma=sd,k=4,r=4,axes='XYZ',n=n,combinations=cnt,remaining=remain,upper=min(1.,upper),excluded=int(upper<.8),arg=nmax,load_nodes1=(m.nodes[idx]+1).tolist(),params=hs[0].params,lams=[h.lam for h in hs])
 dum(file,out);dum(E/(tag+'_sample.json'),sam)
 print(tag,n,cnt,remain,'max',round(upper,6),'sec',round(time.perf_counter()-t,2),flush=True);return out
def scan():
 import torch
 device=os.environ.get('P3_DEVICE','cuda' if torch.cuda.is_available()else 'cpu')
 cases=[(25,1.25),(26,1.25),(35,1.25),(36,1.25)]+[(g,5.) for g in range(104,110)]+[(g,1.25)for g in (45,46,48)]
 a=[]
 for g,s in cases:
  a.append(run(g,s,device))
  tab(T/'loadscan.csv',a)
  torch.cuda.empty_cache()
if __name__=='__main__':scan()

