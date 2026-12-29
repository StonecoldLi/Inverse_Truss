"""Independent G100 necessary tests. Reassemble the stiffness for every 10% change.
Use physically solved increments for all 17 load nodes and 17 x 3 response positions.
"""
from core import *
from guarantee_check import full
import itertools
from scipy.special import log_ndtr,erfc
def subsets(k):
 x=np.array(list(itertools.combinations(range(17),k)))
 v=np.zeros((len(x),17));v[np.arange(len(x))[:,None],x]=1.
 return x,v
def filter_choices(eng,k):
 v,x=subsets(k);d=np.sqrt(np.maximum(0,x@eng.T))
 a=d.min(1);b=ndtr(ndtri(.80)-d).sum(1)
 return v[(a>2.4864)&(b<.150001)],a.max(),b.min()
def alternate(d,r,t,nb=32768):
 # Exact conditional expectation on a lower rectangle in quantile space.
 # Interchange the order of coordinates to compute an independent bound.
 j=np.array([1,0]);a,b=d[j];v,w=t[j]
 mesh=ndtri(np.arange(1,nb)/nb)
 x=mesh[:-1];u=mesh[1:] if r<0 else x
 L=np.exp(np.minimum(a*(x-v),0.));gap=1.-L
 sig=b*math.sqrt(1-r*r);mean=b*(r*u-w)
 logmax=np.log(np.maximum(1.e-140,gap))
 z=(logmax-mean)/sig
 cap=np.exp(mean+.5*sig**2+log_ndtr(z-sig))+gap*.5*erfc(z/np.sqrt(2))
 f=L+np.where(gap>1.e-13,cap,0.)
 assert np.isfinite(f).all()and f.max()<1.0000001
 return f.sum()/nb-.2*np.exp(d*(.5*d-t)).sum()
def main():
 d,c,u=full(np.arange(17),np.arange(17))
 M=base_model(100);nd=M.free[M.free%3==2]//3+1
 V=(u*d[:,None]).reshape(75,17,17,3)
 val=(V*V).sum(3);A=val.sum(2);B=val.sum(1)
 fac=A[:,:,None]*B[:,None,:]/val.sum((1,2))[:,None,None]
 assert np.max(abs(fac-val))<2.e-7
 g,sub,hist=[],{},[]
 for label,E,ks in [('loads',A,[4,9,10,11,12]),('p',B,[7,8])]:
  for k in ks:
   ids,x,b=filter_choices(E,k)
   sub[label,k]=ids
   ref=pick(rows(T/'A7_margins.csv'),which=label,count=k)
   assert abs(x-float(ref['best_min']))<1.e-8
   g.append(dict(kind=label,k=k,pairs=math.comb(17,k),best_min=x,lower_sum=b,survive=len(ids)))
 tab(K/'A8_完整刚度单侧筛选.csv',g)
 for k in (10,11,12):
  ss=sub['p',8];ll=sub['loads',k]
  remain=set();worst=0.
  for S in ss:
   # Direct energy summed over the observed positions and load cases, no factorization.
   Y=val[:,:,S].sum(2)
   d=np.sqrt(Y[:,ll].sum(2)).T
   weakest=d.min(1);worst=max(worst,weakest.max())
   ok=(weakest>2.4864)&(ndtr(ndtri(.80)-d).sum(1)<.150001)
   for q in ll[ok]:remain.add((tuple(nd[S]),tuple(nd[q])))
  print('k',k,'pairs',len(ss)*len(ll),'passed',len(remain),'max minimum',worst,flush=True)
  if k==10:
   assert worst<2.4864
   continue
  orig=rows(T/f'A8_pair{k}.csv')
  found={(tuple(json.loads(b['sites1'])),tuple(json.loads(b['loads1']))) for b in orig}
  assert found==remain and len(remain)==len(orig)
  for j,z in enumerate(orig):
   S=np.searchsorted(nd,json.loads(z['sites1']));L0=np.searchsorted(nd,json.loads(z['loads1']))
   ix=np.array([int(z['first'])-1,int(z['second'])-1])
   raw=V[ix][:,L0][:,:,S].reshape(2,-1);d=np.linalg.norm(raw,axis=1)
   r=float(raw[0]@raw[1]/np.prod(d))
   assert np.max(abs(d-[float(z['d1']),float(z['d2'])]))<1.e-8 and abs(r-float(z['r']))<1.e-8
   cut=alternate(d,r,np.array([float(z['t1']),float(z['t2'])]))
   usemc=(k==12 and j<4)
   if not usemc:assert cut>.0500001,(k,j,cut)
   alt=float(pick(rows(T/'A8_dual12.csv'),row0=j)['lower'])if usemc else cut
   assert alt>.0500001
   hist.append(dict(k=k,row0=j,first=ix[0]+1,second=ix[1]+1,sites1=z['sites1'],loads1=z['loads1'],two_original=z['lower'],two_check=cut,
       use15=int(usemc),checked_lower=alt))
 tab(K/'A8_公用报警反向积分.csv',hist)
 print('independent minima',[(j,min(i['checked_lower']for i in hist if i['k']==j))for j in [11,12]])
if __name__=='__main__':main()
