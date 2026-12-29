"""Audit B37 by a dense physical assembly and a 10x10 change of variables.
Also checks the 9,009 combinations, nested stopping sets, all logged factors and 210 binomial rates.
The full reference comes from the input model, not stored coefficient matrices.
"""
from core import *
from scipy.stats import binom
from itertools import combinations,permutations
from trend_limit import setup,evaluate_set,model0,samples,evaluate,stamps
from scipy.linalg import lstsq
from math import expm1

def ref(positions,order):
 m=base_model(100);n=m.x.size
 free=m.free;moving=np.array(sorted(set(range(2,n,3))-set(free)))
 assert len(m.c)==75 and len(moving)==4
 B=np.zeros((75,n));length=np.zeros(75)
 for i,(a,b)in enumerate(m.c):
  e=m.x[b]-m.x[a];length[i]=np.linalg.norm(e);e/=length[i]
  B[i,a*3:a*3+3]=-e;B[i,b*3:b*3+3]=e
 k=m.E*m.A/length
 Kf=B[:,free].T@np.diag(k)@B[:,free]
 V=np.linalg.solve(Kf,B[:,free].T);rho=np.diag(B[:,free]@V)*k
 sd=1.375e-6*math.sqrt(2*(.1+.90/21))
 ix=np.searchsorted(free,(3*np.array(positions)[:,None]+np.arange(-3,0)).ravel())
 f=np.zeros((len(free),3))
 for t,no in enumerate(order):f[np.where(free==3*no-1)[0][0],t]=-9950.
 N=(B[:,free]@np.linalg.solve(Kf,f))*k[:,None]
 gradient=np.select([m.role=='upper_chord',m.role=='lower_chord'],[1.,-1.],0.)
 J=np.zeros((75,3,10));s=len(ix)
 A=np.zeros((3*s+10,10));U=np.zeros((75,len(A),3))
 for t in range(3):
  df=np.zeros((len(free),10));df[:,t]=f[:,t]/100
  strain=np.zeros((75,10));strain[:,3]=12.e-6;strain[:,4]=gradient*12.e-6;strain[:,9]=(t-1)*12.e-6
  thermal=-length[:,None]*strain
  thermal[:,5:9]=B[:,moving]*1.e-6
  dU=np.linalg.solve(Kf,df-B[:,free].T@(k[:,None]*thermal))
  J[:,t]=(B[:,free]@dU+thermal)*k[:,None]
  sl=slice(s*t,s*(t+1));A[sl]=dU[ix]/sd;U[:,sl,t]=V[ix].T/sd
 A[-10:]=np.diag([20.]*5+[.5]*4+[20.])
 H=np.zeros((75,10,3))
 val,_,rank,_=lstsq(A[:,3:],U.transpose(1,0,2).reshape(len(A),-1),lapack_driver='gelsy')
 assert rank==7;H[:,3:]=val.reshape(7,75,3).transpose(1,0,2)
 w=np.array([1./(3*np.count_nonzero(m.role==i)) for i in m.role])
 return NS(N=N,J=J,U=U,H=H,A=A,rho=rho,w=w,
    bound=np.max(np.linalg.norm(J@H,axis=(1,2))/(4-rho)))

def dense(r,y,e,f,bins):
 n=len(y);z=np.zeros((n,75));mindet=1.
 lo=np.array([.1,.1,.1,.25,.15,20,20,20,20,.10]);hi=np.array([.5,.5,.5,1.25,.65,100,100,100,100,.35])
 for i in range(75):
  M0=r.H[i]@r.J[i];a0=r.H[i]@r.N[i]
  for j in range(bins):
   loss=.10+.15*(j+f)/bins;c=1./(1./loss-r.rho[i])
   J10=np.eye(10)+c[:,None,None]*M0
   det=np.linalg.det(J10);mindet=min(mindet,float(det.min()))
   u=np.linalg.solve(J10,(y-c[:,None]*a0)[:,:,None])[:,:,0]
   flag=np.all((np.abs(u)>lo+1.e-10)&(np.abs(u)<hi-1.e-10),axis=1)
   a=(u-y)@r.A.T+((r.N[i]+u@r.J[i].T)*c[:,None])@r.U[i].T
   logratio=(a*(e-a*.5)).sum(axis=1)
   z[:,i]+=np.where(flag,np.exp(np.minimum(logratio-1.e-8,20.))/det,0.)*r.w[i]/bins
 return z,mindet

def subsets():
 check=[];c=J(L/'B37.json');assert stamps()==c['stamp']
 final=rows(K/'受压桁架_趋势上界.csv')
 for p in [4,5]:
  for ix,loads in enumerate(c['orders']):
   y0=[v for v in final if v['p']==str(p) and v['sequence']==str(ix+1)]
   z=model0(loads)
   choose={int(v['index0'])for v in [y0[0],y0[-1],max(y0,key=lambda a:float(a['upper'])),max(y0,key=lambda a:float(a['max_norm']))]}
   for a in sorted(choose):
    v=y0[a];assert int(v['index0'])==a
    s=list(map(int,v['stations'].split()));r=ref(s,loads)
    data=setup(z,[s],-1);m=data[0][0]
    err={k:float(np.max(abs(vars(m)[k]-vars(r)[k])))for k in ('A','U','H','J','N','rho','w')}
    assert max(err.values())<1.e-7 and abs(r.bound-float(v['max_norm']))<1.e-10,(v,err)
    b=int(v['bins']);n=96;y,e,f=samples(p,ix,int(v['domain']),0,8192)
    y,e,f=y[:n],e[:n],f[:n]
    q,mindet=dense(r,y,e,f,b);val=evaluate(m,y,e,f,b)
    order=np.sort(q,axis=1);rest=order[:,:-3].sum(1);top=order[:,-3:].sum(1)
    z0=evaluate_set(data,(y,e,f),b)[0];x=rest+np.minimum(.6,top)
    err0=np.max(abs(q-val)/np.maximum(1.,q));err1=np.max(abs(z0-np.stack([rest,top]))/np.maximum(1.,z0))
    err2=np.max(abs(x-(z0[0]+np.minimum(.60,z0[1])))/np.maximum(1.,x))
    assert mindet>.40 and max(err0,err1,err2)<1.e-7,(a,mindet,err0,err1,err2)
    r2=ref(s,loads[::-1]);inv=np.eye(10)[[2,1,0,3,4,5,6,7,8,9]];inv[-1,-1]=-1
    reverse_err=max(abs(r2.N-r.N[:,::-1]).max(),abs(r2.J@inv-r.J[:,::-1,:]).max(),
       abs(r2.A[:-10]@inv-r.A[:-10].reshape(3,-1,10)[::-1].reshape(p*9,10)).max())
    assert reverse_err<1.e-8
    check.append(dict(p=p,sequence=ix+1,index0=a,stations=v['stations'],n=n,bins=b,terms=n*b*75,norm=r.bound,min_det=mindet,
                  max_physical=max(err.values()),density_rel=err0,rank_rel=err1,stat_rel=err2,reversal=reverse_err))
   print('dense',p,ix+1,len(choose),flush=True)
 tab(K/'受压桁架_十维变换复核.csv',check)
 print('direct',sum(v['terms'] for v in check),{i:max(t[i]for t in check)for i in ['max_physical','stat_rel','density_rel','rank_rel','reversal']},flush=True)

def registry():
 cfg=J(L/'B37.json');a=rows(K/'受压桁架_趋势逐轮.csv');b=rows(K/'受压桁架_趋势上界.csv')
 summ=rows(T/'受压桁架_顺序排除.csv')
 allowed=[int(v['load1'])for v in rows(ROOT/'结果/B33_nodes.csv') if v['g']=='100'and v['active']=='4'and v['mid_ok']=='1']
 assert allowed==[9,12,15]and set(permutations(allowed))=={tuple(j[::k])for j in cfg['orders']for k in [1,-1]}
 choices=list(sorted(set(base_model(100).free[base_model(100).free%3==2]//3+1)-set(allowed)))
 assert len(choices)==14
 rates=[.60,.30,.15,.075,.030,.012,.004,.0015,.0005]
 assert rates==cfg['rates']
 d=.005/9009/6/9
 largest={};diff=0.;used=0;record=[]
 for p in [4,5]:
  ss=list(combinations(choices,p))
  for ix,order in enumerate(cfg['orders'],1):
   name=' '.join(map(str,order))
   active=set(range(len(ss)));prev={};nr=0
   while active and nr<6:
    nr+=1
    batch=[r for r in a if (int(r['p']),int(r['sequence']),int(r['round']))==(p,ix,nr)]
    assert active=={int(r['index0'])for r in batch}and len(active)==len(batch)
    count=held=0;todo=set()
    for y in batch:
     n=int(y['n']);j=int(y['index0']);q=tuple(map(int,y['stations'].split()))
     assert ss[j]==q and n==8192*4**(nr-1)and int(y['domain'])==3139+nr and int(y['bins'])==[3,4,5,6,8,10][nr-1]
     assert abs(float(y['delta'])-d)<1.e-18 and y['loads']==name and float(y['max_norm'])<.4
     # Solve the expectation inequality separately, in extended precision.
     factors=np.array([y['logsum'+str(i+1)]for i in range(9)],dtype=np.longdouble)
     rhs=(np.exp((factors+np.log(np.longdouble(d)))/n)-(1-np.array(rates,dtype=np.longdouble)))*.23/np.array(rates,dtype=np.longdouble)
     high=float(np.longdouble('1.0300001')-max(rhs))
     assert rates[int(np.argmax(rhs))]==float(y['best_t'])
     assert int(y['excluded'])==int(high<.7999999) and int(y['held'])==int(nr>=3 and (1.03-float(y['mean']))>.805)
     diff=max(diff,abs(float(y['upper'])-high));assert diff<1.e-10
     if j not in prev or prev[j][0]>high:prev[j]=(high,nr)
     if high<.7999999:count+=1
     elif int(y['held']):held+=1
     else:todo.add(j)
    row=pick(summ,p=p,sequence=ix,round=nr)
    assert [len(batch),count,held,len(ss)-sum(w[0]<.7999999 for w in prev.values())]==[int(row[u]) for u in ('trials','excluded','held','left')]
    assert abs(float(row['worst'])-max(w[0] for w in prev.values()))<1.e-10
    used+=len(batch);active=todo
   final=[x for x in b if x['sequence']==str(ix)and x['p']==str(p)]
   assert len(final)==len(ss)
   for j,v in enumerate(final):
    assert int(v['index0'])==j and tuple(map(int,v['stations'].split()))==ss[j]and int(v['round'])==prev[j][1]
    assert abs(float(v['upper'])-prev[j][0])<1.e-10
    assert int(v['excluded'])==int(prev[j][0]<.7999999)
   j=max(prev,key=lambda k:prev[k][0]);q=sum(v[0]<.7999999 for v in prev.values())
   record.append(dict(p=p,sequence=ix,loads=name,checks=len(ss),rounds=nr,excluded=q,delta=d,
                      max_upper=prev[j][0],stations=final[j]['stations'],max_abs_diff=diff))
 assert used==len(a) and len(b)==9009==sum(v['checks']for v in record)
 tab(K/'受压桁架_顺序与错误概率复核.csv',record)
 print('orders',used,len(b),sum(v['excluded']for v in record),diff,max(v['max_upper']for v in record),flush=True)

def intervals():
 items=rows(T/'受压桁架_最终联合区间.csv');src=rows(ROOT/'结果/B35_rates.csv')
 check=[];delta=.04/420
 for v in items:
  b=pick(src,key=v['key'],scenario=v['scenario'])
  assert int(v['tested'])==210 and float(v['batch_alpha'])==.04
  for j,name,key in [('H','false','fa'),('D','hits','hits')]:
   n=int(v['n'+j]);r=int(v[name]);l=float(v['lo'+j]);h=float(v['hi'+j])
   assert n==int(b['n'+j.lower()])and r==int(b[key])
   err=max(abs(binom.sf(r-1,n,l)-delta),abs(binom.cdf(r,n,h)-delta))
   assert err<1.e-9
   check.append(dict(key=v['key'],scenario=v['scenario'],target=j,n=n,count=r,lo=l,hi=h,tail=delta,tail_error=err))
  assert int(v['passed'])==int(float(v['hiH'])<=.05 and float(v['loD'])>=.8)
 assert len(check)==210==len({(v['key'],v['scenario'],v['target'])for v in check})
 tab(K/'受压桁架_区间联合复核.csv',check)
 print('intervals',len(check),max(x['tail_error']for x in check),flush=True)
if __name__=='__main__':
 registry();intervals();subsets()
