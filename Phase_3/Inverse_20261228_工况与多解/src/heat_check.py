"""Verify all 1430 B38 layouts. Reassemble the thermal fields in dense coordinates.
Rebuild the action bound using direct 2x2 systems, plus an optional full CPU replay."""
from core import *
from itertools import combinations
from heat_limit import sources,draws,integrate,trival,block

def model_ref():
 m=base_model(100);n=len(m.free);L0=np.array([np.linalg.norm(m.x[b]-m.x[a])for a,b in m.c])
 B=np.zeros((75,m.x.size))
 for i,(a,b)in enumerate(m.c):
  v=(m.x[b]-m.x[a])/L0[i];B[i,3*b:3*b+3]=v;B[i,3*a:3*a+3]=-v
 B=B[:,m.free];k=m.E*m.A/L0;K0=B.T@np.diag(k)@B
 V=np.linalg.solve(K0,B.T)
 Z=12.e-6*L0[:,None]*np.column_stack([np.ones(75),np.select([m.role=='upper_chord',m.role=='lower_chord'],[1.,-1.])])
 A=np.linalg.solve(K0,(B.T*k)@Z);J=(B@A-Z)*k[:,None]
 idx=np.where(m.free%3==2)[0];vn=m.free[idx]//3+1
 F=-9950.*np.eye(n)[:,idx];N=k[:,None]*(B@np.linalg.solve(K0,F))
 w=np.array([1/(3*(m.role==s).sum()) for s in m.role])
 return NS(free=m.free,J=J,V=V,rho=np.diag(B@V)*k,A=A,N=N,nodes=vn,w=w)

def derived(m,l,s):
 sel=np.searchsorted(m.free,(3*np.array(s)[:,None]+np.arange(-3,0)).ravel())
 ww=1.375e-6*math.sqrt(2*(.1+.9/16));A=np.vstack([np.tile(m.A[sel],(4,1))/ww,20*np.eye(2)])
 V=m.V[sel]/ww
 N=m.N[:,np.searchsorted(m.nodes,l)]
 a=np.vstack([np.vstack([V*v for v in N.T]),np.zeros((2,75))])
 b=np.vstack([np.tile(V,(4,1)),np.zeros((2,75))])
 q,r=np.linalg.qr(A);h=np.linalg.solve(r,q.T@a);u=np.linalg.solve(r,q.T@b)
 x=a-A@h;v=b-A@u
 return NS(t=A,j=m.J,a=a,b=b,x=x,v=v,h=h,u=u,a2=(x*x).sum(0),ab=2*(x*v).sum(0),b2=(v*v).sum(0),
  jh=(h*m.J.T).sum(0),ju=(u*m.J.T).sum(0),rho=m.rho,w=m.w)

def full2(z,y,e,f,bins):
 n=len(f);res=np.zeros((n,75));small=1.
 for i in range(75):
  for k in range(bins):
   d=.10+.15*(f+k)/bins;c=d/(1-z.rho[i]*d)
   M=np.eye(2)[None]+c[:,None,None]*np.outer(z.u[:,i],z.j[i])[None]
   det=np.linalg.det(M);small=min(small,float(det.min()))
   target=y-c[:,None]*z.h[:,i]
   th=np.linalg.solve(M,target[:,:,None])[:,:,0]
   shift=(th-y)@z.t.T+c[:,None]*(z.a[:,i]+np.outer(th@z.j[i],z.b[:,i]))
   keep=np.all((abs(th)>[.2500000001,.1500000001])&(abs(th)<[1.2499999999,.6499999999]),axis=1)
   raw=(shift*(e-.5*shift)).sum(1)
   res[:,i]+=keep*np.exp(np.minimum(raw-1.e-8,20.))*z.w[i]/(bins*det)
 return res,small

def confirm():
 p=J(L/'B38.json');assert p['source']==sources()
 a=rows(K/'受压桁架_温变逐轮.csv');b=rows(K/'受压桁架_三站温变上界.csv');s=rows(T/'受压桁架_三站温变排除.csv')
 pool=[int(v['load1'])for v in rows(ROOT/'结果/B33_nodes.csv')if v['g']=='100'and v['active']=='1'and int(v['mid_ok'])]
 m=model_ref();ss=[(l,z)for l in combinations(pool,4)for z in combinations(sorted(set(m.nodes)-set(l)),3)]
 assert len(ss)==len(b)==1430
 weights=np.array([.60,.30,.15,.075,.030,.012,.004,.0015,.0005],dtype=np.longdouble)
 delta=.005/(1430*6*9)
 hist={};errors=[];active=set(range(1430));largest=0.
 for it,q in enumerate(s,1):
  group={int(r['index0']):r for r in a if int(r['round'])==it}
  assert active==set(group)and len(group)==int(q['count'])
  count=0;active=set()
  for j,v in group.items():
   n=int(v['n']);l,st=ss[j]
   assert n==8192*4**(it-1)and int(v['domain'])==3189+it and abs(float(v['delta'])-delta)<1.e-18
   assert tuple(map(int,v['loads'].split()))==l and tuple(map(int,v['stations'].split()))==st
   v0=np.array([v['logsum'+str(i)] for i in range(1,10)],dtype=np.longdouble)
   t=.2325*(np.exp((v0+np.log(np.longdouble(delta)))/n)-1+weights)/weights
   u=1.0325001-float(max(t));largest=max(largest,abs(float(v['upper'])-u))
   assert largest<1.e-11 and int(u<.7999999)==int(v['excluded'])
   if int(v['excluded']):count+=1
   elif not int(v['held']):active.add(j)
   hist.setdefault(j,[]).append(v)
  assert int(q['excluded'])==count
 assert sum(len(v)for v in hist.values())==len(a)
 select=set(range(0,1430,143))|{int(max(b,key=lambda v:float(v['upper']))['index0'])}
 direct=[];recheck='--all'in sys.argv
 sim=[];clock=time.perf_counter();raw=draws(rng(3161,3190,0),8192,3)
 for j,((l,st),v)in enumerate(zip(ss,b)):
  assert int(v['index0'])==j and v==min(hist[j],key=lambda t:float(t['upper']))
  z=derived(m,l,st);det=min(1.,min(1.+z.ju/(4.-z.rho)))
  err=abs(det-float(v['det_low']));assert det>.8 and err<1.e-10
  errors.append(dict(index0=j,stations=v['stations'],loads=v['loads'],det=det,det_error=err,upper=v['upper'],excluded=v['excluded']))
  if j in select:
   f=tuple(w[:128]for w in raw)
   M,mindet=full2(z,*f,3);s0=integrate(z,*f,3)
   x0=np.sort(M,axis=1);x=x0[:,:-3].sum(1)+np.minimum(.65,x0[:,-3:].sum(1))
   t0=np.array([[np.stack([z.x.T,z.v.T],axis=1)]])[0]
   q0=np.array([np.column_stack([z.j,z.h.T,z.u.T,z.a2,z.ab,z.b2,z.rho,z.jh,z.ju])])
   inp0=(np.searchsorted(m.nodes,st),np.searchsorted(m.nodes,l))
   from b15 import setup
   M0=model(100)
   calc=block(M0,setup(M0),[inp0],t0,q0,f,3,True)[0]
   rel=float(np.max(abs(M-s0)/np.maximum(1.,M)));rel2=float(np.max(abs(x-calc)/np.maximum(1.,x)))
   assert max(rel,rel2)<1.e-7
   direct.append(dict(index0=j,det=mindet,n=128,terms=128*75*3,density_rel=rel,stat_rel=rel2))
  if recheck:
   assert len(hist[j])==1
   tot=0.;logs=np.zeros(9)
   for offset in range(0,8192,1024):
    u,h=trival(integrate(z,*(i[offset:offset+1024]for i in raw),3))
    x=u+np.minimum(h,.65);tot+=x.sum()
    logs+=np.log1p(np.array(weights,dtype=float)[:,None]*(x/.2325-1)).sum(1)
   up=1.0325001-max(.2325*(1+np.expm1((logs+math.log(delta))/8192)/weights))
   e=float(abs(up-float(v['upper'])));a0=abs(tot/8192-float(v['mean']))
   assert e<1.e-7 and a0<1.e-7 and int(up<.7999999)==int(v['excluded'])
   sim.append(dict(index0=j,mean=tot/8192,upper=float(up),error_mean=a0,error_upper=e,excluded=int(up<.7999999)))
   if j%200==0:print('CPU',j,round(time.perf_counter()-clock,1),flush=True)
 tab(K/'受压桁架_三站温变复核.csv',errors)
 tab(K/'受压桁架_温变换元复算.csv',direct)
 if sim:tab(K/'受压桁架_温变全量复算.csv',sim)
 print('layouts',len(errors),'arithmetic',largest,'direct',len(direct),max(y['stat_rel']for y in direct),'replay',len(sim),max([x['error_upper']for x in sim]+[0.]),flush=True)
if __name__=='__main__':confirm()
