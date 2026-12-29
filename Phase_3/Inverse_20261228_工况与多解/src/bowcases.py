"""New local measurements of selected rods, with other rods following the changed frame."""
from core import *
from multi import basis,frozen
from ccases import heldout
modes=('K_only','U','G','mean','four','Gmean','Gfour','survey','survey4')
forms=('H','K','bow','both')
def config(small=False):
 return dict(pop=74 if small else 73,ncal=500 if small else 40000,nH=500 if small else 30000,nD=500 if small else 20000,
             sgeo=.50,swide=1.5,se=5.,p3=3,modes=list(modes),forms=list(forms),q=.96,M=len(modes)*4,
             tables=J(K/'C2_梁核结果摘要.json'),layout=digest(L/'B_layouts.json'))
def case_data(z,a,p,part):
 # part 0 = healthy calibration, 1 = independent four-condition verification.
 gen=rng(p['pop'],z.g,part,1)
 typ=np.zeros(p['ncal'],int)if part==0 else np.repeat(np.arange(4),[p['nH']]+[p['nD']]*3)
 gen.shuffle(typ);n=len(typ)
 I=gen.choice(z.m,n,p=z.w)
 choice=np.zeros(n,dtype=int)
 for k in range(4):
  jj=np.flatnonzero(typ==k)
  choice[jj]=gen.choice(np.flatnonzero(a.kind==k),size=len(jj))
 theta=gen.uniform(0,2*np.pi,n)
 return NS(kind=typ,i=I,c=choice,dir=np.stack((np.cos(theta),np.sin(theta)),axis=1))
def raw(z,a,t,p,part,start,stop):
 h=slice(start,stop);id=t.i[h];ix=t.c[h];unit=t.dir[h];b=len(id);q=z.q
 # Fixed per-batch streams independent across sensors and stages.
 def rnd(no,*shape):return rng(p['pop'],z.g,part,no,start).standard_normal((b,)+shape)
 v=z.W[:,z.s].reshape(z.m,-1)
 x=a.X[ix,id,:q]
 Y=(x[:,:,None]*v[id,None,:]).reshape(b,-1)+rnd(2,z.T.shape[1])
 g=a.r[ix]*z.L[id]*1.e3
 survey=rnd(3,z.m,2)*p['swide']
 survey[np.arange(b),id]+=unit*g[:,None]
 eta=np.stack((unit[:,0],-unit[:,0],unit[:,1],-unit[:,1]),axis=1)
 ei=(a.C[ix,id,:q,None]+a.F[ix,id,:q,None]*eta[:,None,:])/(1-a.O[ix,id,:q,None]*eta[:,None,:])
 ei-=a.N[id,:q,None]*1.e6/(z.E*z.A)[id,None,None]
 def request(J):
  assert J.shape==(b,3) and np.all((J>=0)&(J<z.m))
  match=J==id[:,None]
  assert np.max(match.sum(1))<=1
  geo=unit[:,None,:]*(g[:,None]*match)[:,:,None]+p['sgeo']*rnd(4,3,2)
  mu=1.e6*z.H[J,id[:,None]]/(z.E*z.A)[J]
  E=np.where(match[:,:,None,None],ei[:,None,:,:],mu[:,:,None,None]*x[:,None,:,None])
  E+=p['se']*math.sqrt(2)*rnd(5,3,q,4)
  return geo,E
 return Y,survey,request
def surfaces(E):
 return E.mean(axis=3),np.stack(((E[:,:,:,0]-E[:,:,:,1])*.5,(E[:,:,:,2]-E[:,:,:,3])*.5),axis=3)
def forecast(z,h,index,fitted,tab):
 vals=tab.X[fitted,index,z.q:]
 u=z.V[z.z].T[index,:,None]*vals[:,None,:]*1.e6
 op=z.H-np.eye(z.m)
 n=np.stack([op[h.keys[:,j]].T[index]*vals[:,j,None]for j in range(3)],axis=2)
 return u,n

