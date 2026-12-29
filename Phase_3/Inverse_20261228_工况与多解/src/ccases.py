"""Calibration and independent test instances. Never pass identifiers or true class to ranking."""
from multi import *
strategies=('initial','repeat','fixed','active')
classes=('healthy','single','double','similar')
def counts(quick=False):
 return dict(pop=62 if quick else 61,cal={'100':10000,'35':3600} if not quick else {'100':100,'35':100},
             test={'100':20000,'35':6000} if not quick else {'100':150,'35':80},
             coverage=[.99,.975,.975],k=10,grid=GRID,fac=FAC,levels=DEPTH,layout=digest(L/'B_layouts.json'))
def cases(z,p,part):
 g=z.g;cal=part=='cal';n=p[part][str(g)]
 gen=rng(p['pop'],g,int(cal),0)
 typ=np.repeat(np.arange(3 if cal else 4),n);m=z.m
 ids=np.full((len(typ),2),m,dtype=np.int32)
 ids[typ==1,0]=gen.choice(m,n,p=z.m0.w)
 i,j=z.pairs.T;w=z.m0.w[i]*z.m0.w[j]
 ids[typ==2]=z.pairs[gen.choice(len(w),n,p=w/w.sum())]
 if not cal:ids[typ==3]=z.pairs[gen.choice(z.hard,n)]
 d=gen.uniform(.10,.25,ids.shape)*(ids!=m)
 o=gen.permutation(len(ids));ids=ids[o]
 return NS(typ=typ[o],I=ids,d=d[o],index=address(m,ids))
def observe(z,t,p,part,loc=None):
 stage=0 if loc is None else 1
 gen=rng(p['pop'],z.g,int(part=='cal'),stage+1)
 y=[]
 for j in range(0,len(t.I),1024):
  a=slice(j,j+1024)
  u=response(z,t.I[a],t.d[a],z.s if loc is None else (loc[a],))
  y.append(u+gen.standard_normal(u.shape))
 return np.vstack(y)
def dot(a,b):return np.einsum('bi,bi->b',a,b)
def ref_fits(z,Y,ids,loc=None,extra=None):
 # One reference support per case for calibration or evaluation after prediction.
 # Recompute from each member's shape and force, without storing all false models.
 def calc(a):
  h=ids[a];ix=h.clip(0,z.m-1)
  i,j=ix.T
  v=z.W[:,z.s][ix].reshape(len(h),2,-1)
  y=Y[a].reshape(len(h),z.q,-1)
  if loc is not None:
   v=np.concatenate((v,z.W[ix,loc[a,None]]),axis=2)
   y=np.concatenate((y,extra[a].reshape(len(h),z.q,3)),axis=2)
  y=y.reshape(len(h),-1)
  def vec(jj,num):return (z.N[jj,:,None]*v[:,num,None,:]).reshape(len(h),-1)
  T1=vec(i,0);T2=vec(j,1);TX=vec(j,0)*z.H[i,j,None]+vec(i,1)*z.H[j,i,None]
  A=dot(T1,T1);B=dot(T2,T2);C=dot(TX,TX);AB=dot(T1,T2);AC=dot(T1,TX);BC=dot(T2,TX)
  u=dot(y,T1);w=dot(y,T2);l=dot(y,TX)
  flip=A>B;i1=np.where(flip,j,i);j1=np.where(flip,i,j)
  low=.1/(1-.1*z.rho);high=.25/(1-.25*z.rho)
  v0,_,_=profile(np.where(flip,w,u),np.where(flip,u,w),l,np.minimum(A,B),np.maximum(A,B),AB,C,np.where(flip,BC,AC),
       np.where(flip,AC,BC),z.H[i,j]*z.H[j,i],low[i1],high[i1],low[j1],high[j1])
  c=np.clip(u/np.maximum(A,1e-25),low[i],high[i])
  return np.where(h[:,0]==z.m,0,np.where(h[:,1]==z.m,c*(u-.5*A*c)-z.cost[1],v0-z.cost[2]))
 return np.concatenate([calc(slice(i,i+2048))for i in range(0,len(ids),2048)])
def heldout(z):
 X=z.x[z.nodes];X=(X-X.min(0))/np.maximum(np.ptp(X,axis=0),1e-8)
 d=lambda j:np.sum((X-X[j])**2,axis=1)
 dd=np.stack([d(j)for j in z.l]).min(0)
 pts=[]
 for i in range(3):
  a=dd.argmax();pts.append(a);dd=np.minimum(dd,d(a))
 points=np.array(pts);assert len(set(points)&set(z.l))==0 and len(set(points))==3
 f=np.zeros((len(z.free),3))
 f[z.z[points[0]],0]=-7000
 f[z.xyz[points[1],1],1]=3000;f[z.z[points[1]],1]=-5000
 f[z.z[points],2]=-2500
 U,N=direct(z,f)
 k=math.ceil(.20*z.m);keys=np.argsort(-abs(N),axis=0,kind='stable')[:k]
 return NS(N=N,U=U,keys=keys,points=points,F=f)
def predictions(z,h,I,D):
 ix,c=pseudo(z,I,D,h.N)
 U=np.einsum('bim,biq->bmq',z.V[z.z].T[ix],c)*1.e6
 # Only the key members for each held-out load.
 H=z.H-np.eye(z.m)
 N=np.stack([np.einsum('bik,bi->bk',H[h.keys[:,a]].T[ix],c[:,:,a])for a in range(h.N.shape[1])],axis=2)
 return U,N
def policies(z,o):
 n=len(o['alarm']);blank=np.full((n,2),z.m,dtype=int);zero=np.zeros((n,2))
 ids=z.catalog[o['top'][:,0]];d=o['d'][:,0]
 ans={'nominal':(blank,zero)}
 mask=o['alarm'][:,None]
 ans['force1']=(np.where(mask,z.catalog[o['single']],blank),np.where(mask,np.c_[o['ds'],np.zeros(n)],0))
 for action,keep in [('best',mask),('unique',mask&(o['size'][:,None]==1)),('shared',o['common'])]:
  ans[action]=(np.where(keep,ids,blank),np.where(keep,d,0.))
 return ans

