"""Conditional upper bounds on the number of competing threshold crossings. Design utility only until locked."""
from every import *
def pattern(m,s,l):
 t=fullT(m,s,l,10.,'XYZ',1.25,4)
 q=np.linalg.norm(t,axis=1);d=q*.1/(1-.1*m.rho);y=t/q[:,None]
 return d,np.clip(y@y.T,-1.,1.),y
def floor(d,r,t,b=100,verbose=False):
 # Conditional orthogonal noise. Given own-matched z, another score r*z + sqrt(1-r^2)*N could exceed z and its own threshold.
 # Maximize this tail over every larger projection and bound third overflow by removing up to two events.
 # Mid uses left quantiles in the tail, hence conservative.
 out=[];c=d-t
 for i,a in enumerate(d):
  w=r[i].copy();w[i]=-1.;s=np.sqrt(np.maximum(0,1-w*w));G=ndtr(c[i])
  z=(a-ndtri(G*(1-np.arange(b)/b)))[:,None]
  u=np.maximum(z,t)
  v=np.where(w>=0,w*u,w*z)
  q=ndtr((v-u)/np.maximum(s,1e-15))
  q[:,i]=0;q[:,w>1-1e-12]=1;q[:,i]=0
  top=np.partition(q,-2,axis=1)[:,-2:]
  total=q.sum(1)
  loss=np.minimum(np.minimum(total/3,(total-top[:,1])/2),total-top.sum(1))
  out.append(G*(1-np.mean(np.minimum(1,loss))))
 return np.asarray(out)
def show():
 m=stage(100);i=J(R/'A7/pairsearch.json')
 for ff in ['loads','p']:
  for v in i[ff][:3]:
   d,r,Y=pattern(m,v['sites'],v['loads'])
   for target in [.80,.82,.825]:
    t=d-ndtri(target);L=floor(d,r,t,90);j=np.argsort(L)[:7]
    print(ff,'alpha',ndtr(-t).sum().round(5),'min',L[j].round(4),'at',j+1)
if __name__=='__main__':show()

