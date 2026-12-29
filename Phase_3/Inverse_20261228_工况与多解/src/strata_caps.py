"""Physical screening for single losses with one to four support movements. G100.
All fixed point loads at 9.95 kN and 100.5% peak. Exact worst corners in the given linear model.
"""
from b15 import setup
from core import *
def run():
 m=model(100);z=setup(m);nl=m.Nsite;nf=len(m.free)
 assert nl==17 and len(z.iz)==4
 peak=9.95*1.005;F=forces(m,np.arange(nl),peak)
 u,n=direct(m,F)
 X=np.hstack([u,z.U]);B=np.hstack([n,z.N])
 R=np.vstack([X*1000,B/m.A[:,None]*1.e-6])
 J=np.vstack([m.V*1000,z.Q*z.w[:,None]/z.w[None,:]/m.A[:,None]*1.e-6])
 c=.25/(1.-.25*m.rho)
 def response(i):
  return R if i<0 else R+J[:,[i]]*c[i]*B[i]
 def interval(v,k):
  q=abs(v[:,nl:]);top=np.partition(q[:,2:],-k,axis=1)[:,-k:].sum(1) if k else 0.
  # Worst-case across any slot in the linear-trend schedule.
  return q[:,0]*1.60+q[:,1]*.65+100.*top
 def sign(a):return np.where(a>=0,1.,-1.)
 out=[];checks=[]
 for k in range(5):
  val=np.zeros((nl,2));which=np.full((nl,2,2),-1)
  for i in range(-1,m.m):
   r=response(i);a=abs(r[:,:nl])+interval(r,k)[:,None]
   for g,x in enumerate([a[:nf],a[nf:]]):
    idx=x.argmax(0);top=x.max(0);select=val[:,g]<top
    val[select,g]=top[select];which[select,g,0]=i;which[select,g,1]=idx[select]+g*nf
  for j in range(nl):
   item=dict(load_node1=m.nodes[j]+1,nominal_kN=9.95,force_kN=peak,moving=k,worst_mm=val[j,0],worst_MPa=val[j,1],
             met=int(val[j,0]<=8. and val[j,1]<=80. and peak<=10.))
   for g,name in enumerate(['u','stress']):
    i,cell=which[j,g];r=response(i)[cell];p=sign(r[j])
    amp=np.zeros(6);amp[:2]=np.array([1.6,.65])*p*sign(r[nl:nl+2])
    if k:
     ids=np.argsort(abs(r[nl+2:]))[-k:]
     amp[ids+2]=100.*p*sign(r[nl+2:][ids])
    # Rebuild a real stiffness matrix and impose the computed adverse corner.
    U,N=direct(m,F[:,[j]],[] if i<0 else [i],[] if i<0 else [.25],thermal=z.t@amp[:,None],support=z.v@amp[:,None])
    v=np.r_[U[:,0]*1.e3,N[:,0]/m.A*1.e-6]
    e=abs(abs(v[cell])-val[j,g]);assert e<1.e-8
    item[name+'_damaged_member1']=int(i+1);item[name+'_dof_or_member1']=int(m.free[cell]+1 if g==0 else cell-nf+1)
    checks.append(dict(load_node1=m.nodes[j]+1,moving=k,target=name,damaged_member1=i+1,location1=item[name+'_dof_or_member1'],
        gate=val[j,g],actual=abs(v[cell]),error=e,**dict(zip(['temp_K','grad_K','s1_um','s2_um','s3_um','s4_um'],amp))))
   out.append(item)
 assert min(x['met']for x in out)==1
 tab(T/'B22_caps.csv',out);tab(K/'B22_载荷角点复核.csv',checks)
 print(len(out),len(checks),max(x['error']for x in checks))
 for q in ['worst_mm','worst_MPa']:print(max(out,key=lambda t:t[q]))
if __name__=='__main__':run()
