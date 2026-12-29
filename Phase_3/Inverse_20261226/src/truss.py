"""Ten explicitly synthetic, all-pin triangular prism trusses. Not MST models."""
from base import *
def truss(h):
 nb=[6,7,8,9,10,11,12,13,14,16][h]
 dx=2.5;w=2.2+.15*(h%3);H=2.0+.18*(h%4)
 x=np.array([[i*dx,y,z] for i in range(nb+1) for y,z in [(-w/2,0.),(w/2,0.),(0.,H)]])
 edges=[];roles=[]
 def add(i,j,role='web'): edges.append([i,j]);roles.append(role)
 for k in range(nb):add(3*k+2,3*k+5,'upper_chord')
 for k in range(nb):
  for j in [0,1]:add(3*k+j,3*k+j+3,'lower_chord')
 for k in range(nb+1):
  for j,l in [(0,1),(1,2),(2,0)]:
   add(3*k+j,3*k+l)
   if k<nb:
    add(3*k+j,3*k+3+l);add(3*k+l,3*k+3+j)
 c=np.array(edges);role=np.array(roles)
 # At x=0: one pin and one vertical support. Far end: YZ restraint and Z restraint.
 fixed=np.array([0,1,2,5,9*nb+1,9*nb+2,9*nb+5]);free=np.setdiff1d(np.arange(x.size),fixed)
 A=np.where(role=='web',1.05e-3,2.25e-3)*(1+.06*(nb-6));E=np.full(len(c),2.06e11)
 Full=np.zeros((x.size,2));top=3*np.arange(nb+1)+2;f=np.ones(nb+1);f[[0,-1]]=.5
 Full[3*top+2,0]=-8000*f
 Full[3*top+1,1]=3200*f;Full[3*top+2,1]=1800*f
 F=Full[free];z=np.flatnonzero(free%3==2)
 M,e=prep(x,c,free,E,A,role,F,z,100+h,np.array(['Gtop','Lat']),None)
 # Nominal greedy log utility fit before generating cases; same order for Z and XYZ.
 inc=(M.V[M.xyz]**2).sum(1)*((M.N**2).sum(1)*(.1/(1-.1*M.rho))**2/2/1.25e-6**2)
 cum=1;idx=[]
 for _ in z:
  val=np.log1p(inc/cum)@M.w;val[idx]=-np.inf;i=int(val.argmax());idx.append(i);cum=cum+inc[i]
 M.z=M.z[idx];M.xyz=M.xyz[idx]
 e.update(bays=nb,height=H,width=w,span=dx*nb,max_stress_MPa=abs(M.N/A[:,None]).max()/1e6,max_disp_mm=abs(M.U).max()*1e3)
 assert e['min_r']>=0 and e['max_r']<=1+1e-10
 np.savez(OUT/f'models/g{100+h}.npz',**vars(M))
 return e
if __name__=='__main__':tab(OUT/'tables/trusses.csv',[truss(i) for i in range(10)])
