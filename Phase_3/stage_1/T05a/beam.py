"""Extensible Kirchhoff beam. SI, force controlled. No point-truss damage labels."""
from numpy.polynomial import Polynomial, Legendre
import numpy as np

def interpolation(degree):
    nodes=np.r_[-1.,Legendre.basis(degree).deriv().roots(),1.]
    pol=[]
    for i,x in enumerate(nodes):
        p=Polynomial.fromroots(np.delete(nodes,i))
        pol.append(p/p(x))
    return pol

def geometry(r):
    p,q=sorted(tuple(float(r[k+str(i)]) for k in 'xyz') for i in (1,2))
    x=np.subtract(q,p)
    length=np.linalg.norm(x)
    assert abs(length-float(r['L']))<1e-10
    x=x/length
    ref=np.array([0.,0.,1.]) if abs(x[2])<.95 else np.array([1.,0.,0.])
    u=ref-ref.dot(x)*x
    u=u/np.linalg.norm(u)
    v=np.cross(x,u)
    frame=np.array([x,u,v])
    assert np.max(abs(frame@frame.T-np.eye(3)))<1.e-13 and np.linalg.det(frame)>.999999999
    return p,q,frame

class Beam:
    def __init__(self,r,d,ratio,n,cfg):
        self.cfg=cfg
        self.n=n
        self.ratio=ratio
        L,D,A,I=[float(r[k]) for k in ['L','D','A','I']]
        self.L=L
        self.rad=D/2
        E=float(r['E'])*(1.-d)
        self.ea=E*A
        self.ei=E*I
        self.scale=self.ei/L**2
        deg=cfg['angle_degree']
        nq=cfg['quadrature']
        poly=interpolation(deg)
        self.size=n//2*deg
        def partition(left=0.):
            x,w=np.polynomial.legendre.leggauss(nq)
            samples=[]
            for j in range(n//2):
                a=max(left,j/n)
                b=(j+1)/n
                if a>=b:continue
                u=(a+b)/2+(b-a)/2*x
                samples.append((u,w*(b-a)/2))
            return tuple(np.concatenate(z) for z in zip(*samples))
        def mats(u):
            j=np.minimum((u*n).astype(int),n//2-1)
            t=2*(u*n-j)-1
            rows=np.arange(len(t))
            H=np.zeros((len(t),self.size+1))
            B=H.copy()
            for k,p in enumerate(poly):
                H[rows,j*deg+k]=p(t)
                B[rows,j*deg+k]=p.deriv()(t)*(2*n)
            return H[:,:-1],B[:,:-1]
        def initial(u):
            slope=ratio*np.pi*np.cos(np.pi*u)
            jac=np.hypot(1.,slope)
            return np.arctan(slope),jac,-ratio*np.pi**2*np.sin(np.pi*u)/(L*jac**3)
        u,w=partition()
        self.H,self.B=mats(u)
        self.t0,jac,k0=initial(u)
        self.ds=w*jac
        self.s=L*2*sum(self.ds)
        self.K=(self.B.T*(w/jac))@self.B
        self.jac=jac
        self.k0=k0
        self.G=self.H.T*self.ds
        h=cfg['gauge_projection_m']/L/2
        assert 0<h<.5
        g,wg=partition(.5-h)
        self.Hg,self.Bg=mats(g)
        self.tg,jg,kg=initial(g)
        self.sg=wg*jg*L*2
        self.g0=sum(self.sg)
        self.gturn=np.dot(self.sg,kg)
        self.gp=self.g0-self.rad*self.gturn
        self.gm=self.g0+self.rad*self.gturn
        assert min(self.gp,self.gm)>0
        self.jump=mats(np.array([.5-h]))[0][0]*(-2.)
        self.tip=mats(np.array([.5]))[1][0]/L
        self.j0=np.hypot(1.,np.pi*ratio)
        self.M0=mats(np.zeros(1))[1][0]/self.j0
        self.q0=np.zeros(self.size)
        self.q0[:deg+1]=[p.deriv(2)(-1)*(2*n/self.j0)**2 for p in poly]
        self.check_h,self.check_d=mats(np.linspace(0,.5,num=1+16*n))
        self.check_t,self.check_j,self.check_k=initial(np.linspace(0,.5,num=1+16*n))
        self.beam_mass=float(r['rho'])*A*self.s
        self.small_curvature=max(abs(self.check_k))*self.rad
        assert self.small_curvature<.1
    def solve(self,N,old):
        # Stationarity in the angular increment, half-beam with an exact zero rotation at midspan.
        v=old.copy()
        f=N/self.ea
        n=N/self.scale
        for iteration in range(1,self.cfg['iteration_limit']+1):
            t=self.t0+v@self.H.T
            s,c=np.sin(t),np.cos(t)
            residual=v@self.K.T+((n[:,None]*s)*(1+f[:,None]*c))@self.G.T
            err=np.max(np.abs(residual),axis=1)
            if max(err)<self.cfg['residual_tol']:break
            geo=n[:,None]*(c+f[:,None]*(c*c-s*s))
            mat=self.K+(self.G*geo[:,None,:])@self.H
            v-=np.linalg.solve(mat,residual[...,None])[...,0]
        else:raise ArithmeticError(('Newton',self.n,self.ratio,err.tolist()))
        # Sufficient bound on the depressed first tangent eigenvalue for half-span fields.
        margin=1.0-(abs(n)*(1+abs(f)))*(self.s/self.L/np.pi)**2
        if min(margin)<=0 or max(abs(f))>=1:raise ArithmeticError('stability guard')
        return v,err,margin,iteration
    def observe(self,N,v):
        L=self.L
        f=N/self.ea
        z=self.rad
        rot=v@self.H.T
        t=self.t0+rot
        # Compute small changes without subtracting the two long element lengths.
        eps=f[:,None]*np.cos(t)
        dx=2*L*((eps*np.cos(t)-2*np.sin(self.t0+rot/2)*np.sin(rot/2))@self.ds)
        dy=L*((eps*np.sin(t)+2*np.cos(self.t0+rot/2)*np.sin(rot/2))@self.ds)
        ym=dy+self.ratio*L
        turn=v@self.jump
        stretch=f*((np.cos(self.tg+v@self.Hg.T))@self.sg)
        plus=(stretch-z*turn)/self.gp
        minus=(stretch+z*turn)/self.gm
        # From recovered moment gradient Q = -dM/ds and constitutive axial resultant at the end.
        ti=np.arctan(np.pi*self.ratio)+v[:,0]
        ct,st=np.cos(ti),np.sin(ti)
        tang=self.ea*(f*ct)
        shear=-self.scale*(v@self.q0)/(1+f*ct)
        rx=-tang*ct+shear*st
        ry=-tang*st-shear*ct
        moment=self.ei/L*(v@self.M0)
        mid_res=self.ei*(v@self.tip)-N*ym
        kc=(v@self.check_d.T)/(L*self.check_j)
        mid_eps=f[:,None]*np.cos(self.check_t+v@self.check_h.T)
        peak=np.maximum.reduce([np.max(np.abs((mid_eps-a*kc)/(1-a*self.check_k)),axis=1) for a in (z,-z)])
        return dict(reaction_N=rx,transverse_N=ry,end_moment_Nm=moment,mid_balance_Nm=mid_res,
          dx_mm=dx*1000,dy_mm=dy*1000,mid_mm=ym*1000,plus_ue=plus*1e6,minus_ue=minus*1e6,
          mean_ue=(plus+minus)*5e5,diff_ue=(plus-minus)*1e6,
          center_ue=stretch/self.g0*1e6,flex_ue=-z*turn/self.g0*1e6,
          strain_peak=peak,angle_change_rad=v[:,0])
