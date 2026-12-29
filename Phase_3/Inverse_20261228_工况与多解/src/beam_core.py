"""Condensed symmetric Reissner member. SI core, observation units in names.

Vectorization of T05a/beam.py and T05a/local_check/solve.py. No I/O.
Axial-only chords at the space frame level; end spring rotations are relative
to the chord. Each straight chord solves the same beam with zero rotation.
"""
import numpy as np
from numpy.polynomial import Polynomial, Legendre

_DS5 = (0., .10, .25)
_RS5 = (0., .001, .002, .005, .01, .02)
_SD5 = dict(dx_mm=.02, mid_mm=.05, quarter_mm=.05, reaction_N=50.,
            plus_ue=5., minus_ue=5., center_ue=5/np.sqrt(2), flex_ue=5/np.sqrt(2),
            mean_ue=5/np.sqrt(2), diff_ue=5*np.sqrt(2))


def _interp5():
    knots = np.r_[-1., Legendre.basis(6).deriv().roots(), 1.]
    p = [Polynomial.fromroots(np.delete(knots, j)) for j in range(7)]
    return [q/q(t) for q,t in zip(p,knots)]


class _Grid5:
    def __init__(self, n, ratio):
        self.n=n
        self.size=m=3*n
        self.r=ratio
        self.poly=_interp5()
        self.xg,self.wg=np.polynomial.legendre.leggauss(12)
        def basis(x):
            j=np.minimum((x*n).astype(int),n//2-1)
            t=2*(x*n-j)-1
            h=np.zeros((len(x),m+1));b=np.zeros_like(h)
            for k,p in enumerate(self.poly):
                h[np.arange(len(x)),6*j+k]=p(t)
                b[np.arange(len(x)),6*j+k]=p.deriv()(t)*(2*n)
            return h[:,:-1],b[:,:-1]
        x=((1+self.xg[None,:]+2*np.arange(n//2)[:,None])/(2*n)).ravel()
        w=np.tile(self.wg,n//2)/(2*n)
        self.h,b=basis(x)
        self.theta,jac,_=self.shape(x)
        self.ds=jac*w
        self.arc=2*self.ds.sum()
        self.K=(b.T*(w/jac))@b
        self.G=self.h.T*self.ds
        cx=np.linspace(0,.5,16*n+1)
        self.ct,self.cj,self.ck=self.shape(cx)
        self.ch,self.cd=basis(cx)
        self.tip=self.cd[-1]

    def shape(self,x):
        t=np.pi*self.r*np.cos(np.pi*x)
        jac=np.hypot(1,t)
        return np.arctan(t),jac,-np.pi**2*self.r*np.sin(np.pi*x)/jac**3

    def solve(self,p,d,P,v0=None):
        # Six rows of physical constants. Stiffness, loads, angles use SI.
        L,rad,EA0,EI0,ks0,env=p
        EA=EA0*(1-d);EI=EI0*(1-d)
        u=EI/(L*L)
        e=u/EA;g=u/(ks0*(1-d));k=env*L/u
        A=self.K.copy()
        A[0,0]+=1/(1-d)
        v=np.zeros((len(L),self.size)) if v0 is None else v0.copy()
        for it in range(1,13):
            t=v@self.h.T
            ang=self.theta+t
            c=np.cos(ang);s=np.sin(ang)
            x0=-4*((np.sin(self.theta+t/2)*np.sin(t/2))@self.ds)
            C=2*((e[:,None]*c*c+g[:,None]*s*s)@self.ds)
            n=(P/u-k*x0)/(1+k*C)
            f=n*(e-g)
            W=(s*(1+f[:,None]*c))@self.G.T
            R=v@A.T+n[:,None]*W
            residual=abs(R).max(axis=1)
            if np.max(residual)<2e-12 or it==12:break
            geo=n[:,None]*(c+f[:,None]*(c*c-s*s))
            T=A+(self.G*geo[:,None,:])@self.h+(2*k/(1+k*C))[:,None,None]*W[:,:,None]*W[:,None,:]
            v-=np.linalg.solve(T,R[...,None])[...,0]
        N=u*n
        dx=L*(x0+n*C)
        dy=2*np.cos(self.theta+t/2)*np.sin(t/2)+f[:,None]*s*c
        mid=L*(self.r+dy@self.ds)
        q=len(self.ds)//2
        quarter=L*(self.r/np.sqrt(2)+dy[:,:q]@self.ds[:q])
        M=EI0/L*v[:,0]
        eq=abs(N+env*dx-P)
        moment=abs((EI/L)*(v@self.tip)-M-N*mid)
        stability=1-abs(n)*(1+abs(f))*(self.arc/np.pi)**2
        bend=(v@self.cd.T)/(L[:,None]*self.cj)
        phi=self.ct+v@self.ch.T
        local=(e*n)[:,None]*np.cos(phi)
        gamma=-(g*n)[:,None]*np.sin(phi)
        peak=np.zeros(len(L))
        for h in (rad,-rad):
            ref=1-(h/L)[:,None]*self.ck
            fibre=(local-h[:,None]*bend)/ref
            norm=np.hypot(1+fibre,gamma/ref)-1
            peak=np.maximum(peak,np.maximum(abs(fibre),abs(norm)).max(axis=1))
        # Chord coordinate gauge is wholly in the last half-span element.
        width=.05/L
        x=.5+width[:,None]*(self.xg-1)/2
        tg,jg,kg=self.shape(x)
        sg=jg*self.wg*.05
        g0=sg.sum(axis=1)
        offset=(rad/L)*np.sum(sg*kg,axis=1)/g0
        t0=1-2*self.n*width
        t=1+self.n*width[:,None]*(self.xg-1)
        rot=np.zeros_like(t);vl=np.zeros(len(L))
        for j,q in enumerate(self.poly[:-1]):
            rot+=v[:,j-6,None]*q(t)
            vl+=v[:,j-6]*q(t0)
        center=1e6*e*n*np.sum(np.cos(tg+rot)*sg,axis=1)/g0
        flex=2e6*rad*vl/g0
        plus=(center+flex)/(1-offset);minus=(center-flex)/(1+offset)
        return dict(dx_mm=1000*dx,mid_mm=1000*mid,quarter_mm=1000*quarter,
            reaction_N=N,center_ue=center,flex_ue=flex,offset=offset,
            plus_ue=plus,minus_ue=minus,mean_ue=(plus+minus)/2,diff_ue=plus-minus,
            peak=peak,eq_N=eq,moment_Nm=moment,residual=residual,stability=stability,
            iterations=np.full(len(L),it)),v


