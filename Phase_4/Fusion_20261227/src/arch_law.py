"""Two-sine, pin-ended Euler beam-column as a *conditional* probe, SI.
No measured curvature is called a stress-free imperfection. Tension positive.
Using a material reduction d scales axial and bending stiffness together.
"""
import numpy as np
E=206e9
A=.010
Do=.20
Di=np.sqrt(Do**2-4*A/np.pi)
I=np.pi*(Do**4-Di**4)/64
EA=E*A
EI=E*I
def cshape(amps):return A*np.sum(np.square(amps),axis=-1)/(2*I)
def compliance(L,a,N,d):
    # s is the rescaled axial load, R is loaded / unloaded harmonic amplitude.
    s=N/(1.-d)
    x=L/EA*s
    deriv=L/EA
    for m in [1,2]:
        k2=(m*np.pi)**2
        q=s*L**2/(k2*EI)
        R=1./(1.+q)
        b=k2*a[...,m-1]**2/(4.*L)
        x=x+b*q*(2.+q)*R**2
        deriv=deriv+b*2*L**2/(k2*EI)*R**3
    return x,deriv/(1.-d)
def rod(L,a,d,N0,rho,check=False):
    # n + env*x(n)=N0/rho. Broadcast leading axes, loads are the last axis.
    L=np.asarray(L)[...,None];a=np.asarray(a)[...,None,:]
    d=np.asarray(d)[...,None];rho=np.asarray(rho)[...,None]
    env=EA/L*(1.-rho)/rho
    force=N0/rho;n=N0
    for _ in range(4):
        x,p=compliance(L,a,n,d)
        n=n-(n+env*x-force)/(1.+env*p)
    x,p=compliance(L,a,n,d)
    if check:
        assert np.max(abs(n+env*x-force))<1.e-7
        assert np.min(1.+n*L**2/(np.pi**2*EI*(1.-d)))>.88
    # Differentiate implicit compatibility with respect to modulus reduction.
    g=n*p/(1.-d)/(1.+env*p)
    return x-N0*L/EA,g,n
def identify(L,a,obs,N0,rho):
    # One-dimensional least squares, known rod, two loads.
    h=N0*L[...,None]/EA*rho[...,None]
    c=(h*obs).sum(-1)/(h*h).sum(-1)
    d=np.clip(np.maximum(0,c)/(1+rho*np.maximum(0,c)),0,.25)
    d=np.clip(1.-(1+cshape(a))*(1.-d),0,.25)
    for _ in range(4):
        v,dv,_=rod(L,a,d,N0,rho)
        d=np.clip(d+np.sum(dv*(obs-v),axis=-1)/np.sum(dv*dv,axis=-1),0.,.25)
    fit,df,_=rod(L,a,d,N0,rho,check=True)
    change=np.clip(d+np.sum(df*(obs-fit),axis=-1)/np.sum(df*df,axis=-1),0.,.25)
    assert np.max(np.abs(change-d))<1e-7
    return d
