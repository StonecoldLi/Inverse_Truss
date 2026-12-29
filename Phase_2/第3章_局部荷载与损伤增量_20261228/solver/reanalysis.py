"""Known stiffness reductions in a stable pin-jointed model. SI, one row per load.
Only selected columns of the nominal FE inverse are used. No parameter estimation.
The public CLI translates original member numbers to zero-based internal indices.
"""
from core import *
def check(test,msg):
    if not test: raise ValueError(msg)

def ids_valid(I,m):
    i=np.asarray(I)
    check(i.ndim==1 and len(i)>0 and i.dtype.kind in 'iu' and i.min()>=0 and i.max()<m
          and len(set(i.tolist()))==len(i),'Require distinct zero-based member positions')
    return i.astype(int)
def data(I,d,n,g=None):
    d=np.asarray(d,float)
    check(d.shape==(len(I),) and np.isfinite(d).all() and d.min()>=0 and d.max()<1.,'Require 0 <= d < 1 per member')
    g=np.zeros(n) if g is None else np.asarray(g,float)
    check(g.shape==(n,) and np.isfinite(g).all(),'Supply a bare-weight coefficient per force row')
    return d,g
def uplift(x,I,density=7850.,gravity=9.81):
    """Each column removes the full weight of one bar. No roof/accessory weight."""
    check(np.isfinite([density,gravity]).all() and min(density,gravity)>0.,'Invalid bare weight')
    ed=x['connectivity'][I]
    T=np.zeros((x['xyz_m'].size,len(I)))
    T[3*ed+2,np.arange(len(I))[:,None]]=(.5*density*gravity*x['area_m2'][I]*x['length_m'][I])[:,None]
    return T

def batches(lu,H,width=32):
    check(width>0,'Batch size')
    n=H.shape[1]
    if n<=width: return lu.solve(np.asfortranarray(H))
    out=np.empty(H.shape,order='F')
    for i in range(0,n,width):
        s=slice(i,i+width);out[:,s]=lu.solve(np.asfortranarray(H[:,s]))
    return out

class Influence:
    """Reuse on the same nominal structure. Keep geometry, supports and materials fixed."""
    def __init__(self,x,F,I,sy=None,weight=None):
        self.x=x;self.f=x['free'];self.c=x['fixed']
        if sy is None:
            self.Y,sy=exact(x,F,True)
        else:
            b,c,k,K,lu=sy
            self.Y=from_u(x,F,lu.solve(np.asfortranarray(F[:,self.f].T)).T,b,c,k)
        self.B,self.Bc,self.k,self.K,self.lu=sy
        self.F=F;self.I=I=ids_valid(I,len(self.k))
        self.s=np.sqrt(self.k[I])
        self.A=self.B[I].multiply(self.s[:,None]).tocsr()
        self.H=batches(self.lu,self.A.T.toarray())
        S=self.A@self.H
        check(np.max(abs(S-S.T))<1e-8,'Asymmetric transfer matrix')
        self.S=(S+S.T)*.5
        rho=self.S.diagonal()
        check(np.all((rho>=-1.e-9)&(rho<=1+1.e-9)),'Leverage check failed')
        self.T=self.V=self.W=None
        if weight is not None:
            self.T=uplift(x,I,*weight)
            self.V=batches(self.lu,self.T[self.f])
            self.W=self.A@self.V
        self.q=self.Y[1][:,I].T/self.s[:,None]
        self.pos={int(i):a for a,i in enumerate(I)}
    def parameters(self,I,d,g):
        I=ids_valid(I,len(self.k))
        ix=np.array([self.pos[int(i)] for i in I],int)
        d,g=data(I,d,len(self.F),g)
        if g.any():check(self.T is not None,'Bare weight inputs required')
        return ix,d,g
    def delta(self,I,d,g=None,mode='exact'):
        """exact, tangent at zero, or sum of separate exact single-member states."""
        ix,d,g=self.parameters(I,d,g)
        m=np.ix_(ix,ix)
        q=self.q[ix]
        S=self.S[m]
        work=g.any()
        if mode=='exact':
            if work:q=q+(self.W[m]@d)[:,None]*g
            t=np.sqrt(d)
            R=np.eye(len(ix))-(t[:,None]*S)*t[None,:]
            if len(ix)==1:
                check(R[0,0]>1.e-10,'Unsafe denominator, reassemble')
                a=q*(d[0]/R[0,0])
            else:
                L=np.linalg.cholesky(R)
                check(min(L.diagonal())>1.e-5,'Unreliable pivots, reassemble')
                a=t[:,None]*np.linalg.solve(L.T,np.linalg.solve(L,t[:,None]*q))
        elif mode=='tangent':a=d[:,None]*q
        elif mode=='separate':
            if work:q=q+(self.W[m].diagonal()*d)[:,None]*g
            a=(d/(1.-d*S.diagonal()))[:,None]*q
        else:raise ValueError(mode)
        du=self.H[:,ix]@a
        if work:du+=(self.V[:,ix]@d)[:,None]*g
        dn=self.k[:,None]*(self.B@du)
        dn[self.I[ix]]-=self.s[ix,None]*a
        dr=self.Bc.T@dn
        if work:dr-=(self.T[:,ix][self.c]@d)[:,None]*g
        return [du.T,dn.T,dr.T]
    def jacobian(self,I,d,g=None):
        """Derivative per unit reduction fraction at current d, in I order.
        Returns arrays r by loads by output. Small dense solve includes interactions.
        """
        ix,d,g=self.parameters(I,d,g)
        S=self.S[np.ix_(ix,ix)]
        W=self.W[np.ix_(ix,ix)] if g.any() else np.zeros_like(S)
        q=self.q[ix]+(W@d)[:,None]*g
        R=np.eye(len(ix))-d[:,None]*S
        a=np.linalg.solve(R,d[:,None]*q)
        deriv=[]
        for j in range(len(ix)):
            rhs=(d*W[:,j])[:,None]*g
            rhs[j]+=q[j]+S[j]@a
            da=np.linalg.solve(R,rhs)
            du=self.H[:,ix]@da
            if g.any():du+=self.V[:,ix[j],None]*g
            dn=self.k[:,None]*(self.B@du);dn[self.I[ix]]-=self.s[ix,None]*da
            dr=self.Bc.T@dn
            if g.any():dr-=self.T[self.c,ix[j],None]*g
            deriv.append([du.T,dn.T,dr.T])
        return [np.stack(q) for q in zip(*deriv)]

def refactor_change(x,F,b,c,k,Y0,I,d,DF=None):
    """Independent reference. Reassemble the damaged operator, solve changed totals
    and the incremental equilibrium equations separately. Explicit incremental loads
    retain small gravity changes on constrained coordinates.
    """
    d=np.asarray(d);kd=k.copy();kd[I]*=1-d;f=x['free'];fc=x['fixed']
    Kd=(b.T@b.multiply(kd[:,None])).tocsc();lu=factor(Kd)
    if DF is None:DF=np.zeros_like(F)
    Ft=F+DF
    u=lu.solve(np.asfortranarray(Ft[:,f].T)).T
    total=from_u(x,Ft,u,b,c,kd)
    div=d[:,None]*Y0[1][:,I].T
    du=lu.solve(np.asfortranarray(DF[:,f].T+b[I].T@div))
    dn=kd[:,None]*(b@du);dn[I]-=div
    dr=c.T@dn-DF[:,fc].T
    return [du.T,dn.T,dr.T],total,(kd,Kd,lu)

def lower_bound(K):
    """Numerical lower eigenvalue bound, NOT a certified interval factorization."""
    n=K.shape[0]
    if n<4:est=np.linalg.eigvalsh(K.toarray())[0]
    else:
        v0=np.random.default_rng(1703).standard_normal(n)
        est=sp.linalg.eigsh(K,k=1,sigma=0.,which='LM',v0=v0,tol=1e-7,return_eigenvectors=False)[0]
    check(est>0,'Nonpositive minimum eigenvalue')
    for s in (.5,.1,.01):
        mu=est*s
        try:
            M=K-sp.eye(n,format='csc')*mu
            lu=factor(M.tocsc())
            return float(est),float(mu),float(min(lu.U.diagonal()))
        except (ValueError,RuntimeError): pass
    raise ValueError('Cannot bound condition. Reassemble or review supports.')

class ErrorBound:
    """Residual bound in exact arithmetic, conditional on mu I <= K.
    Checks independently supplied force fields too. No truth field required.
    """
    def __init__(self,x,F,b,c,k,mu,Y0):
        self.f=x['free'];self.c=x['fixed']
        self.b=b;self.bc=c;self.k=k;self.mu=mu
        self.nc=np.sqrt(abs(c).sum(axis=0).max()*abs(c).sum(axis=1).max())
        self.N=(b@Y0[0].T)*k[:,None]
        self.r0=norm(F[:,self.f].T-b.T@self.N,axis=0)
        self.fac=np.sqrt(k.max()/mu)
    def estimate(self,Delta,I,d,DF):
        du,dn,dr=Delta
        Npre=self.k[:,None]*(self.b@du.T)
        Npre[I]-=d[:,None]*(Npre[I]+self.N[I])
        rD=norm(DF[:,self.f].T-self.b.T@Npre,axis=0)
        h=max(d)
        D=(rD+h*self.r0)/(1-h)
        u=D/self.mu
        n=self.fac*(D+h*self.r0)+norm(dn.T-Npre,axis=0)
        r=self.nc*n+norm(dr.T+DF[:,self.c].T-self.bc.T@dn.T,axis=0)
        return u,n,r,rD

