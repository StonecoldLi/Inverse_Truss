"""Fixed-coefficient polynomial on the complementary graph, all quantities in SI.
No reference field, FE factorization or load-dependent coefficient enters this predictor.
The training script fits the small linear map using separate grids.
"""
from core import *
from coarse import block_inverse
import scipy.linalg as la

def reduced_basis(x,sy,kind='Aug'):
    if kind=='none':return np.empty((len(x['free']),0))
    if kind=='Aug':
        from augmented import build
        return build(x,sy)[0]
    if kind=='V64':
        from physical import trial
        return trial(x,sy,'V64')
    raise ValueError(kind)

def jmatrix(x,k):
    """JJ' is the inverse of the constrained 3x3 nodal block diagonal."""
    mats=block_inverse(x,k)
    L=np.linalg.cholesky(.5*(mats+mats.transpose(0,2,1)))
    f=x['free'];n=len(L)
    J=sp.bsr_matrix((L,np.arange(n),np.arange(n+1)),shape=(3*n,3*n)).tocsr()[f][:,f]
    J.eliminate_zeros()
    return J

class GraphFilter:
    def __init__(self,x,kind='Aug',sy=None,V=None):
        self.x=x;self.f=x['free'];self.c=x['fixed'];self.kind=kind
        self.sy=sy=system(x) if sy is None else sy
        self.B,self.Bc,self.k,K=sy; self.K=K
        V=reduced_basis(x,sy,kind) if V is None else V
        if V.shape[1]:
            T=V.T@(K@V)
            L=la.cholesky(.5*(T+T.T),lower=True,check_finite=True)
            Z=la.solve_triangular(L,V.T,lower=True).T.copy(order='C')
        else:Z=V
        self.Z=Z
        self.Y=K@Z
        self.J=J=jmatrix(x,self.k)
        self.JT=J.T.tocsr()
        A=(self.JT@K@J).tocsr()
        self.T=(sp.eye(len(self.f),format='csr')-A).tocsr()
        self.L=self.JT@self.Y
        self.dim=Z.shape[1]
        self.n=len(self.f)
    def P(self,u):
        return u-self.Z@(self.Y.T@u)
    def coarse(self,f):
        return self.Z@(self.Z.T@f)
    def setup(self,f):
        a=self.Z.T@f
        return self.Z@a, self.JT@(f-self.Y@a)
    def propagate(self,u):
        return self.T@u+self.L@(self.L.T@u)
    def op(self,u):
        return u-self.propagate(u)
    def terms(self,g,degree):
        if degree<1:raise ValueError('positive term count required')
        prev=g
        yield prev
        if degree>1:
            now=self.propagate(g)
            yield now
            for j in range(2,degree):
                prev,now=now,2*self.propagate(now)-prev
                yield now
    def finish(self,u):
        return self.P(self.J@u)
    def map(self,u,F):
        return from_u(self.x,F,u.T,self.B,self.Bc,self.k)
    def predict(self,F,coefs=None):
        f=F[:,self.f].T.copy()
        if coefs is None:return self.map(self.coarse(f),F)
        base,h=self.setup(f)
        # Accumulate one linear operator shared by all right-hand sides.
        total=np.zeros_like(h)
        for a,t in zip(coefs,self.terms(h,len(coefs))):total+=a*t
        return self.map(base+self.finish(total),F)
    def evaluate_many(self,F,bank):
        base,h=self.setup(F[:,self.f].T.copy())
        yield 0,self.map(base,F)
        sums={k:np.zeros_like(h) for k in bank}
        for i,v in enumerate(self.terms(h,max(bank)),1):
            for k in list(sums):
                sums[k]+=bank[k][i-1]*v
                if i==k:
                    yield k,self.map(base+self.finish(sums.pop(k)),F)
    def pcg(self,F,steps,rtol=1.e-12):
        """CG on the consistent projected equation. Columns are independent."""
        f=F[:,self.f].T.copy();base,h=self.setup(f)
        # Roundoff in the nullspace can dominate once a column is converged.
        # Project residuals on the orthogonal complement of J^{-1}Z.
        if self.dim:
            if not hasattr(self,'null'):
                a=sp.linalg.spsolve_triangular(self.J,self.Z,lower=True)
                self.null=np.linalg.qr(a,mode='reduced')[0]
            U=self.null
            h=h-U@(U.T@h)
        r=h.copy();t=np.zeros_like(h);p=r.copy()
        rho=(r*r).sum(0);initial=rho.copy()
        active=rho>1.e-26*((self.JT@f)**2).sum(0)
        for j in range(1,max(steps)+1):
            if active.any():
                Ap=self.op(p);den=(p*Ap).sum(0)
                if (den[active]<=0).any():raise ValueError('loss of definiteness in projected CG')
                alpha=np.divide(rho,den,where=active,out=np.zeros_like(rho))
                t+=p*alpha;r-=Ap*alpha
                if self.dim:r-=U@(U.T@r)
                next_rho=(r*r).sum(0)
                active&=next_rho>rtol**2*initial
                beta=np.divide(next_rho,rho,where=active,out=np.zeros_like(rho))
                p=r+beta*p
                rho=next_rho
            if j in steps:yield j,self.map(base+self.finish(t),F)
    def extra_one(self,F,col):
        """One additional Ritz direction per individual load (not one shared extra space)."""
        f=F[:,self.f].T.copy();base,h=self.setup(f)
        u=self.P(col.T) if col is not None else self.finish(h)
        den=(u*(self.K@u)).sum(0);numer=(u*(f-self.K@base)).sum(0)
        a=np.divide(numer,den,where=(den>0),out=np.zeros_like(numer))
        return self.map(base+u*a,F)
    def residual(self,P,F):
        f=F[:,self.f].T
        return (f-self.K@P[0].T).T

def load_bank(path,kind='Aug'):
    cfg=jread(path)
    return {int(k):np.asarray(v['weights'],float) for k,v in cfg[kind].items()}


def cycles(op,F,coef,counts=(1,2,4)):
    """Repeat the same polynomial as a stationary residual correction.
    Each call maintains the infinitesimal-force superposition property in exact arithmetic.
    """
    fed=F[:,op.f].T.copy()
    u=np.zeros_like(fed)
    for i in range(1,max(counts)+1):
        residual=fed-op.K@u if i>1 else fed
        base,h=op.setup(residual)
        y=np.zeros_like(h)
        for a,t in zip(coef,op.terms(h,len(coef))):y+=a*t
        u+=base+op.finish(y)
        # A yielded solution must not alias the state changed on the next iteration.
        if i in counts:yield i,op.map(u.copy(),F)

