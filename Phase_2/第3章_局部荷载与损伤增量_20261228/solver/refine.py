"""Optional high-precision residuals. Retains the nominal double sparse factors.
Reference coefficients here are the stored double axial B and k. This does not
remove modeling uncertainty, errors in the input or geometry rounding.
"""
from decimal import Decimal,localcontext
import numpy as np
from reanalysis import check,Influence
def dec(r):return Decimal.from_float(float(r))
def mat(A):
    return np.array([[dec(v) for v in row] for row in A],dtype=object)
def actions(B):
    v=B.copy().tocsr()
    v.eliminate_zeros()
    rows=[[(int(v.indices[i]),dec(v.data[i])) for i in range(l,r)] for l,r in zip(v.indptr[:-1],v.indptr[1:])]
    return rows
def dot(A,x):
    # usual one row per bar, x a single column of displacements
    zero=Decimal(0)
    return [sum((w*x[k] for k,w in a),zero) if a else zero for a in A]
def mul(A,x):
    return np.asarray([dot(A,u) for u in x],dtype=object)
class IterativeAccuracy:
    """Nominal and incremental iterative refinement for a previously built Influence."""
    def __init__(self,ic,steps=2,digits=42):
        check(steps>=1 and digits>=30,'Refinement needs at least one step and 30 digits')
        self.ic=ic;self.steps=steps;self.digits=digits
        self.B=actions(ic.B);self.Bt=actions(ic.B.T);self.Ct=actions(ic.Bc.T)
        self.k=np.array([dec(v) for v in ic.k],dtype=object)
        f=mat(ic.F[:,ic.f]);u=mat(ic.Y[0])
        with localcontext() as ctx:
            ctx.prec=digits
            for j in range(steps+1):
                N=mul(self.B,u)*self.k
                r=f-mul(self.Bt,N)
                if j<steps:u+=mat(ic.lu.solve(np.asarray(r,dtype=float).T).T)
            self.r0=np.linalg.norm(r.astype(float),axis=1)
            self.n0=N
    def delta(self,I,d,g=None,initial=None,DF=None):
        ic=self.ic;ix,d,g=ic.parameters(I,d,g)
        if initial is None:initial=ic.delta(I,d,g)
        if DF is None:DF=np.outer(g,ic.T[:,ix]@d) if g.any() else np.zeros_like(ic.F)
        # Double-precision low-rank corrections. No second global factorization.
        root=np.sqrt(d)
        R=np.eye(len(ix))-(root[:,None]*ic.S[np.ix_(ix,ix)])*root[None,:]
        L=np.linalg.cholesky(R)
        H=ic.H[:,ix]
        W=np.linalg.solve(L,(H*root).T)
        u=mat(initial[0]);f=mat(DF[:,ic.f]);c=mat(DF[:,ic.c])
        with localcontext() as ctx:
            ctx.prec=self.digits
            ds=np.array([dec(t) for t in d],dtype=object)
            for j in range(self.steps+1):
                dn=mul(self.B,u)*self.k
                dn[:,I]-=ds*(dn[:,I]+self.n0[:,I])
                res=f-mul(self.Bt,dn)
                rhs=res.astype(float).T
                if j<self.steps:u+=mat((ic.lu.solve(rhs)+W.T@(W@rhs)).T)
            dr=mul(self.Ct,dn)-c
        return [p.astype(float) for p in (u,dn,dr)],self.r0,np.linalg.norm(rhs,axis=0)

