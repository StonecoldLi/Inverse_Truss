"""The same fixed-load catalog as repeat.SingleCatalog, via reciprocity.
Numba is optional. A very small (slow) Python fallback is kept for inspection.
Nothing is learned or inferred by the calculation.
"""
from repeat import SingleCatalog,output_index,check,np
try:
    from numba import njit
    JIT=True
except ImportError:
    def njit(f):return f
    JIT=False

@njit
def _rows(p,lp,li,lv,di,ip,ix,b,q,full):
    """Unit-lower CSC L (diagonal first). q indexes permuted free coordinates."""
    n=p.size;m=ip.size-1
    x=np.empty(n);R=np.empty(m)
    if full:Y=np.empty((m,q.size))
    else:Y=np.empty((0,0))
    for i in range(m):
        x[:]=0.
        lo=n
        for a in range(ip[i],ip[i+1]):
            j=p[ix[a]];lo=min(lo,j)
            x[j]+=b[a]
        acc=0.
        # Sparse triangular substitution: skip branches with zero incident load.
        for j in range(lo,n):
            v=x[j]
            if v!=0.:
                for h in range(lp[j]+1,lp[j+1]):
                    x[li[h]]-=v*lv[h]
                x[j]=v*di[j];acc+=v*x[j]
        R[i]=acc
        if full:
            for j in range(n-1,-1,-1):
                v=x[j]
                for h in range(lp[j]+1,lp[j+1]):
                    v-=x[li[h]]*lv[h]
                x[j]=v
            for j in range(q.size):Y[i,j]=x[q[j]]
    return R,Y

class ReciprocalCatalog(SingleCatalog):
    """M only. Reuse one stable, symmetric, equal-permutation factorization.
    Provide sy,Y from core.exact(..., return_lu=True); stations index free DOFs.
    Destroy and rebuild the table whenever the geometry or intact stiffness changes.
    """
    def __init__(self,sy,Y,stations,width=32,dual=True):
        B,C,k,K,lu=sy;B=B.tocsr()
        self.n=len(k);self.S=output_index(stations,B.shape[1]).copy()
        self.N0=np.array(Y[1].T,order='C',copy=True)
        p=lu.perm_r.copy()
        L=lu.L.tocsc(copy=True);L.sort_indices()
        d=lu.U.diagonal()
        check(np.array_equal(p,lu.perm_c) and d.min()>0 and np.isfinite(d).all(),'Need a symmetric positive factor')
        check(np.array_equal(L.indices[L.indptr[:-1]],np.arange(len(d))) and np.all(L.data[L.indptr[:-1]]==1.),'Unit L expected')
        check(np.all(np.diff(L.indptr)>0) and np.isfinite(L.data).all(),'Invalid lower factor')
        # Check U = D L^T without a dense inverse or a dense diagonal matrix.
        er=lu.U-L.T.multiply(d[:,None])
        self.factor_error=np.max(np.abs(er.data),initial=0.)/np.max(d)
        check(self.factor_error<1.e-11,'Factor discrepancy. Use SingleCatalog instead.')
        rho,V=_rows(p,L.indptr,L.indices,L.data,1./d,B.indptr,B.indices,B.data,p[self.S],not dual)
        self.rho=k*rho
        if dual:
            # Split into blocks. At most width dense free-coordinate unit vectors at once.
            check(width>=1,'width')
            z=np.empty((len(k),len(self.S)))
            for a in range(0,len(self.S),width):
                s=self.S[a:a+width];P=np.zeros((len(p),len(s)),order='F')
                P[s,np.arange(len(s))]=1.
                z[:,a:a+len(s)]=B@lu.solve(P)
            self.V=z
        else:self.V=V
        check(np.isfinite(self.V).all() and self.rho.min()>=-1.e-9 and self.rho.max()<=1.+1.e-9,'Invalid compliance')

