"""Scalar selected inversion for a specified single-member forward catalog.

See Lin et al. (2011), SIAM J. Sci. Comput. 33, 1329-1351,
https://doi.org/10.1137/09077432X for selected inversion in the context
of block LDL^T. This implementation is serial, scalar and independently
written. It includes explicit member endpoint pairs in its symbolic graph.
"""
from reciprocity import np,check,output_index,SingleCatalog,JIT,njit
import scipy.sparse as sp

@njit
def _closure(n,ip,ix):
    """Elimination-tree union. Each sorted column contains the diagonal.
    All higher neighbours become a clique. Propagating only to the first
    higher neighbour is sufficient by induction.
    """
    cols=[np.empty(0,np.int32) for _ in range(n)]
    parent_child=np.full(n,-1,np.int32)
    sibling=np.full(n,-1,np.int32)
    seen=np.full(n,-1,np.int32)
    buf=np.empty(n,np.int32)
    for i in range(n):
        m=1
        buf[0]=i
        for k in range(ip[i],ip[i+1]):
            j=ix[k]
            if j>i and seen[j]!=i:
                buf[m]=j;m+=1;seen[j]=i
        c=parent_child[i]
        while c>=0:
            child=cols[c]
            for pos in range(2,child.size):   # child[0]=c, child[1]=i
                j=child[pos]
                if seen[j]!=i:
                    buf[m]=j;m+=1;seen[j]=i
            c=sibling[c]
        a=np.sort(buf[:m])
        cols[i]=a
        if m>1:
            u=a[1];sibling[i]=parent_child[u];parent_child[u]=i
    return cols

@njit
def _extract(n,ip,ix,lp,li,lv,di,perm,bp,bi,bv):
    """LDL' is the checked positive factor of the symmetrically permuted K.
    For j>=i, X_ji = (j==i)/d_i - sum_{k>i} X_jk L_ki.
    """
    cols=_closure(n,ip,ix)
    total=0
    ptr=np.empty(n+1,np.int64);ptr[0]=0
    for j in range(n):
        total+=len(cols[j]);ptr[j+1]=total
    entries=np.zeros(total)
    order=np.full(n,-1,np.int32);v=np.zeros(n)
    for i in range(n-1,-1,-1):
        a=cols[i]
        for j0 in range(1,len(a)):
            order[a[j0]]=j0
            v[a[j0]]=0.
        for k in range(lp[i]+1,lp[i+1]):v[li[k]]=lv[k]
        base=ptr[i]
        for l in range(1,len(a)):
            j=a[l]
            u=v[j];nb=cols[j];b=ptr[j]
            w=entries[b]*u
            # Scatter X[neighbours,neighbours] times current L column.
            for k in range(1,len(nb)):
                t=nb[k];h=order[t]
                if h>0:
                    x=entries[b+k]
                    w+=x*v[t]
                    entries[base+h]-=x*u
            entries[base+l]-=w
        acc=di[i]
        for j0 in range(1,len(a)):
            acc-=v[a[j0]]*entries[base+j0]
            order[a[j0]]=-1
        entries[base]=acc
    m=len(bp)-1
    rho=np.empty(m)
    for t in range(m):
        s=0.
        for k in range(bp[t],bp[t+1]):
            i=perm[bi[k]];vi=bv[k]
            if vi==0.:continue
            s+=vi*vi*entries[ptr[i]]
            for l in range(bp[t],k):
                if bv[l]==0.:continue
                j=perm[bi[l]]
                u=min(i,j);w=max(i,j)
                pos=np.searchsorted(cols[u],w)
                if pos>=len(cols[u]) or cols[u][pos]!=w:
                    raise ValueError('Missing endpoint dependence')
                s+=2.*vi*bv[l]*entries[ptr[u]+pos]
        rho[t]=s
    return rho,total

def coefficients(B,L,p,d):
    B=B.tocsr(copy=True);B.sum_duplicates();B.eliminate_zeros()
    perm=np.asarray(p,dtype=np.int32)
    # All nonzero terms of all individual bars, even where they cancel in K.
    c=B.copy();c.indices=perm[c.indices];c.data[:]=1.
    c.has_sorted_indices=False;c.sort_indices()
    a=(c.T@c).tocsc()
    b=L.copy();b.data[:]=1.
    pat=(a+b).tocsc()
    return _extract(len(d),pat.indptr,pat.indices,L.indptr,L.indices,L.data,1./d,perm,
                    B.indptr,B.indices,B.data)

class SelectedCatalog(SingleCatalog):
    """Build the same scalar and selected rows as ReciprocalCatalog (M only)."""
    def __init__(self,sy,Y,stations,width=32):
        check(JIT,'This optional method needs Numba')
        B,C,k,K,lu=sy;B=B.tocsr()
        self.n=len(k);self.S=output_index(stations,B.shape[1]).copy()
        self.N0=np.array(Y[1].T,order='C',copy=True)
        p=lu.perm_r.copy()
        L=lu.L.tocsc(copy=True);L.sort_indices()
        d=lu.U.diagonal()
        check(np.array_equal(p,lu.perm_c) and d.min()>0 and np.isfinite(d).all(),'Need a symmetric positive factor')
        check(np.array_equal(L.indices[L.indptr[:-1]],np.arange(len(d))) and np.all(L.data[L.indptr[:-1]]==1.),'Unit L expected')
        check(np.all(np.diff(L.indptr)>0) and np.isfinite(L.data).all(),'Invalid lower factor')
        er=lu.U-L.T.multiply(d[:,None])
        self.factor_error=np.max(np.abs(er.data),initial=0.)/np.max(d)
        check(self.factor_error<1.e-11,'Factor discrepancy. Use SingleCatalog instead.')
        rho,self.nnz_selected=coefficients(B,L,p,d)
        self.rho=k*rho
        self.nnz_L=L.nnz
        self.triangle=len(d)*(len(d)+1)//2
        check(width>=1,'width')
        z=np.empty((len(k),len(self.S)))
        for a in range(0,len(self.S),width):
            s=self.S[a:a+width];P=np.zeros((len(p),len(s)),order='F')
            P[s,np.arange(len(s))]=1.
            z[:,a:a+len(s)]=B@lu.solve(P)
        self.V=z
        check(np.isfinite(self.V).all() and self.rho.min()>=-1.e-9 and self.rho.max()<=1.+1.e-9,'Invalid compliance')

