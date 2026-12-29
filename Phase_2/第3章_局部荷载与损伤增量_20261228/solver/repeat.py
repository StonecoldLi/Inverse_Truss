"""Exact finite-element response operators for recurrent, fixed-geometry queries.
All displacements are free coordinates. Candidate numbers are 0-based inside this module.
No hidden load dictionary, identification, stiffness extrapolation or FE labels.
"""
from reanalysis import *
def output_index(S,n):
    s=np.asarray(S)
    check(s.ndim==1 and s.size and s.dtype.kind in 'iu' and 0<=s.min() and s.max()<n,'invalid requested free coordinate')
    return s
class Measurement:
    """Adjoint flexibility for a fixed linear selector of free displacement DOFs."""
    def __init__(self,x,lu,S):
        self.f=x['free'];self.n=x['xyz_m'].size
        self.S=S=output_index(S,len(self.f))
        P=np.zeros((len(self.f),len(S)))
        P[S,np.arange(len(S))]=1.
        self.W=batches(lu,P).T.copy()
        self.dmap=np.full(self.n,len(self.f),int)
        self.dmap[self.f]=np.arange(len(self.f))
        # A fixed component produces no displacement and may carry a reaction.
        self.full=np.zeros((self.n,len(S)))
        self.full[self.f]=self.W.T
    def dense(self,F):return F@self.full
    def point(self,node,xyz):
        """Node indices (one per query) and forces in N. Rows of output in m."""
        node=np.asarray(node);xyz=np.asarray(xyz,dtype=float)
        check(node.dtype.kind in 'iu' and node.ndim==1 and len(node) and 0<=node.min() and node.max()<self.n//3 and
              xyz.shape==(len(node),3) and np.isfinite(xyz).all(),'need valid 0-based node array and an N by 3 force array')
        return self._points(node,xyz)
    def _points(self,node,xyz):
        return np.einsum('bi,bip->bp',xyz,self.full.reshape(-1,3,len(self.S))[node])

def batchdata(idx,d,n):
    idx=np.asarray(idx);d=np.asarray(d,float)
    check(idx.ndim==2 and idx.size and idx.dtype.kind in 'iu' and idx.min()>=0 and idx.max()<n,'Invalid candidate index')
    check(idx.shape==d.shape and np.isfinite(d).all() and d.min()>=0 and d.max()<1.,'one fraction 0<=d<1 per member')
    if idx.shape[1]>1:check((np.diff(np.sort(idx,axis=1),axis=1)>0).all(),'A member can appear only once per state')
    return idx,d
def coordinates(S,q,idx,d):
    """Reduced block equation; fixed external loads only. Inputs prevalidated."""
    n,r=idx.shape
    if r==1:
        i=idx[:,0]
        return ((d[:,0]/(1.-S[i,i]*d[:,0]))[:,None]*q[i])[:,None,:]
    root=np.sqrt(d)
    R=np.eye(r)[None]-(S[idx[:,:,None],idx[:,None,:]]*root[:,:,None])*root[:,None,:]
    return root[:,:,None]*np.linalg.solve(R,root[:,:,None]*q[idx])
def contract(W,idx,coef):
    # W candidates by outputs, result states by loads by outputs
    if idx.shape[1]==1:return W[idx[:,0],None,:]*coef[:,0,:,None]
    return coef.swapaxes(1,2)@W[idx]
class Library:
    """Compact responses for a *fixed force matrix*, varying a few member stiffnesses.
    Only I, S, q, W plus the requested coordinate indices survive construction.
    For changes of bare weight use Influence.delta instead.
    """
    def __init__(self,x,sy,Y,I,stations=None,full=False):
        b,c,k,K,lu=sy
        I=ids_valid(I,len(k));self.I=I
        self.n=len(x['free'])
        self.station=None if stations is None else output_index(stations,self.n)
        root=np.sqrt(k[I])
        A=b[I].multiply(root[:,None]).tocsr()
        H=batches(lu,A.T.toarray())
        self.q=np.ascontiguousarray(Y[1][:,I].T/root[:,None])
        S=A@H
        check(np.max(abs(S-S.T))<1.e-8 and min(S.diagonal())>=-1.e-9 and max(S.diagonal())<=1.+1.e-9,'check leverage')
        self.S=.5*(S+S.T)
        self.full=full
        if full:
            check(stations is None,'full mode does not select stations')
            D=k[:,None]*(b@H)
            D[I,np.arange(len(I))]-=root
            self.W=np.ascontiguousarray(np.column_stack([H.T,D.T,(c.T@D).T]))
            self.cuts=(self.n,self.n+len(k))
        else:self.W=np.ascontiguousarray(H.T if self.station is None else H[self.station].T)
    def bytes(self):
        return sum(t.nbytes for t in [self.S,self.q,self.I,self.W,self.station] if t is not None)
    def _batch(self,idx,d):
        A=coordinates(self.S,self.q,idx,d)
        R=contract(self.W,idx,A)
        if self.full:
            u,m=self.cuts
            return [R[:,:,:u],R[:,:,u:m],R[:,:,m:]]
        return R
    def batch(self,idx,d):
        """idx are positions in self.I (not original member IDs). Check once per batch."""
        idx,d=batchdata(idx,d,len(self.I))
        if d.max()>1.-1.e-8:raise ValueError('Near removal. Reassemble.')
        return self._batch(idx,d)
    def for_members(self,I,d):
        positions={i:j for j,i in enumerate(self.I)}
        z=np.asarray(I)
        check(z.ndim==2 and z.dtype.kind in 'iu' and all(j in positions for j in z.ravel()),'Use known, 0-based structure member indices')
        return self.batch(np.array([[positions[j] for j in r] for r in z]),d)


class SingleCatalog:
    """Exact single-member influence columns for *all* rods and selected observations.
    O(m * nobs) storage. No m by m interaction matrix is allocated. Fixed forces only.
    """
    def __init__(self,sy,Y,stations=None,width=32):
        B,C,k,K,lu=sy
        self.n=len(k);self.S=None if stations is None else output_index(stations,B.shape[1])
        self.rho=np.empty(self.n);self.N0=Y[1].T.copy(order='C')
        self.V=np.empty((self.n,len(self.S) if self.S is not None else B.shape[1]))
        for i in range(0,self.n,width):
            j=slice(i,min(self.n,i+width));b=B[j]
            v=lu.solve(np.asfortranarray(b.T.toarray()))
            self.V[j]=v.T if self.S is None else v[self.S].T
            self.rho[j]=k[j]*(b@v).diagonal()
        check(np.isfinite(self.V).all() and self.rho.min()>=-1.e-9 and self.rho.max()<=1.+1.e-9,
              'Invalid compliance, check model')
    def bytes(self):
        return self.V.nbytes+self.N0.nbytes+self.rho.nbytes+(0 if self.S is None else self.S.nbytes)
    def _query(self,I,d,S=None):
        m=d/(1.-d*self.rho[I])
        q=(self.N0[I]*m[:,None])[:,:,None]
        if S is not None:v=self.V[I][:,S] if isinstance(I,slice) else self.V[I[:,None],S[None,:]]
        else:v=self.V[I]
        return v[:,None,:]*q
    def query(self,I,d,extract=None):
        I=np.asarray(I);d=np.asarray(d,float)
        check(I.ndim==1 and I.size and I.dtype.kind in 'iu' and I.min()>=0 and I.max()<self.n,'Use 0-based internal bar indices')
        check(d.shape==I.shape and np.isfinite(d).all() and d.min()>=0. and d.max()<=1.-1.e-8,'Invalid fractional drops')
        if extract is not None:
            check(self.S is None,'Optional selection applies only to the full displacement library')
            extract=output_index(extract,self.V.shape[1])
        return self._query(I,d,extract)

