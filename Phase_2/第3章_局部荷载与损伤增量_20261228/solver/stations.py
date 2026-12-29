"""One specified member, fixed vertical load. Predictions in SI, no identification.
The word bound refers to the stated spectral and exact arithmetic assumptions.
'verified' in the spectral check indicates a numerical Cholesky test only.
"""
import numpy as np
from numpy.linalg import norm
from model_io import require
from graph_filter import cycles

def top(x):
    """Indices into the vectors of free components and corresponding node indices."""
    nodes=np.unique(x['connectivity'][x['member_role']=='upper_chord'])
    full=np.full(x['xyz_m'].size,-1,dtype=int)
    full[x['free']]=np.arange(len(x['free']))
    i=full[3*nodes+2];ok=(i>=0)
    require(np.any(ok),'No upper_chord end with a free vertical degree of freedom')
    return i[ok],nodes[ok]

def mkrows(op):
    """Row norms of Z and X=(I-ZZ'K)J. Avoid an n by n temporary."""
    Z=op.Z;L=op.L;J=op.J
    p=norm(Z,axis=1);q=np.empty(op.n)
    for i in range(0,len(p),96):
        sl=slice(i,i+96)
        q[sl]=norm(J[sl].toarray()-Z[sl]@L.T,axis=1)
    return p,q

def dipoles(B,k,ids):
    return B[ids].multiply(np.sqrt(k[ids])[:,None]).tocsr()

def cap(op,rows,V,A,pos,obs,tau):
    """V = approximate columns K^-1 A^T. Output per-column absolute bounds.
    e=Z Z' r + X (X' K X)^+ X' r, with orthogonal terms in energy.
    rho=a'K^-1 a lies in [0,1], hence |a'e| <= ||e||_K.
    """
    require(tau>0,'positive spectral floor required')
    res=A.T.toarray()-op.K@V
    z=op.setup(res)[1]
    y=norm(op.Z.T@res,axis=0)
    w=norm(z,axis=0)
    zr,xr=rows
    def one(s):return zr[s].max()*y+xr[s].max()*w/tau
    return (one(pos),one(obs),np.sqrt(y*y+w*w/tau))

def columns(op,cfg,rows,ids,pos,obs,steps=(1,2,4)):
    require(op.x is not None,'Prepare structure first')
    require(op.dim>=0,'Basis not available')
    A=dipoles(op.B,op.k,ids)
    work=np.zeros((len(ids),op.x['xyz_m'].size))
    work[:,op.f]=A.toarray()
    for s,P in cycles(op,work,cfg['weights'],steps):
        V=P[0].T
        rho=(A@V).diagonal()
        b=cap(op,rows,V,A,pos,obs,cfg['cut'])
        yield s,V[pos].T,V[obs].T,rho,b

def pick(P,bp,ratio=.99):
    """Largest vertical influence. Certify unique location or a fraction of max."""
    a=abs(P);j=a.argmax(axis=1);i=np.arange(len(j))
    y=a[i,j]
    other=a.copy();other[i,j]=-np.inf
    high=other.max(axis=1)+bp
    low=y-bp
    unique=(low>0)&(low>high)
    near=(low>0)&(low>=ratio*high)
    return j,unique,near

def value(P,Z,rho,index,d,force=1000.):
    """One location per member or uniform when index=None. Returns rows in m."""
    q=P[np.arange(len(P)),index] if index is not None else P.mean(axis=1)
    return (-force*d*q/(1.-d*np.clip(rho,0.,1.)))[:,None]*Z

def uniform_cap(P,Z,bd,d,force=1000.):
    """Worst component bound, includes all point positions and vertical mixtures
    with sum of absolute forces no larger than force. No solver reference input.
    """
    bp,bz,br=bd
    p=abs(P).max(axis=1);z=abs(Z).max(axis=1)
    h=d/(1.-d)
    return force*h*(bz*p+(z+bz)*bp+h*br*z*p)

