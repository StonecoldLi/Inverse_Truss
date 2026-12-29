"""Load-independent complementary spaces and conservative response checks."""
from graph_filter import GraphFilter
from core import *
import scipy.linalg as la
def project_null(op):
    if not hasattr(op,'null'):
        if op.dim:
            v=sp.linalg.spsolve_triangular(op.J,op.Z,lower=True)
            op.null=np.linalg.qr(v,mode='reduced')[0]
        else:op.null=np.empty((op.n,0))
    return op.null
def low(op,r,seed=202628):
    """Smallest complementary eigenpairs. No mass matrix or structural dynamics."""
    U=project_null(op)
    def apply(Y):
        new=Y.reshape(op.n,-1)
        v=op.op(new)+2.*U@(U.T@new)
        return v.reshape(Y.shape)
    L=sp.linalg.LinearOperator((op.n,op.n),matvec=apply,matmat=apply,dtype=float)
    if not 0<r<op.n-op.dim:raise ValueError('invalid complement rank')
    v=np.random.default_rng(seed).normal(size=op.n)
    a,Q=sp.linalg.eigsh(L,k=r,which='SA',v0=v,tol=5.e-10,ncv=min(op.n,max(40,2*r+12)))
    err=max(norm(apply(Q)-Q*a,axis=0))
    if err>2.e-8 or a[0]<=0. or max(a)>=1.9999:raise ValueError('Verify eigenvectors')
    return a,Q,err

def probes(op,r,seed=3118):
    rng=np.random.default_rng(seed)
    F=np.zeros((r,op.x['xyz_m'].size))
    F[:,op.f]=rng.choice([-1.,1.],(r,op.n))*(1000./np.sqrt(op.n))
    return F
def initial(op,F,net=None):
    if net is None:return op.JT@F[:,op.f].T
    from graphnet import predict
    u=predict(net,op.x,F)[0].T
    return sp.linalg.spsolve_triangular(op.J,u,lower=True)
def smooth(op,V,nsteps,cut=.1):
    U=project_null(op)
    X=V-U@(U.T@V)
    def action(Z):
        return ((2.+cut)*Z-2*op.op(Z))/(2.-cut)
    if nsteps>0:
        older,X=X,action(X)
        for _ in range(1,nsteps):
            older,X=X,2*action(X)-older
    return X-U@(U.T@X)
def enrich(op,q,threshold=1e-10):
    # Scale the trial columns to balanced energies before refactoring.
    y=op.finish(q)
    if op.dim:y=op.P(y)
    L,s,R=la.svd(y,full_matrices=False,check_finite=True)
    if not s[0]>0:raise ValueError('Empty space')
    add=L[:,s>s[0]*threshold]
    c=add/np.sqrt(np.sum(add*(op.K@add),axis=0))
    return GraphFilter(op.x,sy=op.sy,V=np.column_stack((op.Z,c)))

def modal(x,r=None,base=False):
    op=GraphFilter(x,kind='Aug' if base else 'none')
    if r is None:r=min(op.n-2,54+int(np.ceil(op.n/64)))
    a,q,err=low(op,r)
    return enrich(op,q),a,err
def joint_check(Y,bounds):
    """Sufficient condition for both relative and R² criteria, separate per force row."""
    checks=[]
    for v,b,eps in zip(Y,bounds,FLOOR):
        size=norm(v,axis=1);spread=norm(v-v.mean(axis=1,keepdims=True),axis=1)
        checks.append((b<=.02*(size-b)) & (b<=.1*(spread-b)) & (size-b>eps) & (spread-b>eps))
    return np.vstack(checks).T
def total_bounds(x,sy,F,pred,mu):
    """Conditional on positive mu I <= K. Arbitrary estimates of all outputs."""
    b,c,k,K=sy[:4]
    u,n,r=pred
    actual=(b@u.T).T*k
    res=norm(F[:,x['free']]-(b.T@actual.T).T,axis=1)
    ub=res/mu
    nb=np.sqrt(k.max()/mu)*res+norm(n-actual,axis=1)
    nc=np.sqrt(abs(c).sum(axis=0).max()*abs(c).sum(axis=1).max())
    rb=nc*nb+norm(r+F[:,x['fixed']]-(c.T@n.T).T,axis=1)
    return ub,nb,rb


def lowband(op,cut=.04,maxfraction=.25):
    """Augment with all *computed* nonzero eigenpairs below a fixed cut.
    Matrix-free Lanczos (no shift-invert). Return a coverage diagnostic.
    """
    n=op.n
    maxk=min(n-op.dim-2,max(2,int(maxfraction*n)))
    if maxk<1:raise ValueError('Complement too small')
    ask=min(maxk,max(5,int(np.ceil(n/32))))
    while True:
        val,Q,err=low(op,ask)
        covered=val[-1]>=cut
        if covered or ask==maxk:break
        ask=min(maxk,int(np.ceil(ask*1.6)))
    count=int(np.sum(val<cut))
    aux=enrich(op,Q[:,:count]) if count else op
    return aux,dict(requested=ask,included=count,covered=int(covered),min_lam=val[0],
              next_lam=(val[count] if covered else np.nan),max_res=err,rank=aux.dim)


def probebasis(x,sy=None,seed=3118,net=None,nsteps=32):
    """Aug plus ceil(nf/64) smoothed nodal probe directions. No query dependence."""
    op=GraphFilter(x,sy=sy)
    return extend_base(op,seed,net,nsteps)
def extend_base(op,seed=3118,net=None,nsteps=32):
    p=probes(op,int(np.ceil(op.n/64)),seed)
    q=smooth(op,initial(op,p,net),nsteps)
    return enrich(op,q)

