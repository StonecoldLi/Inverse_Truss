"""Load-independent smoothed geometric bases and 54-coordinate Galerkin prediction."""
from core import *
def shapes(x):
    xyz=x['xyz_m'];span=np.ptp(xyz,axis=0);n=len(xyz)
    edge=x['connectivity']
    top=np.zeros(n);top[np.unique(edge[x['member_role']=='upper_chord'])]=1
    if min(span[:2])<=1e-12 or len(x['free'])<54 or not top.any() or top.all():
        raise ValueError('V4 requires two identified grid layers, XY extent and >=54 free DOFs')
    a,b=((2*xyz[:,:2]-xyz[:,:2].max(0)-xyz[:,:2].min(0))/span[:2]).T
    h=2*top-1
    corner=np.exp(-4*((abs(a)-1)**2+(abs(b)-1)**2))
    phi=np.column_stack((np.ones(n),a,b,a*b,a*a,b*b,a*a*b,a*b*b,a*a*b*b,
                  h,h*a,h*b,h*a*b,h*a*a,h*b*b,corner,corner*a,corner*b))
    def lift(mat):return np.kron(mat,np.eye(3))[x['free']]
    # Fixed shape weights on the upper perimeter. No actual loads or labels enter.
    w=np.where(np.isclose(abs(a),1),.5,1)*np.where(np.isclose(abs(b),1),.5,1)
    return lift(phi),lift(phi*w[:,None])
def block_inverse(x,k):
    p=x['xyz_m'];i,j=x['connectivity'].T
    e=(p[j]-p[i])/x['length_m'][:,None]
    blocks=np.zeros((len(p),3,3))
    for end in (i,j):np.add.at(blocks,end,k[:,None,None]*e[:,:,None]*e[:,None,:])
    mask=np.zeros(p.size);mask[x['free']]=1;mask=mask.reshape(-1,3)
    return np.linalg.inv(blocks*mask[:,:,None]*mask[:,None,:]+np.eye(3)[None]*(1-mask[:,:,None]))
def stepper(x,k):
    D=block_inverse(x,k);f=x['free'];p=x['xyz_m']
    def apply(R):
        A=np.zeros((p.size,R.shape[1]));A[f]=R
        return (D@A.reshape(len(p),3,-1)).reshape(A.shape)[f]
    return apply
def geometric(x,k,K):
    V,phi=shapes(x)
    D=stepper(x,k)
    for _ in range(4):
        V=V-(2/3)*D(K@V)
    q,r=np.linalg.qr(V,mode='reduced')
    if min(abs(r.diagonal()))<1e-11*norm(r):raise ValueError('rank deficient template V4')
    return q,phi,D
def ritz(x,F,V,bf,bc,k,K,diagnostics=None):
    Q,L=np.linalg.qr(V,mode='reduced')
    if min(abs(L.diagonal()))<1e-12*norm(L):raise ValueError('rank deficient corrected basis')
    H=Q.T@(K@Q);P=Q.T@F[:,x['free']].T
    U=Q@np.linalg.solve(H,P)
    if diagnostics is not None:
        diagnostics.update(rank=int(np.linalg.matrix_rank(V)),condition=np.linalg.cond(H),basis_kappa=np.linalg.cond(V),
            projected_residual=relative(Q.T@(K@U),P))
    return from_u(x,F,U.T,bf,bc,k)
def increments(V,phi,D,K,steps=(12,32),omega=1.55,beta=.8):
    # M = Db^{-1} - Db^{-1}Phi (Phi^T Db^{-1}Phi)^{-1}Phi^T Db^{-1}.
    # Corrections preserve the selected force moments Phi^T V. No high-dimensional inverse is taken.
    Y=D(phi)
    inv=np.linalg.solve(phi.T@Y,Y.T).T
    now=V;past=V;items=[]
    for j in range(1,max(steps)+1):
        R=D(K@now);R-=inv@(phi.T@R)
        new=now-omega*R+beta*(now-past)
        if j in steps:items.append(new-V)
        now,past=new,now
    return items
