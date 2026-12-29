"""Fixed output directions and prescribed member subset; variable nodes, forces, combinations and reductions.

Array entry points use free DOF indices, internal node and bar positions (0-based).
User-facing joint.py performs the mapping and external numbering checks.
No inference of positions or loads, no approximation in the standard FE constructor.
"""
from reanalysis import np,check,ids_valid,batches,uplift
from repeat import batchdata,output_index

def rows(B,k,I):
    return B[I].multiply(np.sqrt(k[I])[:,None]).tocsr()
def unit_loads(n,S):
    W=np.zeros((n,len(S)),order='F');W[S,np.arange(len(S))]=1.
    return W

def condensed(G,H,V,L,idx,d,gravity=None,jacobian=False):
    """G=A H_f. H contains observation rows of H_f, V=[Z,H_f]^T f.
    L_i=[Z,H_f]^T T_i is the unit bare-weight adjustment.
    Produces pristine values, signed changes and altered totals, in metres.
    """
    b,r=idx.shape;m=H.shape[0]
    u=V[:,:m];q=V[:,m:]
    h=None
    if gravity is not None:
        h=np.einsum('bi,bij->bj',d*gravity[:,None],L[idx])
        q=q+h[:,m:]
    q=np.take_along_axis(q,idx,axis=1)
    if r==1:
        k=idx[:,0];coef=(d[:,0]/(1.-G[k,k]*d[:,0]))*q[:,0]
        du=coef[:,None]*H.T[k]
    else:
        root=np.sqrt(d)
        M=np.eye(r)[None]-(G[idx[:,:,None],idx[:,None,:]]*root[:,:,None])*root[:,None,:]
        coef=root*np.linalg.solve(M,(root*q)[:,:,None])[:,:,0]
        du=np.einsum('bi,bij->bj',coef,H.T[idx])
    if h is not None:du+=h[:,:m]
    if not jacobian:return u,du,u+du
    # Derivative w.r.t. all candidate reduction fractions, including zeros.
    # (I-DG) a = D(q0 + gamma Hf^T T d). Positions of the applied forces are held fixed.
    p=G.shape[0];eye=np.eye(p)[None,:,:];full=np.zeros((b,p));row=np.arange(b)[:,None]
    full[row,idx]=d
    ac=np.zeros((b,p));ac[row,idx]=coef.reshape(b,r)
    g=V[:,m:]+ac@G.T
    if gravity is not None:g+=h[:,m:]
    A=eye-full[:,:,None]*G[None]
    right=eye*g[:,:,None]
    if gravity is not None:
        right+=(full*gravity[:,None])[:,:,None]*L[:,m:].T[None]
    jac=H@np.linalg.solve(A,right)
    if gravity is not None:jac+=gravity[:,None,None]*L[:,:m].T[None]
    return u,du,u+du,jac

class JointResponse:
    """Output response rows for all nodes. No per-load FE solve after construction."""
    def __init__(self,x,sy,I,S,background=None,weight=None,*,columns=None):
        B,C,k,K,lu=sy
        self.f=x['free'];self.I=I=ids_valid(I,len(k));self.n=B.shape[1]
        self.S=S=output_index(S,self.n)
        check(len(S)==len(set(S)),'Repeated observed coordinate')
        A=rows(B,k,I)
        if columns is None:
            T=np.column_stack((unit_loads(self.n,S),A.T.toarray()))
            columns=batches(lu,T)
        WC=np.asarray(columns,float)
        check(WC.shape==(self.n,len(S)+len(I)) and np.isfinite(WC).all(),'Invalid transfer columns')
        Y=WC[:,len(S):]
        G=A@Y
        check(np.max(abs(G-G.T))<1.e-7,'Check reciprocity before using this basis')
        self.G=(G+G.T)*.5
        e=np.linalg.eigvalsh(self.G)
        check(e.min()>=-1.e-8 and e.max()<=1.+1.e-8,'Candidate transfer outside energy bounds')
        self.max_g=max(1.,float(e.max()))
        self.H=np.ascontiguousarray(Y[S])
        ncoord=x['xyz_m'].size
        U=np.zeros((ncoord,WC.shape[1]));U[self.f]=WC
        self.map=U.reshape(-1,3,U.shape[1])
        self.L=uplift(x,I,*weight).T@U if weight is not None else None
        self.bg=None
        if background is not None:
            F=np.asarray(background,float)
            check(F.ndim==2 and len(F)>0 and F.shape[1]==ncoord and np.isfinite(F).all(),'Shape of background')
            self.bg=F@U
    def bytes(self):
        return sum(row.nbytes for row in (self.G,self.H,self.map,self.L,self.bg,self.S,self.I) if row is not None)
    def _solve(self,nodes,forces,idx,d,c=None,gravity=None,jacobian=False):
        V=np.einsum('brj,brjk->bk',forces,self.map[nodes])
        if c is not None:V+=c@self.bg
        return condensed(self.G,self.H,V,self.L,idx,d,gravity,jacobian)
    def batch(self,nodes,forces,idx,d,c=None,gravity=None,jacobian=False):
        """nodes B x P, forces B x P x 3, idx/d B x rank, c B x n_background.
        idx are positions within the chosen I. gravity is the bare-weight load coefficient per query.
        """
        idx,d=batchdata(idx,d,len(self.I));b=len(idx)
        check(self.max_g*d.max()<1.-1.e-8,'Too close to loss of a member. Reassemble.')
        nodes=np.asarray(nodes);forces=np.asarray(forces,float)
        check(nodes.ndim==2 and len(nodes)==b and nodes.dtype.kind in 'iu' and np.all((nodes>=0)&(nodes<len(self.map))),
              'Invalid batch of internal node positions')
        check(forces.shape==(*nodes.shape,3) and np.isfinite(forces).all(),'Expect vectors in newtons')
        if c is not None:
            c=np.asarray(c,float)
            check(self.bg is not None and c.shape==(b,len(self.bg)) and np.isfinite(c).all(),'Background coefficients')
        if gravity is not None:
            gravity=np.asarray(gravity,float)
            check(self.L is not None and gravity.shape==(b,) and np.isfinite(gravity).all(),'Bare-weight coefficient')
        ans=self._solve(nodes,forces,idx,d,c,gravity,jacobian)
        check(all(np.isfinite(y).all() for y in ans),'Review extreme values')
        return ans

