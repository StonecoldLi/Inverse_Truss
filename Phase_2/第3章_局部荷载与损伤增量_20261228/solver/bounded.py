"""Static low-band space plus learned polynomial and direct damage increments.
The energy statements are conditional exact-arithmetic results. Numerical tests
on a machine are reported as such. None of these routines estimates damage.
"""
from graph_filter import GraphFilter,cycles
from enrich import lowband,project_null,total_bounds,joint_check
from reanalysis import Influence,check,ids_valid,uplift,ErrorBound
from core import *
import scipy.linalg as la

def spectral_check(op,tau=.04):
    """Numerically verify the spectral assumption used in the energy estimate.
    A = J' (K - K C K) J is zero on span(J^{-1} Z); lift this nullspace by one.
    O(n^2) memory. Optional diagnostic, not part of normal graph prediction.
    """
    U=project_null(op)
    W=-(op.T).toarray(order='F')
    W.flat[::op.n+1]+=1.-tau
    if op.dim:
        W-=op.L@op.L.T
        W+=U@U.T
    W=.5*(W+W.T)
    try:
        R=la.cholesky(W,lower=True,overwrite_a=True)
        return float(min(R.diagonal()))
    except la.LinAlgError:
        return 0.
def prepare(x,tau=.04,verify=False,sy=None):
    base=GraphFilter(x,kind='none',sy=sy)
    graph,h=lowband(base,tau)
    h['lifted_min_chol']=spectral_check(graph,tau) if verify else None
    if not h['covered']:raise ValueError('Eigenmode search limit. Revert to sparse FE.')
    if verify and not h['lifted_min_chol']>0:raise ValueError('Spectral assumption failed. Use sparse FE.')
    return graph,h

class GraphInfluence(Influence):
    """Only the model and its nominal action on F, the dipoles and weight loads.
    No nominal FE response and no global solve are passed to this constructor.
    """
    def __init__(self,op,F,I,T,p):
        x=self.x=op.x
        self.f=x['free'];self.c=x['fixed'];self.F=F
        self.B,self.Bc,self.k,self.K=op.sy;self.lu=None
        self.I=I=ids_valid(I,len(self.k));self.s=np.sqrt(self.k[I])
        n=len(F);r=len(I)
        self.Y=[v[:n] for v in p]
        self.A=self.B[I].multiply(self.s[:,None]).tocsr()
        self.H=p[0][n:n+r].T
        S=self.A@self.H
        check(abs(S-S.T).max()<1e-7,'Check symmetry of graph response')
        self.S=.5*(S+S.T)
        self.T=T;self.V=self.W=None
        if T is not None:
            self.V=p[0][n+r:].T;self.W=self.A@self.V
        self.q=self.Y[1][:,I].T/self.s[:,None]
        self.pos={int(i):j for j,i in enumerate(I)}
    def delta(self,I,d,g=None,mode='exact'):
        # Reject loss of definiteness. Method inherited from Influence.
        ix,d,g=self.parameters(I,d,g)
        s=np.sqrt(d);spec=np.linalg.eigvalsh((s[:,None]*self.S[np.ix_(ix,ix)])*s[None,:])
        check(max(spec)<1.-1.e-8,'Unreliable updated compliance; use FE reassembly')
        return super().delta(I,d,g,mode)
    def increment_energy_cap(self,du,d,eps):
        """K-norm cap, not a relative bound for tiny channels. Requires spectral assumption."""
        def energy(v):return norm(np.sqrt(self.k)[:,None]*(self.B@v.T),axis=0)
        cap=eps/(1.-eps)
        return cap*(energy(du)+max(d)*energy(self.Y[0]))/(1.-max(d))
def graph_states(op,F,I,weights,counts=(1,2,4),weight=None):
    x=op.x;I=ids_valid(I,len(op.k))
    T=None if weight is None else uplift(x,I,*weight)
    forces=np.zeros((len(I),x['xyz_m'].size))
    forces[:,op.f]=np.sqrt(op.k[I])[:,None]*op.B[I].toarray()
    inp=np.vstack([F,forces]+([] if T is None else [T.T]))
    for i,p in cycles(op,inp,weights,counts):
        yield i,GraphInfluence(op,F,I,T,p)
def conditional(Delta,bounds):
    """For nonzero predicted lower norm, provide conservative relative caps."""
    ratios=[]
    for p,b in zip(Delta,bounds):
        den=norm(p,axis=1)-b
        ratios.append(np.divide(b,den,out=np.full(len(b),np.inf),where=den>0))
    return ratios

