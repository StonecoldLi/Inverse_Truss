"""Known-state derivative of the equilibrium equations with residual refinement."""
from refine import dec,mat,mul,localcontext
import numpy as np
def refined_gradient(correction,I,d,g,delta):
    """Refine the analytical first derivative, not the state parameters.
    Reuse the same Influence instance and its high-accuracy incremental forces.
    I is the internal ordering of changed members. Return SI derivative per unit d.
    """
    ic=correction.ic
    ix,d,g=ic.parameters(I,d,g);ids=np.asarray(I,dtype=int)
    du=ic.jacobian(ids,d,g)[0]
    t=np.sqrt(d);S=ic.S[np.ix_(ix,ix)]
    L=np.linalg.cholesky(np.eye(len(I))-(t[:,None]*S)*t[None,:])
    W=np.linalg.solve(L,(ic.H[:,ix]*t).T)
    with localcontext() as ctx:
        ctx.prec=correction.digits
        k=correction.k.copy();v=np.array([1-dec(s) for s in d],dtype=object);k[ids]*=v
        # Current k_i b_i' u' = N_i'/(1-d_i) for an affected nominal member.
        local=(correction.n0[:,ids]+mat(delta[1][:,ids]))/v
        ans=[]
        for n,j in enumerate(ids):
            df=np.outer(g,ic.T[:,ix[n]]) if g.any() else np.zeros_like(ic.F)
            f,c=mat(df[:,ic.f]),mat(df[:,ic.c])
            u=mat(du[n])
            for it in range(correction.steps+1):
                dn=mul(correction.B,u)*k
                dn[:,j]-=local[:,n]
                r=(f-mul(correction.Bt,dn)).astype(float).T
                if it<correction.steps:u+=mat((ic.lu.solve(r)+W.T@(W@r)).T)
            dr=mul(correction.Ct,dn)-c
            ans.append([q.astype(float) for q in [u,dn,dr]])
        return [np.stack(a) for a in zip(*ans)]

