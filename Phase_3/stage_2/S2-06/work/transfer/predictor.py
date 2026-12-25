"""Single-case-equivalent matched-prior decision. No truth, scores, case keys or random numbers."""
import numpy as np
from infer import predict

def estimate(reading,template,nominal,rho,role,sd,projection):
    # Each load has its own nuisance multiplier. All components have the same noise here.
    x=reading/(np.sqrt(2)*sd)
    t=template/(np.sqrt(2)*sd)
    if projection:
        unit=nominal/np.linalg.norm(nominal,axis=0)
        t=t-np.einsum('ijk,jk->ik',t,unit)[:,None,:]*unit[None,:,:]
        x=x-np.einsum('ijk,jk->ik',x,unit)[:,None,:]*unit[None,:,:]
    M=t.reshape(len(t),-1)
    return predict(x.reshape(len(x),-1)@M.T,np.einsum('ij,ij->i',M,M),rho,role)
