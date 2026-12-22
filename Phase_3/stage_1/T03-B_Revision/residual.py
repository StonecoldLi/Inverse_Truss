"""Shared nonlinear correction to a log likelihood ratio. No graph, label or row ID features."""
import numpy as np
from scipy.special import logsumexp
def initial(seed):
    rng=np.random.default_rng(seed)
    return np.r_[rng.normal(0.,1./np.sqrt(8.),(8,8)).ravel(),np.zeros(8)]
def logits(w,v):
    f,base=v
    return base+np.tanh(f@w[:64].reshape(8,8))@w[64:]
def forward(w,v,label,gradient=False):
    f,base=v;m=len(f)
    h=np.tanh(f@w[:64].reshape(8,8))
    z=base+h@w[64:]-np.log(m)
    normal=np.logaddexp(0.,logsumexp(z))
    ell=normal-(z[label] if label>=0 else 0.)
    if not gradient:return ell
    p=np.exp(z-normal)
    if label>=0:p[label]-=1
    g=(f.T@((1-h*h)*(p[:,None]*w[None,64:]))).ravel()
    return ell,np.r_[g,h.T@p]
def block_loss(w,v):
    f,base,truth=v
    z=base+(np.tanh(f@w[:64].reshape(8,8))@w[64:])-np.log(base.shape[1])
    val=np.logaddexp(0.,logsumexp(z,axis=1))
    pos=np.flatnonzero(truth>=0)
    val[pos]-=z[pos,truth[pos]]
    return float(np.mean(val))
def step(w,G,first,second,index,lr,ridge,cap):
    G=G+ridge*w
    norm=np.linalg.norm(G)
    if norm>cap:G*=cap/norm
    first[:]=0.9*first+.1*G;second[:]=.999*second+.001*G*G
    w-=lr*(first/(1-.9**index))/(np.sqrt(second/(1-.999**index))+1e-8)
    return float(norm)
