"""Audit energy orthogonalization. Preserve a failed first pass and the rank.
No target field, no new trial direction, no solution of the structural equations."""
from output_space import np,la
def checked_projection(sy,W,trial):
    b,c,k,K=sy[:4]
    T=np.sqrt(k)[:,None]*(b@trial)
    sizes=np.linalg.norm(T,axis=0)
    mask=sizes>0.
    if not mask.any():raise ValueError('Empty trial space')
    V=trial[:,mask]/sizes[mask]
    _,s,rt=la.svd(T[:,mask]/sizes[mask],full_matrices=False)
    r=int((s>s[0]*max(T.shape)*np.finfo(s.dtype).eps).sum())
    Q=V@(rt[:r].T/s[:r])
    gram=Q.T@(K@Q)
    original=float(abs(gram-np.eye(r)).max())
    if not np.isfinite(original):raise ValueError('Nonfinite projected Gram matrix')
    retry=original>1.e-7
    if retry:
        L=la.cholesky((gram+gram.T)/2,lower=True)
        Q=la.solve_triangular(L,Q.T,lower=True).T
    err=float(abs(Q.T@(K@Q)-np.eye(r)).max())
    if not np.isfinite(err) or err>1.e-7:raise ValueError('Unresolved energy projection')
    return Q@(Q.T@W),dict(rank=r,original=original,retry=int(retry),second=err,
                           singular_ratio=float(s[r-1]/s[0]),nonzero=int(mask.sum()))

