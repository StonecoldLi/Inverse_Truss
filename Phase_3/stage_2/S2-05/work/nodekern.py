"""Single-record four-state kernel and the matching Gaussian calibration statistic."""
import numpy as np
TOL=1.e-9
def make(model,layout):
    ii=model[layout]
    scale=np.repeat(np.sqrt(2.)*model['sigma'],len(ii))
    A=(model['D'][:,:,:,None]*model['T'][ii].T[:,None,None,:]).reshape(336*17,-1)/scale
    assert np.isfinite(A).all()
    return A,-.5*np.sum(A*A,axis=1),scale
def values(raw,matrix):
    A,b,sd=matrix
    return ((raw.reshape(len(raw),-1)/sd)@A.T+b).reshape(len(raw),336,17)
def order3(s):
    order=np.argsort(-s,kind='stable')
    n=0;edge=[]
    while n<3:
        j=n+1
        while j<len(s) and s[order[n]]-s[order[j]]<=TOL:j+=1
        if j>3:
            edge=(order[n:j]+1).tolist()
            break
        n=j
    return (order[:n]+1).tolist(),edge
def decide_scores(ll,cut):
    s=ll.max(1);ids,edge=order3(s);idx=np.asarray(ids,dtype=int)-1
    return dict(top=ids,edge=edge,scores=s[idx].tolist(),ll=ll[idx].tolist(),valid=True,
        best=float(s.max()),alarm=bool(s.max()>max(0.,cut)),fine=ids[0] if ids and (len(ids)==1 or s[idx[0]]-s[idx[1]]>TOL) else 0)
def record(frames,mask,matrix,cut):
    if (frames.shape!=(2,2,len(matrix[2])//2) or mask.shape!=frames.shape or mask.dtype!=bool
        or not mask.all() or not np.isfinite(frames).all()):
        return dict(top=[],edge=[],scores=[],ll=[],valid=False,best=None,alarm=False,fine=0)
    return decide_scores(values((frames[1]-frames[0])[None],matrix)[0],cut)
