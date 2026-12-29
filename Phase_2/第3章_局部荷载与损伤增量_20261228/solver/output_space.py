"""Goal-oriented bases for a fixed list of observed directions and candidate bars.
All directions are computed on the pristine structure. The default joint.py path
uses sparse solves. The optional projected version does not use their solutions."""
from joint_load import np,rows,unit_loads,JointResponse
from core import system,jread,ROOT
from bounded import prepare
from graph_filter import cycles
import scipy.linalg as la

def right(sy,I,S):
    b,c,k,K=sy[:4]
    return np.column_stack([unit_loads(K.shape[0],S),rows(b,k,I).T.toarray()])
def full_force(x,W):
    u=np.zeros((W.shape[1],x['xyz_m'].size))
    u[:,x['free']]=W.T
    return u
def projected(sy,W,trial):
    b,c,k,K=sy[:4]
    T=np.sqrt(k)[:,None]*(b@trial)
    sizes=np.linalg.norm(T,axis=0)
    mask=sizes>0.
    if not mask.any():raise ValueError('Trial space empty')
    V=trial[:,mask]/sizes[mask]
    _,s,rt=la.svd(T[:,mask]/sizes[mask],full_matrices=False)
    r=int((s>s[0]*max(T.shape)*np.finfo(s.dtype).eps).sum())
    Q=V@(rt[:r].T/s[:r])
    err=float(abs(Q.T@(K@Q)-np.eye(r)).max())
    if err>1.e-7:raise ValueError('Energy projection unstable')
    return Q@(Q.T@W),r,err
def correct(x,op,W,coeff,counts,initial=None):
    f=W if initial is None else W-op.K@initial
    F=full_force(x,f)
    for step,y in cycles(op,F,coeff,counts):
        yield step,(y[0].T if initial is None else initial+y[0].T)
def fit(x,I,S,background,weight=None,steps=2,arm='weights',check=True,net=None,cfg=None):
    if steps not in (1,2,4) or arm not in ('weights','standard','network','start','block'):
        raise ValueError('Unknown fit option')
    if cfg is None:cfg=jread(ROOT.parent/'results/bounded/bounded.json')
    sy=system(x)
    W=right(sy,I,S)
    initial=None;meta={}
    if arm in ('network','start'):
        from graphnet import predict
        initial=predict(net,x,full_force(x,W))[0].T
    if arm!='network':
        op,meta=prepare(x,cfg['cut'],check,sy)
        if arm=='block':initial=.5*(op.J@(op.JT@W))
        key='standard' if arm=='standard' else 'weights'
        Y=next(correct(x,op,W,cfg[key],(steps,),initial))[1]
    else:Y=initial
    WC,r,er=projected(sy,W,Y)
    return JointResponse(x,(*sy,None),I,S,background,weight,columns=WC),dict(**meta,basis_rank=r,energy_check=er)

