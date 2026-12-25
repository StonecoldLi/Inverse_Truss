"""Optional single-case Z baseline diagnostic. No alarm, localization or routing authority."""
import numpy as np
from scipy.stats import chi2

VERSION = "S2-02/1.0.2"

def _names(value):
    # Prevent tuple comparison from invoking array-valued equality.
    return type(value) is tuple and all(type(name) is str and name for name in value)

def prepare(joint, sigma):
    """Trusted, validated S2-02 joint model and two nominal one-frame standard deviations in mm."""
    if not _names(joint['loads']):raise ValueError('LOADS')
    if not _names(joint['channels']):raise ValueError('CHANNELS')
    if (joint['method']!='joint' or joint['reference']!='shared' or
        joint['loads']!=('C06','W+X') or joint['version']!='S2-01/A0/1.0.0' or
        joint['projection']!='raw' or joint['noise']!='declared'):
        raise ValueError('JOINT_MODEL')
    s=np.asarray(sigma,dtype=float)
    p,r=divmod(joint['q'],2)
    if r or p<2 or s.shape!=(2,) or not np.isfinite(s).all() or (s<=0).any():
        raise ValueError('SCALE')
    if len(joint['channels'])!=2*p or len(set(joint['channels']))!=2*p:raise ValueError('CHANNELS')
    target=np.kron(np.eye(p)+np.ones((p,p))/p,np.diag(s*s))
    if not np.allclose(joint['L']@joint['L'].T,target,rtol=1e-12,atol=0.):
        raise ValueError('COVARIANCE')
    keys=('model_id','support','channels','loads','reference')
    binding={k:joint[k] for k in keys}
    df=2*(p-1)
    cut=float(chi2.ppf(.99,df))
    sd=s.copy()
    def assess(obs):
        """One centered, interleaved baseline Y0-mu. Invalid or missing input yields no flag."""
        def invalid(code):
            return dict(valid=False,flag=None,stat=None,df=df,cut=cut,error=code)
        if (type(obs) is not dict or any(type(k) is not str for k in obs)
                or set(obs)!=set(keys)|{'baseline','valid'}):
            return invalid('FIELDS')
        for k,v in binding.items():
            if k in ('channels','loads') and not _names(obs[k]):return invalid(k.upper())
            if type(obs[k])!=type(v) or obs[k]!=v:return invalid(k.upper())
        x,mask=obs['baseline'],obs['valid']
        if type(mask)!=np.ndarray or mask.shape!=(2*p,) or mask.dtype!=bool or not mask.all():
            return invalid('MISSING')
        if type(x)!=np.ndarray or x.shape!=(2*p,) or x.dtype!=np.float64 or not np.isfinite(x).all():
            return invalid('FRAME')
        with np.errstate(over='ignore',invalid='ignore'):
            t=x.reshape(p,2)/sd
            stat=float(np.square(t-t.mean(axis=0)).sum())
        if not np.isfinite(stat):return invalid('NUMERIC')
        return dict(valid=True,flag=stat>cut,stat=stat,df=df,cut=cut,error='')
    return assess
