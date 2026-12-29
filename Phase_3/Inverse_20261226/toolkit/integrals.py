"""S3-02 1.1 coefficient likelihoods, scalar prior conditional on member, no I/O.
All arguments are parallel one-dimensional arrays. b=t@y, s=||t||.
A: d on two points. B: uniform c. C: uniform d, including its Jacobian.
"""
from functools import lru_cache
import numpy as np
from scipy.special import erf, erfcx, roots_legendre

D0, D1 = .10, .25
DROPS = (8., 24., 48.)
R2 = np.sqrt(2.)


@lru_cache(maxsize=8)
def _nodes(order):
    if type(order) is not int or not 8 <= order <= 128:
        raise ValueError('integer Gauss-Legendre order 8..128 required')
    x, w = roots_legendre(order)
    return .5*(x+1.), .5*w


def _B(s, h, l, r, width):
    """Integral relative to the mode. Avoid subtraction of near-unit CDFs."""
    value = np.empty_like(s)
    u = s*width
    flat = (u < 1.e-3) & (h*width < 1.)
    if np.any(flat):
        # Short, gently sloping interval. Includes s=h=0.
        x, w = _nodes(16)
        v = x[None, :] * width[flat, None] - l[flat, None]
        value[flat] = np.sum(np.exp(-h[flat, None]*np.abs(v)
                                     -.5*(s[flat, None]*v)**2)*w, axis=1)
    central = (h==0.) & ~flat
    if np.any(central):
        a = s[central]/R2
        value[central] = (np.sqrt(np.pi/2.)/u[central]
                          * (erf(a*l[central])+erf(a*r[central])))
    # At subnormal curvature the quadratic term is below binary64 resolution.
    # Integrate the linear exponent analytically to avoid erfcx(inf) / tiny.
    linear = (s < np.sqrt(np.finfo(float).tiny)) & ~flat
    if np.any(linear):
        q = h[linear]*width[linear]
        value[linear] = -np.expm1(-q)/q
    edge = ~central & ~flat & ~linear
    if np.any(edge):
        # Boundary mode. Scaled Mills ratios factor out the endpoint peak.
        x, t, g = s[edge], u[edge], h[edge]
        v = g/x/R2
        q = width[edge]*g+.5*t*t
        value[edge] = (np.sqrt(np.pi/2.)/t
                       * (erfcx(v)-np.exp(-q)*erfcx(v+t/R2)))
    return value


def _C(s, h, center, left, right, rho, order, moments):
    x, w = _nodes(order)
    out = np.zeros((3 if moments else 1, len(s)), dtype=np.float64)
    # At distance v from the constrained peak the exponent has dropped
    # h*v + (s*v)^2/2. Keep the Jacobian for uniform d under c=d/(1-rho*d).
    for sign, extent in ((-1.,left),(1.,right)):
        start = np.zeros_like(s)
        for drop in DROPS:
            j = np.flatnonzero(start < extent)
            if not len(j):
                break
            den = h[j]+np.hypot(h[j],np.sqrt(2.*drop)*s[j])
            end = np.minimum(extent[j],np.divide(2.*drop,den,
                              out=np.full_like(den,np.inf),where=den>np.finfo(float).tiny*128.))
            width = end-start[j]
            v = start[j,None]+width[:,None]*x
            c = center[j,None]+sign*v
            inv = 1./(1.+rho[j,None]*c)
            mass = np.exp(-h[j,None]*v-.5*(s[j,None]*v)**2)*inv**2*w
            part = width/(D1-D0)
            out[0,j] += part*np.sum(mass,axis=1)
            if moments:
                d = c*inv
                mass *= d
                out[1,j] += part*np.sum(mass,axis=1)
                out[2,j] += part*np.sum(mass*d,axis=1)
            start[j] = end
    if not moments:
        return out[0], None, None
    return out[0], out[1]/out[0], out[2]/out[0]


def bounded_mode(s, b, lo, hi, a):
    """Common clipped c for integration and fitting. s==0 is checked separately."""
    with np.errstate(over='ignore', under='ignore'):
        # Ordinary ratios retain the original arithmetic. If s*s rounds to zero,
        # the sign of b determines the end. For subnormal a avoid rounding a
        # before the quotient, particularly around the two endpoint transitions.
        c = np.divide(b, a, out=np.where(b>0., hi, lo), where=a>0.)
        small = (s>0.) & (a < np.finfo(float).tiny)
        if np.any(small):
            c[small] = (b[small]/s[small])/s[small]
    return np.clip(c,lo,hi)


def evidence(method, s, b, rho, order=24, *, return_moments=True):
    """Return log prior-averaged likelihood ratio, E[d|i,y] and E[d²|i,y].
    C with return_moments=False returns (logz, None, None).
    Neither the rod prior nor any normalization over rods is included.
    A and B return None for both conditional moments. Point estimation is
    external and must be common to all methods, not the conditional mean.
    """
    s,b,rho = (np.asarray(z,dtype=np.float64) for z in (s,b,rho))
    if not (method in ('A','B','C') and s.ndim==1 and s.shape==b.shape==rho.shape
            and np.all(np.isfinite(s)) and np.all(np.isfinite(b))
            and np.all(np.isfinite(rho)) and np.all(s>=0.)
            and np.all((rho>=-1.e-10)&(rho<=1.+1.e-10))
            and not np.any((s==0.)&(b!=0.))):
        raise ValueError('invalid method, dimensions, template norm, projection or rho')
    lo = D0/(1.-D0*rho)
    hi = D1/(1.-D1*rho)
    if type(return_moments) is not bool:
        raise ValueError('boolean return_moments required')
    with np.errstate(under='ignore'):
        a = s*s
    mean, second = None,None
    if method=='A':
        logz = np.logaddexp(lo*(b-.5*a*lo),hi*(b-.5*a*hi))-np.log(2.)
    else:
        center = bounded_mode(s,b,lo,hi,a)
        h = np.where((center==lo)|(center==hi), np.abs(b-a*center), 0.)
        peak = center*(b-.5*a*center)
        l,r = center-lo,hi-center
        if method=='B':
            mass = _B(s,h,l,r,hi-lo)
        else:
            mass, mean, second = _C(s,h,center,l,r,rho,order,return_moments)
            if return_moments:
                mean[s==0.] = (D0+D1)/2.
                second[s==0.] = (D0**2+D0*D1+D1**2)/3.
        logz = peak+np.log(mass)
    logz[s==0.] = 0.
    if not np.all(np.isfinite(logz)) or (method=='C' and return_moments and
            not np.all(np.isfinite(mean) & np.isfinite(second))):
        raise ArithmeticError('nonfinite integral')
    return logz, mean, second
