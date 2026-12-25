"""T05b synthetic local instruments. No files, external state or selection logic."""
import numpy as np


def _m5_norm(v):
    return np.hypot(v[:, 0], v[:, 1])


def _m5_delta(raw, n, new_zero=None):
    # Frame zero is an actual, noisy read. The two contrasts reuse its
    # numerical values on the shared-reference branch, not a second draw.
    a = raw[:, :n, 1, :5] - raw[:, :n, 0, :5]
    b = raw[:, :n, 2, :5] - (raw[:, :n, 0, :5] if new_zero is None else new_zero)
    dx = (b - a).mean(axis=1)
    return dx[:, :4].mean(axis=1), dx[:, 4], dx[:, :4]


def aggregate(frames):
    """Decode the stored unlabelled measurements, one row per approved key."""
    if not isinstance(frames, dict) or set(frames) != {'raw', 'zero2', 'line'}:
        raise ValueError('unexpected instrument fields')
    raw, zero2, line = [np.asarray(frames[k], dtype=np.float64) for k in ('raw','zero2','line')]
    if (raw.ndim != 4 or raw.shape[1:] != (10,3,6)
            or zero2.shape != (len(raw),7,5) or line.shape != (len(raw),3,2)):
        raise ValueError('unexpected instrument dimensions')
    with np.errstate(invalid='ignore', over='ignore'):
        m, x, s = _m5_delta(raw, 10)
        m8, x8, _ = _m5_delta(raw, 8)
        m7, x7, _ = _m5_delta(raw, 7, zero2)
        # The two loaded axial force readings are individually calibrated.
        # Their bounded total errors include their own tare uncertainty.
        dn = (raw[:, :, 2, 5] - raw[:, :, 1, 5]).mean(axis=1)
        fitted = (line[:, 1] + (line[:, 0] + line[:, 2]) / np.sqrt(2.)) / 2.
        out = dict(V_m=m, V_x=x, S=np.hypot(s[:,0]-s[:,1], s[:,2]-s[:,3]),
                   Y=_m5_norm(line[:,1]), G=_m5_norm(fitted), N=dn,
                   m8=m8, x8=x8, m7=m7, x7=x7)
    good = np.ones(len(raw), dtype=bool)
    for a in (raw, zero2, line):
        good &= np.isfinite(a).all(axis=tuple(range(1, a.ndim)))
    good &= (np.abs(raw[:,:,0,5]) <= 50.).all(axis=1)
    for a in out.values():
        good &= np.isfinite(a)
    out['qc'] = good.astype(np.int8)
    return out


def simulate(signal, seed=51026):
    """Sensor stage, invoked only for registered (case, member) requests.

    signal entries C,F,o,x,N have axes [key, C06/WX]. theta,Y,Q,case,
    member are vectors. No signal fields are returned to the decision stage.
    """
    if not isinstance(signal, dict):
        raise ValueError('expected measurement-source mapping')
    keys = ('case','member','theta','x','N','C','F','o','Y','Q')
    if not set(keys).issubset(signal):
        raise ValueError('missing source fields')
    cases, rods = [np.asarray(signal[k]) for k in keys[:2]]
    if (cases.ndim != 1 or rods.shape != cases.shape or
            cases.dtype.kind not in 'iu' or rods.dtype.kind not in 'iu'
            or np.any(cases < 0) or np.any((rods < 1) | (rods > 336))):
        raise ValueError('invalid case or member identity')
    J = len(cases)
    theta,x,N,C,F,o,Y,Q = [np.asarray(signal[k], dtype=np.float64) for k in keys[2:]]
    if (any(a.shape != (J,2) for a in (x,N,C,F,o)) or
            any(a.shape != (J,) for a in (theta,Y,Q))):
        raise ValueError('inconsistent measurement-source dimensions')
    # Only relative projections are used. Opposite sheets physically swap at pi.
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        c, s = np.cos(theta), np.sin(theta)
        axis = np.column_stack([c,-c,s,-s])[:,None,:]
        film = (C[:,:,None] + axis*F[:,:,None])/(1.-axis*o[:,:,None])
        shapes = np.stack([Q,Y,Q], axis=1)[:,:,None]*np.column_stack([c,s])[:,None,:]
    raw = np.empty((J,10,3,6), dtype=np.float64)
    zero2 = np.empty((J,7,5), dtype=np.float64)
    line = np.empty((J,3,2), dtype=np.float64)
    a, b = np.sqrt(.1), np.sqrt(.9)
    for j in range(J):
        rng = np.random.Generator(np.random.PCG64([int(seed), int(cases[j]), int(rods[j])]))
        # Row 0 supplies a common shock across repetitions for each frame role.
        # Column 4 drives within-frame sheet correlation. Column 5 drives span.
        e = rng.standard_normal((11,4,6))
        v = a*e[:1] + b*e[1:]
        v[:,:,:4] = 5.*(a*v[:,:,4:5] + b*v[:,:,:4])
        v[:,:,4] = .02*v[:,:,5]
        raw[j,:,:,:5] = v[:,:3,:5]
        zero2[j] = v[:7,3,:5]
        raw[j,:,:,5] = rng.uniform(-50.,50.,(10,3))
        line[j] = .05*rng.standard_normal((3,2))
    raw[:,:,1:,:4] += film[:,None,:,:]
    raw[:,:,1:,4] += x[:,None,:]
    raw[:,:,1:,5] += N[:,None,:]
    line += shapes
    frames = dict(raw=raw,zero2=zero2,line=line)
    return aggregate(frames), frames
