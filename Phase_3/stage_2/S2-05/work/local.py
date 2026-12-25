"""S2-05 1.0.0. Pure, single-case decision functions.

The G and shared-zero V+Y contrasts follow T05b/meter.py. Local supports,
mechanism weights and alarm retention follow the revised T05b/infer.py.
One V target is selected by the unique node leader before local metering.
"""
import math
import numpy as np


def _s5_class(k):
    # State code = 6 * stiffness index + unsigned bow index.
    return ('BM' if k >= 6 else 'B') if k % 6 else ('M' if k else 'H')


def _s5_ids(xs):
    return '|'.join(str(int(i)) for i in xs)


def _s5_support(rod, line, boxes, upgrade, raw):
    """Return (status, allowed state codes). Zero means unaffected at this rod."""
    j = rod - 1
    if boxes is None or not boxes['supported'][j] or (upgrade and not np.all(boxes['supported'])):
        return 'not_issued', []
    if line.shape != (3, 2) or not np.isfinite(line).all():
        return 'bad_input', []
    if upgrade:
        if raw is None:
            return 'not_issued', []
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (10, 3, 5) or not np.isfinite(raw).all():
            return 'bad_input', []
        # Ten cycles. The contrasts share the same measured zero in each cycle.
        c = raw[:, 1] - raw[:, 0]
        w = raw[:, 2] - raw[:, 0]
        diff = (w - c).mean(axis=0)
        v = diff[:4].mean() + boxes['coef'][j] * diff[4]
        # The two midpoint coordinates were already charged in G.
        tests = (('V', v), ('Y', np.hypot(*line[1])))
    else:
        fit = (line[1] + (line[0] + line[2]) / math.sqrt(2.)) * .5
        tests = (('G', np.hypot(*fit)),)
    ok = np.ones(18, dtype=bool)
    for name, value in tests:
        if not math.isfinite(value):
            return 'bad_input', []
        bounds, pad = boxes[name][j], boxes['pad_' + name][j]
        ok &= (bounds[:, 0] - pad <= value) & (value <= bounds[:, 1] + pad)
    support = np.flatnonzero(ok).tolist()
    if not support:
        return 'outside', []
    if support[0] == 0:
        return ('unaffected' if len(support) == 1 else 'overlap'), support
    kinds = {_s5_class(k) for k in support}
    return ('exclusive' if len(kinds) == 1 else 'multiple_classes'), support


def _s5_estimate(ans, scores, allowed):
    """Mechanism, point and discrete intervals for a unique location."""
    codes = np.arange(1, 18) if allowed is None else np.asarray(allowed, dtype=int)
    vals = scores[codes - 1]
    best = codes[vals >= vals.max() - 1e-9]
    types = {_s5_class(k) for k in (best if allowed is None else codes)}
    if len(types) != 1:
        return
    ans['pred'] = types.pop()
    if len(best) != 1:
        return
    # Equal prior probability per mechanism, then equal weight within class.
    counts = np.where(codes < 6, 5, np.where(codes % 6 == 0, 2, 10))
    weights = np.exp(vals - vals.max()) / counts
    weights /= weights.sum()
    for name, grid, ind in (('d', (0., .1, .25), codes // 6),
                            ('r', (0., .001, .002, .005, .01, .02), codes % 6)):
        values = np.asarray(grid)[ind]
        ans[name] = float(values[vals.argmax()])
        order = np.argsort(values)
        cumulative = np.cumsum(weights[order])
        for q, label in ((.025, '025'), (.975, '975')):
            ix = min(int(np.searchsorted(cumulative, q)), len(order) - 1)
            ans[name + label] = float(values[order[ix]])


def infer(pre, boxes=None, lines=None, raw=None):
    """Decide on one committed shortlist. No identifiers other than candidate rods.

    ll has one row per shortlisted rod and columns 1..17. The V target, if
    present, is the unique node leader. Empty support is a local abstention,
    distinct from a missing or invalid observation. All alarms are monotone.
    """
    top = [int(v) for v in pre['top']]
    scores = np.asarray(pre['scores'], dtype=float)
    ll = np.asarray(pre['ll'], dtype=float)
    alarm = int(bool(pre['alarm']))
    ans = dict(alarm=alarm, top='', first=0, pred='R', d='', r='', d025='', d975='',
               r025='', r975='', locref=1, localref=0, missing=0, status='unranked',
               added='', excluded='', probes='')
    if not pre['valid'] or not top:
        return ans
    if (len(top) > 3 or len(set(top)) != len(top) or min(top) < 1 or max(top) > 336
            or scores.shape != (len(top),) or ll.shape != (len(top), 17)
            or not np.isfinite(scores).all() or not np.isfinite(ll).all()
            or np.any(np.diff(scores) > 0)):
        ans['status'] = 'invalid_node'
        return ans
    unique = len(top) == 1 or scores[0] - scores[1] > 1e-9
    if raw is not None and (lines is None or not unique):
        raise ValueError('V is permitted only for a unique node leader after G')
    positive, negative, details = {}, [], []
    if lines is not None:
        lines = np.asarray(lines, dtype=float)
        if lines.shape != (len(top), 3, 2):
            ans.update(status='invalid_packet', localref=len(top), missing=len(top))
            return ans
        for i, rod in enumerate(top):
            status, support = _s5_support(rod, lines[i], boxes, unique and i == 0,
                                         raw if i == 0 else None)
            details.append(f"{rod}:{status}:" + ','.join(map(str, support)))
            if status in ('exclusive', 'multiple_classes'):
                positive[rod] = support
            if status == 'unaffected':
                negative.append(rod)
            ans['localref'] += int(status not in ('exclusive', 'unaffected'))
            ans['missing'] += int(status in ('bad_input', 'not_issued'))
        ans.update(added=_s5_ids(positive), excluded=_s5_ids(negative),
                   probes='|'.join(details), alarm=int(bool(alarm or positive)))
    if ans['missing']:
        ans['status'] = 'missing_local'
        return ans
    if len(positive) > 1:
        ans['status'] = 'conflicting_rods'
        return ans
    if not ans['alarm']:
        ans.update(pred='H', status='no_alarm', locref=0)
        return ans
    avail = list(positive) if positive else [j for j in top if j not in negative]
    if not avail:
        ans['status'] = 'screen_exhausted'
        return ans
    ans.update(top=_s5_ids(avail), locref=0,
               status='local_positive' if positive else 'node_retained')
    if len(avail) == 1 or scores[top.index(avail[0])] - scores[top.index(avail[1])] > 1e-9:
        first = avail[0]
        ans['first'] = first
        _s5_estimate(ans, ll[top.index(first)], positive.get(first))
    return ans


def selftest(boxes):
    """Synthetic controls only. Never modify the supplied nominal arrays."""
    for key in ('G', 'V', 'Y'):
        assert boxes[key].shape == (336, 18, 2)
        assert np.isfinite(boxes[key]).all() and np.isfinite(boxes['pad_' + key]).all()
        assert np.all(boxes[key][:, :, 0] <= boxes[key][:, :, 1])
    ll = np.zeros((3, 17))
    ll[:, 5] = [6., 4., 2.]
    pre = dict(top=[1, 2, 3], scores=[6., 4., 2.], ll=ll, alarm=True, valid=True)
    node = infer(pre)
    assert node['first'] == 1 and node['pred'] == 'M' and node['d'] == .1 and node['r'] == 0.
    tied = dict(pre, scores=[6., 6., 2.], ll=ll[[0, 0, 2]])
    assert infer(tied)['first'] == 0 and infer(tied)['pred'] == 'R'
    # Synthetic supports: values near zero select only the codes explicitly enabled below.
    fake = dict(supported=np.ones(336, dtype=bool), coef=np.ones(336))
    for key in ('G', 'Y', 'V'):
        fake[key] = np.full((336, 18, 2), 100.)
        fake[key][:, 0] = 0.
        fake['pad_' + key] = np.zeros(336)
    line = np.zeros((3, 3, 2))
    raw = np.zeros((10, 3, 5))
    raw[:, 0] = 13.
    depleted = infer(pre, fake, line, raw)
    assert depleted['alarm'] == depleted['locref'] == 1 and depleted['pred'] == 'R'
    assert depleted['status'] == 'screen_exhausted' and not depleted['top']
    quiet = dict(pre, alarm=False)
    assert infer(quiet, fake, line, raw)['alarm'] == 0
    assert infer(tied, fake, line)['excluded'] == '1|2|3'
    assert infer(pre, fake, line)['missing'] == 1
    fake['G'][1, 0] = 100.
    fake['G'][1, 1] = 0.
    added = infer(quiet, fake, line, raw)
    assert added['alarm'] == 1 and added['first'] == 2 and added['pred'] == 'B'
    assert added['r'] == .001 and added['d'] == 0.
    fake['G'][1, 6] = 0.
    mixed = infer(quiet, fake, line, raw)
    assert mixed['first'] == 2 and mixed['pred'] == 'R' and mixed['localref'] == 1
    fake['G'][2, 0] = 100.
    fake['G'][2, 1] = 0.
    conflict = infer(quiet, fake, line, raw)
    assert conflict['alarm'] == conflict['locref'] == 1 and conflict['status'] == 'conflicting_rods'
    line[:, :, :] = 30.
    outside = infer(pre, fake, line, raw)
    assert outside['localref'] == 3 and outside['top'] == '1|2|3' and outside['alarm']
    line[0, 0, 0] = np.nan
    bad = infer(pre, fake, line, raw)
    assert bad['locref'] == bad['alarm'] == bad['missing'] == 1 and not bad['top']
    return dict(nominal_shapes=True, node=True, ties=True, keep_alarm=True, no_forced_alarm=True,
                one_upgrade=True, new_alarm=True, mixed=True, conflict=True, outside=True, missing=True)
