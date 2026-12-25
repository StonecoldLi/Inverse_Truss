"""S2-05 optical sensitivity, v1.0.0. No file access or local-meter inputs.

One C06 observation relative to a known loaded chord. The case router
supplies only a prefix of the frozen visibility order to each scoring kernel.
The three-point and midpoint arms share the exact same central measurement.
"""
import math as _om
import time as _ot
import numpy as _on

_ON = (4, 34, 336)
_OM = ('sine3', 'mid1')
_OS = .05
_OTOL = 1e-9
_OCAP = 488


def _o_order(order):
    v = _on.asarray(order)
    if (v.shape != (336,) or v.dtype.kind not in 'iu' or
            not _on.array_equal(_on.sort(v), _on.arange(1, 337))):
        raise ValueError('optical order must permute 1..336')
    return v.astype(int)


def _o_rng(stream):
    return _on.random.Generator(_on.random.PCG64([2026122505, stream]))


def _o_wilson(hits, n):
    z = 1.959963984540054
    p = hits / n
    den = 1. + z*z/n
    center = (p + z*z/(2*n))/den
    span = z*_om.sqrt((p*(1-p) + z*z/(4*n))/n)/den
    return max(0., center-span), min(1., center+span)


def _o_sd(method):
    # Under a straight chord the length has a Rayleigh distribution.
    axis = _OS / _om.sqrt(2.) if method == 'sine3' else _OS
    return axis, axis*_om.sqrt((4.-_om.pi)/2.)


def _o_cost(n, method):
    return n*(6 if method == 'sine3' else 2)


def _o_amp(samples, method):
    if method == 'sine3':
        a = (samples[..., 1, :] + (samples[..., 0, :] + samples[..., 2, :])/_om.sqrt(2.))/2.
    elif method == 'mid1':
        a = samples
    else:
        raise ValueError('unregistered geometric fit')
    return _on.hypot(a[..., 0], a[..., 1])


def _o_null(order, count, stream):
    vals = {(n, m): _on.empty(count) for n in _ON for m in _OM}
    rng = _o_rng(stream)
    for start in range(0, count, 128):
        end = min(count, start + 128)
        # One vector per draw, indexed by physical member. Each prefix is
        # scored on exactly its own components, irrespective of other arms.
        x = rng.standard_normal((end-start, 336, 3, 2))*_OS
        for n in _ON:
            j = order[:n] - 1
            for m in _OM:
                y = x[:, j] if m == 'sine3' else x[:, j, 1, :]
                vals[n, m][start:end] = (_o_amp(y, m)/_o_sd(m)[1]).max(axis=1)
    return vals


def calibrate(order):
    """All six cutoffs with independent conditional null checks."""
    order = _o_order(order)
    cal = _o_null(order, 9999, 11)
    chk = _o_null(order, 10000, 12)
    result = []
    for n in _ON:
        for m in _OM:
            values, fresh = cal[n, m], chk[n, m]
            if not (_on.isfinite(values).all() and _on.isfinite(fresh).all()):
                raise ValueError('invalid optical calibration')
            cut = max(0., float(_on.partition(values, 9499)[9499]))
            hits = int((fresh > cut).sum())
            lo, hi = _o_wilson(hits, len(fresh))
            axis, radial = _o_sd(m)
            reads = _o_cost(n, m)
            result.append(dict(visible_n=n, method=m, reads=reads,
                               over_budget=int(reads > _OCAP), axis_sd_mm=axis,
                               norm_sd_mm=radial, cal_n=len(values), rank=9500,
                               cut=cut, cal_above=int((values > cut).sum()),
                               check_n=len(fresh), check_alarms=hits,
                               check_rate=hits/len(fresh), wilson_lo=lo, wilson_hi=hi))
    return result


def _o_case(row):
    member, d, r = (int(row[k]) for k in ('member', 'di', 'ri'))
    if (not 0 <= member <= 336 or not 0 <= d < 3 or not 0 <= r < 6 or
            (member == 0) != (d == r == 0)):
        raise ValueError('invalid optical reference state')
    state = ('BM' if d else 'B') if r else ('M' if d else 'H')
    return member, d, r, state


def generate(truth, profiles, order):
    """Evaluation service only. Return [case, member-1, point, axis] in mm."""
    _o_order(order)
    if len(truth) != 1344:
        raise ValueError('incomplete optical evaluation frame')
    # The complete physical inventory is needed by the full-visibility arm.
    # These readings are never supplied to the node or G/V experiments.
    out = _o_rng(10).standard_normal((1344, 336, 3, 2))*_OS
    for i, row in enumerate(truth):
        if int(row['id']) != i:
            raise ValueError('anonymous optical rows out of order')
        j, d, r, state = _o_case(row)
        if j == 0:
            continue
        key = (j-1, d, r, 0, 1)  # C06, scale 1
        if not int(profiles['valid'][key]):
            out[i].fill(_on.nan)
            continue
        if state in ('B', 'BM'):
            a = float(row['theta'])
            q, y = float(profiles['quarter_mm'][key]), float(profiles['mid_mm'][key])
            # The symmetric elastic branch gives identical quarter ordinates.
            out[i, j-1] += _on.outer([q, y, q], [_om.cos(a), _om.sin(a)])
    return out


def _o_single(visible, method, samples, cut):
    """Scoring kernel. No case keys, masked rods, calibrated seeds or labels."""
    start = _ot.perf_counter_ns()
    n = len(visible)
    reads = _o_cost(n, method)
    required = (n, 3, 2) if method == 'sine3' else (n, 2)
    ok = (samples.shape == required and _on.isfinite(samples).all())
    top, lead, cross = [], [], []
    score = ''
    reason = 'missing_or_invalid'
    amps = ''
    alarm = 0
    if ok:
        amplitude = _o_amp(samples, method)
        values = amplitude / _o_sd(method)[1]
        ok = bool(_on.isfinite(values).all())
    if ok:
        score = float(values.max())
        alarm = int(score > cut)
        idx = _on.argsort(-values, kind='stable')
        first = 0
        while first < 3:
            end = first + 1
            while end < n and values[idx[first]] - values[idx[end]] <= _OTOL:
                end += 1
            group = list(map(int, visible[idx[first:end]]))
            if first == 0:
                lead = group
            if end > 3:
                cross = group
                break
            top.extend(group)
            first = end
        reason = 'unranked' if not top else ('tie_first' if len(lead)>1 else
                 ('tie_cut' if cross else ('issued' if alarm else 'quiet')))
    elapsed = (_ot.perf_counter_ns()-start)/1.e6
    if ok:
        # Retain the estimator at *every measured member* for geometry-only
        # scoring, regardless of whether it passed the structural threshold.
        amps = '|'.join(map(str, amplitude.tolist()))
    ids = lambda xs: '|'.join(map(str, xs))
    first_id = lead[0] if len(lead)==1 else ''
    return dict(visible_n=n, method=method, reads=reads, over_budget=int(reads>_OCAP),
                valid=int(ok), score=score, cut=cut, alarm=alarm, pre=ids(top),
                pre_first=first_id, top=ids(top) if alarm else '',
                first=first_id if alarm else '', tie_cut=ids(cross),
                refuse=int(not ok or not top), first_tie=int(len(lead)>1),
                reason=reason, amp_mm=amps, ms=elapsed)


def predict(line, order, cuts):
    """Single-case router, independent budgets. Each arm sees its own mask."""
    order = _o_order(order)
    c = {(int(q['visible_n']), q['method']): float(q['cut']) for q in cuts}
    if (len(c) != 6 or len(cuts) != 6 or
            any(not _om.isfinite(t) or t < 0 for t in c.values())):
        raise ValueError('invalid optical threshold set')
    data = _on.asarray(line)
    results = []
    for n in _ON:
        visible = order[:n]
        for m in _OM:
            if data.shape != (336, 3, 2):
                samples = _on.empty(0)
            elif m == 'sine3':
                samples = data[visible-1]
            else:
                samples = data[visible-1, 1, :]
            results.append(_o_single(visible, m, samples, c[n, m]))
    return results


def _o_summary(n, m, state, part, v):
    count = len(v)
    def total(key):
        return sum(int(q[key]) for q in v if q[key] != '')
    def rate(key, den):
        return total(key)/den if den else ''
    healthy = state == 'H'
    eligible = 0 if healthy else count
    available = total('target_visible')
    e = [q['abs_error_mm'] for q in v if q['abs_error_mm'] != '']
    times = [q['ms'] for q in v]
    reads = _o_cost(n, m)
    return dict(visible_n=n, blocked_n=336-n, method=m, state=state,
                subset=part, n=count, visible_targets=available if not healthy else '',
                hidden_targets=eligible-available if not healthy else '',
                pre=total('pre_hit') if not healthy else '',
                pre_rate=rate('pre_hit', eligible), alarms=total('alarm'),
                alarm_rate=rate('alarm', count),
                false_alarms=total('alarm') if healthy else '',
                false_alarm_rate=rate('alarm', count) if healthy else '',
                top3=total('top3') if not healthy else '',
                top3_rate=rate('top3', eligible),
                unique=total('unique') if not healthy else '',
                unique_rate=rate('unique', eligible), wrong_first=total('wrong_first'),
                wrong_offer=total('wrong_offer'), refused=total('refuse'),
                alarm_refused=total('alarm_refused'), first_ties=total('first_tie'),
                failed=total('failed'), unavailable=total('unavailable'),
                target_mae_n=len(e), target_mid_mae_mm=_om.fsum(e)/len(e) if e else '',
                cap=_OCAP, reads=reads, max_reads=reads, over_budget=int(reads>_OCAP),
                over_cases=count*int(reads>_OCAP),
                median_ms=float(_on.median(times)) if times else '',
                p95_ms=float(_on.percentile(times, 95)) if times else '')


def scoreopt(truth, predictions, order, profiles):
    """Post-submission scoring only. H has no target. B+BM is pooled, not a class call."""
    order = _o_order(order)
    rank = {int(j): i for i,j in enumerate(order)}
    keyrows = {int(q['id']): q for q in truth}
    if len(truth)!=1344 or set(keyrows)!=set(range(1344)):
        raise ValueError('incomplete optical evaluation keys')
    grouped = {(n,m): [] for n in _ON for m in _OM}
    seen = set()
    cases = []
    for a in predictions:
        i, n, m = int(a['id']), int(a['visible_n']), a['method']
        if (i,n,m) in seen or (n,m) not in grouped:
            raise ValueError('duplicate or unknown optical submission')
        seen.add((i,n,m))
        row = keyrows[i]
        j, d, r, state = _o_case(row)
        visible = bool(j and rank[j] < n)
        readids = lambda key: [int(x) for x in a[key].split('|') if x]
        pre, top = readids('pre'), readids('top')
        valid, alarm, first = int(a['valid']), int(a['alarm']), int(a['first'] or 0)
        if (len(pre)>3 or len(set(pre)) != len(pre) or any(rank[k]>=n for k in pre)
                or top != (pre if alarm else []) or (first and first not in top)
                or (not valid and (pre or alarm)) or int(a['reads'])!=_o_cost(n,m)
                or int(a['over_budget'])!=int(_o_cost(n,m)>_OCAP)):
            raise ValueError('invalid optical submission fields')
        amps = [float(t) for t in a['amp_mm'].split('|') if t]
        if len(amps) != (n if valid else 0) or any(not _om.isfinite(t) or t<0 for t in amps):
            raise ValueError('invalid optical geometry estimates')
        target = estimate = err = ''
        if visible and valid:
            target = abs(float(profiles['mid_mm'][j-1,d,r,0,1]))
            estimate = amps[rank[j]]
            err = abs(target-estimate)
        # A target behind the mask is a retained miss, not a solver failure.
        item = dict(id=i, visible_n=n, method=m, state=state, member=j or '',
                    target_visible=int(visible) if j else '',
                    unavailable=int(not valid or (j!=0 and not visible)),
                    failed=1-valid, pre_hit=int(j in pre) if j else '',
                    alarm=alarm, pre=a['pre'], top=a['top'], first=first or '',
                    top3=int(j in top) if j else '', unique=int(first==j) if j else '',
                    wrong_first=int(bool(first) and first!=j),
                    wrong_offer=int(bool(top) and j not in top), refuse=int(a['refuse']),
                    alarm_refused=alarm*int(a['refuse']), first_tie=int(a['first_tie']),
                    reason=a['reason'], loaded_mid_mm=target, estimate_mm=estimate,
                    abs_error_mm=err, reads=int(a['reads']), over_budget=int(a['over_budget']),
                    ms=float(a['ms']))
        grouped[n,m].append(item)
        cases.append(item)
    if len(cases) != 1344*6:
        raise ValueError('missing optical submissions')
    result = []
    for (n,m), rows in grouped.items():
        for state in ('H','M','B','BM','B+BM'):
            v = [q for q in rows if q['state'] in state.split('+')]
            if len(v) != 336*len(state.split('+')):
                raise ValueError('optical state denominator mismatch')
            result.append(_o_summary(n, m, state, 'all', v))
            if state == 'H':
                continue
            for flag, label in ((1, 'visible'), (0, 'hidden')):
                w = [q for q in v if q['target_visible']==flag]
                if len(w) != (n if flag else 336-n)*len(state.split('+')):
                    raise ValueError('optical mask denominator mismatch')
                result.append(_o_summary(n, m, state, label, w))
    return {'optical.csv':result, 'optical_cases.csv':cases}
