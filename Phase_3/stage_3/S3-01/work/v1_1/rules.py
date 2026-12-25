"""S3-01 v1.1. Reference logic for synthetic single-member tests only."""
import math
from decimal import Decimal, localcontext

FAIL = {'failed', 'over_budget'}
TOL = Decimal('1e-12')

def require(condition, message):
    if not condition:
        raise ValueError(message)

def groups_and_score(logw):
    """Use '-inf' for exact zeros in JSON. None is a missing ranking, [] a known empty list."""
    require(isinstance(logw, list), 'logs')
    for x in logw:
        require(x == '-inf' or (type(x) in (float, int) and math.isfinite(x)), 'nonfinite')
    v = [float(x) for x in logw]
    ix = sorted(range(len(v)), key=v.__getitem__, reverse=True)
    if not ix or v[ix[0]] == -math.inf:
        return [], None, None
    top = v[ix[0]]
    score = top + math.log(math.fsum(math.exp(v[i]-top) for i in ix[:3]))
    require(math.isfinite(score), 'score overflow')
    groups = []
    prev = None
    for i in ix:
        x = v[i]
        same = prev == x
        if prev is not None and x != -math.inf and not same:
            with localcontext() as ctx:
                ctx.prec = 80
                same = Decimal.from_float(prev) - Decimal.from_float(x) <= TOL
        if not same:
            groups.append([])
        groups[-1].append(i+1)
        prev = x
    pre = []
    for g in groups:
        if len(pre)+len(g) > 3:
            break
        pre.extend(g)
    return groups, pre, score

def decide(token, logw, status='ok', stage='none', mech=None, weights=None,
           cuts=None, partial=None):
    require(status in FAIL | {'ok', 'loc_R', 'mech_R'}, 'status')
    require(stage in (('pre','during','post') if status in FAIL else ('none',)), 'stage')
    require(mech in (None, 'B', 'M', 'R') and (mech=='R') == (status=='mech_R'), 'mechanism')
    groups, pre, score = groups_and_score(logw)
    require(score is not None or status in FAIL, 'missing score')
    if weights is not None:
        require(all(type(i) is int and i>0 for i in weights), 'weights')
        require(logw == [math.log(i) for i in weights] and cuts is None, 'log identity')
        value, lo, hi = (sum(sorted(weights, reverse=True)[:3]) if weights else None), 11, 13
    else:
        require(isinstance(cuts,list) and len(cuts)==2 and all(math.isfinite(i) for i in cuts), 'cuts')
        value, (lo, hi) = score, cuts
    require(hi >= lo, 'threshold order')
    raw = None if value is None else value > lo
    if partial is not None:
        require(status in FAIL and partial in ('lost_alarm', 'retained_true'), 'partial')
        if partial == 'retained_true':
            require(pre is None, 'expected missing rank')
        raw = True if partial=='retained_true' else None
    alarm = None if stage in ('pre','during') and raw is not True else raw
    valid = status in ('ok','mech_R') and alarm is True and pre is not None
    issued = pre if valid else []
    first = issued[0] if issued and len(groups[0])==1 else None
    write = first if first is not None and status=='ok' and value>hi else None
    require(mech is None or first is not None, 'synthetic mechanism requires unique location')
    return dict(token=token,logw=logw,weights=weights,cuts=cuts,partial=partial,
                status=status,stage=stage,mech=mech,groups=groups,pre=pre,score=score,
                raw_alarm=raw,alarm=alarm,issued=issued,first=first,write=write,
                d_hat=.15 if write is not None else 0.)

def validate(row):
    """Reject an inconsistent submission before opening labels. Never silently repair it."""
    w, first, issued = row['write'], row['first'], row['issued']
    require(len(issued)<=3 and len(set(issued))==len(issued), 'list length')
    require(all(type(i) is int and 1<=i<=len(row['logw']) for i in issued), 'member')
    require(not issued or (row['alarm'] is True and row['status'] in ('ok','mech_R')), 'issued')
    if first is not None:
        require(type(first) is int and issued and issued[0]==first and
                row['groups'] and row['groups'][0]==[first], 'first')
    if w is not None:
        require(type(w) is int and first is not None and w==first and
                row['alarm'] is True and row['status']=='ok', 'illegal write')
    require(type(row['d_hat']) is float and row['d_hat']==(.15 if w is not None else 0.), 'estimate')
    expected = decide(**{k:row[k] for k in ('token','logw','status','stage','mech','weights','cuts','partial')})
    for k in ('raw_alarm','alarm'):
        require(row[k] is expected[k], k)
    require(row==expected, 'submission mismatch')
