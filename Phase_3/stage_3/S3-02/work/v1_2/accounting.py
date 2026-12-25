"""Evaluator-side, one frozen configuration at a time. No inference, data loading or fitting."""
from collections import Counter
from hashlib import sha256
import json
import math
from scipy.stats import beta
from gate import Checked, assess, check_published, real, require


def keyed(rows):
    out = {}
    for r in rows:
        k = r['token']
        require(type(k) is str and k and k not in out,'duplicate or empty token')
        out[k] = r
    return out


def digest(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                 allow_nan=False, separators=(',',':')).encode()).hexdigest()


def freeze(config, roster, attempts, receipts, tau, update_tau=None):
    """Left join before labels. Scope/layout/method/batch are part of config.
    Receipts are independently verified by the caller, never inferred from predictions.
    Absence of a trusted status/release receipt holds that comparison.
    """
    R,A,F = map(keyed,(roster,attempts,receipts))
    require(type(config) is str and config and R and A.keys()<=R.keys() and F.keys()<=R.keys(),
            'empty roster or foreign row')
    fixed = []
    for k,r in R.items():
        M = r['M']
        require(type(M) is int and M>0 and set(r)=={'token','M','g'},'roster fields')
        entry,f = A.get(k),F.get(k)
        p = None if entry is None else entry['packet']
        if entry is not None:
            require(isinstance(p, Checked) and p.members==M,'packet domain')
        if f is not None:
            require(f['receipt'] and type(f['write_known']) is bool and
                    type(f['budget_used']) is int and f['budget_used']>=0,'invalid receipt metadata')
            require(f['status'] in ('ok','loc_R','mech_R','no_update','failed','over_budget'),
                    'invalid status')
        absent = f is None or (p is None and f['status'] not in ('failed','over_budget'))
        if f is None:
            f = dict(status='failed',stage=None,confirmed=None,allow_write=False,write_known=False,
                     reason='missing receipt',budget_used=None,receipt=None)
        if f['status'] not in ('failed','over_budget') and not absent:
            require(f['stage']=='post','incomplete decision stage')
        if f['status'] in ('failed','over_budget'):
            require(f['reason'],'failure without reason')
        state = assess(p,tau,update_tau,status='failed' if absent else f['status'],
                       stage=f['stage'],confirmed=f['confirmed'],allow_write=f['allow_write'])
        if 'published' in f:
            check_published(state,f['published'])
        if absent:
            state.update(status='missing',hold='missing')
        write_known = f['write_known']
        if not write_known and state['hold'] is None:
            state['hold']='write_unverified'
        missing = [label for label,v in [('receipt',f['receipt']),('ranking',p),
                   ('alarm',state['alarm']),('write',True if write_known else None)] if v is None]
        fixed.append(dict(**r,**state,stage=f['stage'],confirmed=f['confirmed'],
                          receipt=f['receipt'],reason=f['reason'] or state['hold'],
                          budget_used=f['budget_used'],write_known=write_known,missing=missing,
                          submitted=None if p is None else p.submitted,
                          canonical=None if p is None else p.canonical,
                          independent=None if p is None else p.independent))
    blob=dict(config=config,tau=tau,update_tau=tau if update_tau is None else update_tau,rows=fixed)
    return blob,digest(blob)


def cp_upper(f,u,n,tail=.05/48):
    """Fixed-threshold independent binomial only. Never apply to pilot graph quotas."""
    require(all(type(i) is int and i>=0 for i in (f,u,n)) and f+u<=n and 0<tail<1,'CP input')
    if not n:
        return None
    if f+u==n:
        return 1.
    return float(beta.isf(tail,f+u+1,n-f-u))


def loss(M, y, d, w, a):
    require(type(M) is int and M>0 and type(y) is int and 0<=y<=M and real(d) and
            (d==0 if y==0 else .10<=d<=.25),'truth domain')
    require(real(a) and (a==0 if w is None else type(w) is int and 1<=w<=M and .10<=a<=.25),
            'write domain')
    return math.fsum(abs((d if i==y else 0.)-(a if i==w else 0.)) for i in range(1,M+1))


def score(blob, frozen_digest, truth):
    """Attach independent labels after checking the pre-label commitment."""
    require(digest(blob)==frozen_digest,'decision digest mismatch')
    R,T=keyed(blob['rows']),keyed(truth)
    require(R.keys()==T.keys(),'truth roster mismatch')
    result=[]
    for k,r in R.items():
        y,d=T[k]['member'],T[k]['d']
        alarm,pre=r['alarm'],r['pre']
        w,a=r['write'],r['d_hat']
        err=loss(r['M'],y,d,w,a)
        if not r['write_known']:
            err=None
        pre_hit=None if not y or pre is None else int(y in pre)
        A='?' if alarm is None else str(int(alarm))
        P='?' if pre_hit is None else str(pre_hit)
        hit=bool(alarm and 1<=len(r['issued'])<=3 and y in r['issued'])
        first=bool(hit and r['first']==y)
        unresolved=r['hold'] in ('missing','alarm')
        written='unknown' if err is None else ('none' if w is None else 'right' if w==y else 'wrong')
        result.append(dict(**r,healthy=(y==0),pre_hit=pre_hit,AP=(A+P if y else 'NA'),
                           R3=int(hit) if y else None,R1=int(first) if y else None,
                           uncertain_hit=int(unresolved and not hit) if y else None,
                           L1=err,write_class=written,correct_error=err if written=='right' else None))
    return result


def summary(rows):
    """Return denominators, not a pass/fail test. Missing means unresolved, not an observed miss."""
    H=[x for x in rows if x['healthy']]
    D=[x for x in rows if not x['healthy']]
    f=sum(x['alarm'] is True for x in H)
    u=sum(x['alarm'] is None for x in H)
    hits=sum(x['R3'] for x in D)
    uncertain=sum(x['uncertain_hit'] for x in D)
    err=[x['correct_error'] for x in D if x['correct_error'] is not None]
    ap=Counter(x['AP'] for x in D)
    states=Counter(x['status'] for x in rows)
    writes=Counter(x['write_class'] for x in D)
    def avg(z):
        return math.fsum(z)/len(z) if z and None not in z else None
    def interval(k,v,n):
        return [k/n,(k+v)/n] if n else None
    return dict(N=len(rows),healthy=len(H),f=f,u=u,alpha_bounds=interval(f,u,len(H)),
                health_write=sum(x['write_class']=='wrong' for x in H),
                health_write_unknown=sum(x['write_class']=='unknown' for x in H),
                damage=len(D),hits=hits,R1=sum(x['R1'] for x in D),uncertain_hit=uncertain,
                R3_bounds=interval(hits,uncertain,len(D)),
                AP={a+p:ap[a+p] for a in '01?' for p in '01?'},
                failed=states['failed'],over_budget=states['over_budget'],missing=states['missing'],
                loc_R=states['loc_R'],mech_R=states['mech_R'],no_update=states['no_update'],
                writes={k:writes[k] for k in ('right','wrong','none','unknown')},
                loss_denominator=sum(x['L1'] is not None for x in D),
                damage_L1=avg([x['L1'] for x in D]),healthy_L1=avg([x['L1'] for x in H]),
                conditional_n=len(err),conditional_mae=avg(err) if not writes['unknown'] else None,
                hold=[x['token'] for x in rows if x['hold']])
