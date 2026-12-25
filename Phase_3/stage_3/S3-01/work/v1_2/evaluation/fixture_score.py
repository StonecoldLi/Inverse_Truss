"""S3-01 1.2, evaluator only. Replace 1.1 L91. Do not reselect any prediction."""
import csv
import io
import json
import math
import sys
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

E = Path(__file__).resolve().parent
D = E.parent
V = D.parent/'v1_1'
PIN = '336341908ef0b6b42eb80f4b9daeb13b07f3c9c7793c08b48e15ef63adb76722'
Y = Decimal('0.20')
ZERO = Decimal('0.00')

def need(ok, reason):
    if not ok:
        raise ValueError(reason)

def full_l1(m, y, write, d_hat):
    """One-based rod domain. y=0 means healthy, write=None means no update."""
    need(type(m) is int and m>0, 'domain')
    need(type(y) is int and 0<=y<=m, 'truth index')
    need(write is None or (type(write) is int and 1<=write<=m), 'write index')
    need(type(d_hat) in (int,float) and math.isfinite(d_hat) and
         d_hat==(0 if write is None else .15), 'fixture amplitude')
    estimate = Decimal(str(d_hat))
    return sum((abs((Y if i==y else ZERO) - (estimate if i==write else ZERO))
                for i in range(1,m+1)), ZERO)

def check_domain(m, r):
    need(type(m) is int and m>0, 'domain')
    if not r['logw']:
        need(r['token'] in ('h','o','lost_rank') and r['status']=='failed'
             and r['write'] is None and r['pre'] is None, 'missing ranking')
    else:
        need(len(r['logw'])==m, 'candidate count')
    for i in (r['pre'] or []) + r['issued']:
        need(type(i) is int and 1<=i<=m, 'candidate index')
    if r['write'] is not None:
        need(r['first']==r['write']==r['issued'][0] and r['alarm'] is True
             and r['status']=='ok', 'inconsistent frozen write')

def pinned(path, pin):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest()==pin, str(path))
    return raw

def receipt(folder, pin):
    raw = pinned(folder/'fixture_submission.json',pin)
    need((folder/'fixture.sha256').read_text().split()==[pin,'fixture_submission.json'],'receipt')
    return json.loads(raw)

def by_token(rows, count):
    index = {r['token']:r for r in rows}
    need(len(index)==len(rows)==count, 'keys')
    return index

def expected_cents(y, w):
    # Independent single-member identity, no enumeration and no ranking calls.
    if w is None:
        return 20 if y else 0
    if y==0:
        return 15
    return 5 if w==y else 35

def rejected_inputs(sample):
    bad = {}
    for key,fn,args,reason in [
        ('missing_M',full_l1,(None,1,None,0.),'domain'),
        ('zero_M',full_l1,(0,0,None,0.),'domain'),
        ('fractional_M',full_l1,(5.5,0,None,0.),'domain'),
        ('truth_negative',full_l1,(5,-1,None,0.),'truth index'),
        ('truth_past_end',full_l1,(5,6,None,0.),'truth index'),
        ('write_zero',full_l1,(5,0,0,.15),'write index'),
        ('write_past_end',full_l1,(5,1,6,.15),'write index'),
        ('wrong_length',check_domain,(4,sample),'candidate count'),
        ('missing_logw',check_domain,(5,dict(sample,logw=[])),'missing ranking')]:
        try:
            fn(*args)
        except ValueError as ex:
            need(str(ex)==reason,'unexpected rejection '+key)
            bad[key] = reason
        else:
            raise ValueError('not rejected '+key)
    return bad

def labels(path, pin):
    return list(csv.DictReader(io.StringIO(pinned(path,pin).decode('utf-8-sig'))))

def main():
    # Check both immutable submissions and the roster before joining any answer.
    new = receipt(D,PIN)
    prior = by_token(receipt(V,new['prior_sha256']),31)
    extra = by_token(new['predictions'],6)
    need(not prior.keys() & extra.keys(), 'duplicate')
    for cases, roster in [(prior,new['prior_M']),(extra,new['new_M'])]:
        need(cases.keys()==roster.keys(),'roster')
        for k,r in cases.items():
            check_domain(roster[k], r)
    need(all(prior['cross34'][k]==extra['B01'][k] for k in prior['cross34'] if k!='token'),
         'B01 changes more than the key')
    bad = rejected_inputs(extra['B01'])
    baseline = by_token(labels(V/'evaluation/fixture_scored.csv',
        '81159a197efbfa01dbb4e1d78d7d506622769111a4d84285914b9d876a372664'),31)
    boundary = by_token(labels(E/'boundary.csv',
        '6a685f72fc8d372e0e8f854416a782ffb976c21f54afdee81bf7c8c2718bad08'),6)
    result = []
    for cases, ref, roster in [(prior,baseline,new['prior_M']), (extra,boundary,new['new_M'])]:
        need(cases.keys()==ref.keys(),'answer keys')
        for i,(k,r) in enumerate(cases.items(),2):
            t = ref[k]
            y, w, m = int(t['true_member0_healthy']), r['write'], roster[k]
            loss = full_l1(m,y,w,r['d_hat'])
            need(100*loss==expected_cents(y,w),'manual formula '+k)
            # Counterfactual old four-term expression, never used to score.
            old = sum((abs((Y if j==y else ZERO) -
                           (Decimal(str(r['d_hat'])) if j==w else ZERO))
                       for j in (1,2,3,4)), ZERO)
            pred = str(w) if w is not None else '-'
            if cases is prior:
                need(t['token']==list(ref)[i-2] and t['write']==pred and
                     t['status']==r['status'] and Decimal(t['L1'])==old==loss,'legacy '+k)
                batch = t['batch']
            else:
                need(t['expected_write']==pred and Decimal(t['expected_L1'])==loss and
                     Decimal(t['expected_old4'])==old and old<loss,'boundary '+k)
                batch = 'boundary'
            result.append(dict(batch=batch,token=k,M=m,n_logw=len(r['logw']),status=r['status'],
                               truth_0_healthy=y,write=pred,d_hat='%.2f'%r['d_hat'],
                               old_four=f'{old:.2f}',L1=f'{loss:.2f}',delta=f'{loss-old:.2f}'))
    count = Counter(x['batch'] for x in result)
    need(count=={'original':16,'stress':15,'boundary':6},'strata')
    report = dict(version='1.2',receipt=PIN,rows_by_batch=dict(count),prior_changed=0,
                  prior_failed=[x['token'] for x in result if x['status']=='failed'],
                  prior_over_budget=[x['token'] for x in result if x['status']=='over_budget'],
                  boundary_old_undercount=6,rejections_separate=bad)
    buf = io.StringIO(newline='')
    wr = csv.DictWriter(buf,fieldnames=list(result[0]),lineterminator='\n')
    wr.writeheader()
    wr.writerows(result)
    for name,data in [('fixture_scored.csv',buf.getvalue().encode('utf-8-sig')),
                      ('checks.json',(json.dumps(report,indent=2)+'\n').encode())]:
        out = E/name
        if sys.argv[1:]==['--build'] and not out.exists():
            with out.open('xb') as f:
                f.write(data)
        need(out.read_bytes()==data,'result mismatch '+name)
    print('PASS L1',dict(count),'unchanged 31, boundary 6, rejected',len(bad))

if __name__=='__main__':
    main()
