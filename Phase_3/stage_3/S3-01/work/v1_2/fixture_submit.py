"""Freeze the synthetic roster and six new predictions. This side has no labels."""
from hashlib import sha256
import json
from pathlib import Path
import sys

D = Path(__file__).resolve().parent
OLD = D.parent / 'v1_1'
RULES = '24c545771eb160aa3b38d1e3eaeb50d34b3b6a68018b3613a7b4fffe7b26a8b0'
PRIOR = '8c8437272a076dfe5065cfad90ab154abba85529a51d0615a8ea9baf79e7d720'

# Original synthetic domain, independent of the observed lengths or the write.
PRIOR_M = dict.fromkeys(list('abcdefghijklmnop') + [
    'chain','tiny','zeros','zero_all','exact0','over_pre','over_during',
    'over_post','over_true','lost_rank','lost_alarm','mech_yes','mech_no'], 4)
PRIOR_M.update(top3=3, cross34=5)
# B01 repeats the nominal input of cross34. Cases with the same predictions
# intentionally share all candidate inputs. No answer or prior score is read.
LAST = [5., 4., 3., 2., 6.]
CASES = {
    'B01': (5, [6., 5., 4., 4.-8e-13, 1.]),
    'B02': (5, LAST),
    'B03': (5, LAST),
    'B04': (5, [-3., -4., -5., -6., -7.]),
    'B05': (5, LAST),
    'B06': (7, [7., 6., 5., 4., 3., 2., 8.]),
}

def freeze(create=False):
    if sha256((OLD/'rules.py').read_bytes()).hexdigest() != RULES:
        raise ValueError('rule version')
    sys.path.insert(0, str(OLD))
    from rules import decide, validate
    rows = []
    for token, (m, values) in CASES.items():
        if len(values) != m:
            raise ValueError('input size '+token)
        r = decide(token, values, cuts=[0., 1.])
        validate(r)
        rows.append(r)
    data = dict(prior_sha256=PRIOR, rules_sha256=RULES, prior_M=PRIOR_M,
                new_M={k:v[0] for k,v in CASES.items()}, predictions=rows)
    raw = (json.dumps(data, indent=2, allow_nan=False)+'\n').encode()
    pin = sha256(raw).hexdigest()
    receipt = (pin+'  fixture_submission.json\n').encode()
    for name, body in [('fixture_submission.json', raw), ('fixture.sha256', receipt)]:
        dest = D/name
        if create and not dest.exists():
            with dest.open('xb') as dst:
                dst.write(body)
        if dest.read_bytes()!=body:
            raise ValueError('frozen file differs: '+name)
    print('Frozen domain / predictions',len(PRIOR_M),len(rows),pin)

if __name__=='__main__':
    freeze(sys.argv[1:]==['--build'])
