"""Read the open, fabricated v1.0 predictions only. No labels or prior scores."""
import json, math, sys
from hashlib import sha256
from pathlib import Path
from rules import decide, validate, require

D = Path(__file__).resolve().parent
old = (D.parent/'fixture_submission.json').read_bytes()
require(sha256(old).hexdigest()=='dbcbf157de0a3db1cd2234792625a9068167947df40a355eeedad734d1e60db9','old fixture')
rows = []
for r in json.loads(old):
    w, status = r['weights'], r['status']
    stage = {'over_budget':'post','failed':'pre'}.get(status,'none')
    row = decide(r['token'], [math.log(x) for x in w], status, stage,
                 'R' if status=='mech_R' else None, weights=w)
    for k in ('alarm','first','issued','write','d_hat','pre'):
        require(row[k]==r[k] or (k=='pre' and not w and row[k] is None and r[k]==[]), k)
    rows.append(row)

def extra(token, logs, status='ok', stage='none', **kwargs):
    rows.append(decide(token,logs,status,stage,cuts=kwargs.pop('cuts',[0.,1.]),**kwargs))

lo = [-3.,-4.,-5.,-6.]
hi = [5.,4.,3.,2.]
extra('chain', [10-i*8e-13 for i in range(4)])
extra('top3', [3.,3.,3.])
extra('cross34', [6.,5.,4.,4.-8e-13,1.])
extra('tiny', [-801.,-802.,-803.,-804.], cuts=[-802.,-800.])
extra('zeros', [1.,'-inf','-inf','-inf'])
extra('zero_all', ['-inf']*4,'failed','pre')
extra('exact0', [0.,'-inf','-inf','-inf'])
extra('over_pre',lo,'over_budget','pre')
extra('over_during',lo,'over_budget','during')
extra('over_post',lo,'over_budget','post')
extra('over_true',hi,'over_budget','during')
extra('lost_rank',[],'failed','post',partial='retained_true')
extra('lost_alarm',hi,'failed','during',partial='lost_alarm')
extra('mech_yes',hi,mech='B')
extra('mech_no',hi,mech='M')

for r in rows:
    validate(r)
require(len(rows)==len({r['token'] for r in rows})==31,'roster')
data = (json.dumps(rows,allow_nan=False,indent=2)+'\n').encode()
digest = sha256(data).hexdigest()
for name, buf in [('fixture_submission.json',data),('fixture.sha256',(digest+'  fixture_submission.json\n').encode())]:
    p = D/name
    if '--build' in sys.argv and not p.exists():
        with p.open('xb') as f:
            f.write(buf)
    require(p.read_bytes()==buf, 'frozen file '+name)
print('SUBMISSION',len(rows),digest)
