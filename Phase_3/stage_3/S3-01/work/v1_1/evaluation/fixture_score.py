"""Synthetic evaluation side. Verify sealed predictions before joining any label."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv, io, json, math, sys
D = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(D))
from rules import validate, require, groups_and_score

PIN = '8c8437272a076dfe5065cfad90ab154abba85529a51d0615a8ea9baf79e7d720'
buf = (D/'fixture_submission.json').read_bytes()
require(sha256(buf).hexdigest()==PIN and (D/'fixture.sha256').read_text().split()==[PIN,'fixture_submission.json'], 'receipt')
pred = json.loads(buf)
by = {r['token']:r for r in pred}
require(len(by)==len(pred)==31, 'duplicate or missing record')
for r in pred:
    validate(r)

# Deliberate invalid proposals in memory only. Reject them even with the receipt check bypassed.
refused = {}
def expect_rejection(name, fn, obj):
    try:
        fn(obj)
    except ValueError as e:
        refused[name] = str(e)
    else:
        raise ValueError('accepted '+name)

for token, change in {
    'b':dict(write=1,d_hat=.15), 'a':dict(write=1,d_hat=.15),
    'g':dict(write=1,d_hat=.15), 'n':dict(write=1,d_hat=.15),
    'f':dict(write=1,d_hat=.15), 'm':dict(write=1,d_hat=.15),
    'k':dict(write=2), 'c':dict(d_hat=.15), 'j':dict(issued=[1,1,3]),
    'd':dict(issued=[1,2,5]), 'top3':dict(first=1), 'over_pre':dict(alarm=False),
    'lost_alarm':dict(pre=None), 'over_true':dict(alarm=None), 'tiny':dict(score=-math.inf),
    'zero_all':dict(alarm=False), 'mech_yes':dict(d_hat=math.nan)
}.items():
    expect_rejection(token,validate,dict(by[token],**change))
for x in (math.nan, math.inf):
    expect_rejection(str(x),groups_and_score,[0.,x])

# New rule vs maximum-anchor on the same sorted inputs, plus independent boundary checks.
v = by['chain']['logw']
anchor = []
for i,x in enumerate(v,1):
    if not anchor or v[anchor[-1][0]-1]-x>1e-12:
        anchor.append([])
    anchor[-1].append(i)
require(anchor==[[1,2],[3,4]] and by['chain']['groups']==[[1,2,3,4]],'chain')
require(all(by[k]['issued']==[] and by[k]['alarm'] is True for k in ['chain','c','e','g','n','lost_rank','over_true']), 'retained')
require(by['zeros']['issued']==[1] and by['zeros']['write'] is None and by['cross34']['write']==1,'leading member')
require(by['top3']['issued']==[1,2,3] and by['top3']['first'] is None and by['cross34']['issued']==[1,2], 'ties')
require(by['zeros']['groups']==[[1],[2,3,4]] and by['zero_all']['pre'] is None, 'zeros')
require(math.exp(-801)==0. and -801<by['tiny']['score']<-800 and by['tiny']['alarm'], 'underflow')
require(not by['exact0']['alarm'] and by['exact0']['score']==0. and by['m']['write'] is None, 'equality')
require([by['over_'+k]['alarm'] for k in ['pre','during','post','true']]==[None,None,False,True], 'stage')
require(groups_and_score([0.,-1e-12])[0]==[[1,2]] and
        groups_and_score([0.,math.nextafter(-1e-12,-math.inf)])[0]==[[1],[2]],'edge')
# Evaluation-only labels. Additional mechanism labels are artificial, including f.
old = list(csv.DictReader((D.parent/'evaluation'/'fixture_scored.csv').read_text(encoding='utf-8-sig').splitlines()))
original = dict(zip('abcdefghijklmnop',[1,2,1,3,0,1,1,0,0,3,1,0,1,1,2,1]))
stress = dict(chain=1,top3=2,cross34=3,tiny=1,zeros=2,zero_all=0,exact0=1,
              over_pre=0,over_during=0,over_post=0,over_true=0,lost_rank=1,lost_alarm=1,
              mech_yes=1,mech_no=1)
mech = {'f':'B','mech_yes':'B','mech_no':'B'}
require(set(original).isdisjoint(stress) and set(by)==set(original)|set(stress),'keys')
out = []
summary = {}
def bit(x):
    return '?' if x is None else str(int(x))
for batch, truth in [('original',original),('stress',stress)]:
    cross, c = Counter(), Counter()
    for k,y in truth.items():
        r = by[k]
        alarm, pre, z, w = (r[a] for a in ('alarm','pre','issued','write'))
        p = 'NA' if not y else bit(None if pre is None else y in pre)
        hit = bool(y and alarm is True and y in z)
        one = bool(hit and r['first']==y)
        update = 'right' if w==y else 'wrong' if w else 'none'
        if y:
            cross[bit(alarm)+p]+=1
            c.update(D=1,R3=int(hit),R1=int(one),**{update:1})
        else:
            c.update(H=1,FP=int(alarm is True),unknown=int(alarm is None),H_write=int(w is not None))
        if r['status'] in ('failed','over_budget'):
            c[r['status']]+=1
        lab = mech.get(k)
        require(bool(lab)==bool(r['mech']), 'mechanism scope')
        refuse = r['mech']=='R'
        joint = lab and one and r['mech']==lab
        loss = sum(abs((.2 if i==y else 0.)-(r['d_hat'] if i==w else 0.)) for i in range(1,5))
        out.append(dict(token=k,true_member0_healthy=y,status=r['status'],alarm=bit(alarm),pre_hit=p,
                        issued='|'.join(map(str,z)) or '-',R3=bit(hit) if y else 'NA',R1=bit(one) if y else 'NA',
                        write=w or '-',L1='%.2f'%loss,batch=batch,stage=r['stage'],raw_alarm=bit(r['raw_alarm']),
                        true_mech=lab or 'NA',mech=r['mech'] or 'NA',mech_refuse=bit(refuse) if lab else 'NA',
                        joint=bit(joint) if lab else 'NA',mech_wrong=bit(not refuse and lab!=r['mech']) if lab else 'NA'))
    require(c['D']==sum(c[k] for k in ('right','wrong','none'))==sum(cross.values()),'denominator')
    summary[batch] = dict(counts=dict(c),alarm_by_pre=dict(cross),H_FP_range=[c['FP'],c['FP']+c['unknown'],c['H']])
require(len(old)==16 and all(all(str(r[k])==v for k,v in prev.items()) for r,prev in zip(out,old)),'original row')
require(summary['original']['counts']==dict(D=12,R3=5,R1=3,H=4,FP=2,unknown=1,H_write=1,failed=2,
                                          over_budget=1,none=9,right=1,wrong=2),'original')
require(summary['original']['alarm_by_pre']=={'11':7,'10':2,'01':2,'??':1},'cross')
require(summary['stress']['counts']==dict(D=10,R3=4,R1=3,H=5,FP=1,unknown=3,H_write=0,
                                          failed=3,over_budget=4,none=7,right=2,wrong=1),'stress')
require(summary['stress']['alarm_by_pre']=={'11':4,'10':3,'01':1,'1?':1,'?1':1}, 'partial')
require([(r['token'],r['R1'],r['joint'],r['mech_refuse'],r['mech_wrong']) for r in out if r['joint']!='NA']
        ==[('f','1','0','1','0'),('mech_yes','1','1','0','0'),('mech_no','1','0','0','1')],'mechanism')
summary.update(pin=PIN,anchor_legacy=anchor,chain_revised=by['chain']['groups'],rejected=refused)
s = io.StringIO(newline='')
writer = csv.DictWriter(s,fieldnames=list(out[0]),lineterminator='\n')
writer.writeheader()
writer.writerows(out)
for file,raw in [('fixture_scored.csv',s.getvalue().encode('utf-8-sig')),
                 ('checks.json',(json.dumps(summary,indent=2)+'\n').encode())]:
    path = Path(__file__).with_name(file)
    if not path.exists() and '--build' in sys.argv:
        with path.open('xb') as f:
            f.write(raw)
    require(path.read_bytes()==raw,'score mismatch '+file)
print('PASS 16 unchanged, 15 stress,',len(refused),'rejected',summary['stress'])
