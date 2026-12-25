"""Independent recount from the revision submission; check the reviewer tables and tail keys."""
import csv,math,io,hashlib,json
from pathlib import Path
from collections import defaultdict,Counter
R=Path(__file__).resolve().parent
P=R/'logs/pre_alarm_fix';V=R.parent/'T05b_Review'
exec((R/'auxiliary.py').read_bytes())
inputs=['truth.csv','submitted.csv','results.csv','alarm_changes.csv','support_miss.csv','heldback.csv','issued.csv','bounds.csv',
    P/'results.csv',V/'audit_summary.json',V/'recomputed_main_table.csv',V/'review.md']
output=['recount.csv','tail_keys.csv','review_check.json']
start_audit('crosscheck',R,inputs,output)
def read(name):
    with (R/name).open(encoding='utf8',newline='') as stream:return list(csv.DictReader(stream))
def store(name,data):
    p=R/name
    if p.exists():assert p.read_bytes()==data,name
    else:
        with p.open('xb') as stream:stream.write(data)
def table(name,v):
    b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=list(v[0]));w.writeheader();w.writerows(v)
    store(name,b.getvalue().encode())
def by_method(rows):return {(q['layout'],q['method']):q for q in rows}
original=by_method(read(P/'results.csv'))
reviewed=by_method(read(V/'recomputed_main_table.csv'))
result=by_method(read('results.csv'))
assert len(result)==34 and original.keys()==reviewed.keys()==result.keys()
def same(x,y):
    if str(x)==str(y):return True
    try:return math.isclose(float(x),float(y),abs_tol=1e-12,rel_tol=1e-12)
    except ValueError:return False
for k,v in reviewed.items():
    for field,value in v.items():
        assert same(value,original[k][field]),(k,field,value,original[k][field])
correction=json.loads((V/'audit_summary.json').read_bytes())['pipeline_tables_and_contradictions']['screen_exhausted_audit']
t={v['id']:v for v in read('truth.csv')}
rows=defaultdict(dict)
for v in read('submitted.csv'):
    k=v['layout'],v['method'];i=v['id']
    if k[1]=='known_node' and t[i]['known']=='0':continue
    assert i not in rows[k]
    rows[k][i]=v
out=[]
for (l,m),v in rows.items():
    totals=Counter();conf=Counter()
    assert len(v)==(128 if m=='known_node' else 1344)
    for i,r in v.items():
        true=t[i];h=true['mech']=='H';a=int(r['alarm'])
        hit=bool(not h and a and not int(r['locref']) and true['member'] in r['top'].split('|'))
        first=hit and r['first']==true['member']
        conf[true['mech'],r['pred']]+=1
        totals.update(dict(healthy=h,targets=not h,false_alarm=h and a,damaged_alarm=not h and a,hit3=hit,hit1=first,
            joint3=hit and true['mech']==r['pred'],joint1=first and true['mech']==r['pred'],
            loc_reject=int(r['locref']),mech_reject=r['pred']=='R',all_reads=4*int(l)+int(r['reads'])))
    totals['macro_f1']=sum(2*conf[c,c]/sum(n*((x==c)+(y==c))for (x,y),n in conf.items()) for c in ['H','M','B','BM'])/4
    totals['post_alarm_top3']=totals['hit3']/totals['damaged_alarm']
    for field,value in totals.items():assert same(value,result[l,m][field]),(l,m,field)
    analysis=correction.get(l+'_'+m)
    if analysis:
        for field in ('false_alarm','damaged_alarm','post_alarm_top3'):
            assert same(totals[field],analysis['ruleB_'+field])
        for role in ('healthy','target'):
            ids={int(i) for i,r in v.items() if r['status']=='screen_exhausted' and (t[i]['mech']=='H')==(role=='healthy')}
            # independent_audit.py line 748 saves the first 15 target ids only.
            assert len(ids)==analysis['se_'+role+'_count']
            assert (sorted(ids)[:15] if role=='target' else sorted(ids))==analysis['se_'+role+'_ids']
    out.append(dict(layout=l,method=m,**totals))
table('recount.csv',out)
def key(r):return r['id'],r['member']
bounds={v['member']:v for v in read('bounds.csv') if v['mech']=='H'}
issued={key(v):v for v in read('issued.csv')}
roles={key(v):v['role'] for v in read('heldback.csv')}
miss=defaultdict(list)
for r in read('support_miss.csv'):miss[key(r)].append(r)
tail=[];expected=Counter()
for k,role in roles.items():
    b=bounds[k[1]];v=issued[k]
    y=float(b['Yhi'])+float(b['pad_Y']);g=float(b['Ghi'])+float(b['pad_G'])
    if role!='self':
        expected['Y']+=math.exp(-.5*(y/.05)**2)
        expected['G']+=math.exp(-(g/.05)**2)
    if k not in miss:continue
    assert role!='self'
    over_y=float(v['Y'])>y;over_g=float(v['G'])>g
    if miss[k][0]['status']=='outside':
        assert all((over_g if r['method'].endswith('_G') else over_y) for r in miss[k])
    tail.append(dict(id=k[0],member=k[1],role=role,status=miss[k][0]['status'],reused_rows=len(miss[k]),Y=v['Y'],Ylimit=y,Yover=int(over_y),G=v['G'],Glimit=g,Gover=int(over_g)))
table('tail_keys.csv',tail)
report=dict(reviewer_hash={v.name:hashlib.sha256(v.read_bytes()).hexdigest() for v in inputs if isinstance(v,Path) and v.parent==V},
    original_rows=len(original),recount_rows=len(out),scored=sum(len(v)for v in rows.values()),matched_corrected_methods=len(correction),
    support_keys=len(tail),outside_keys=sum(q['status']=='outside'for q in tail),straight_keys=sum(v!='self'for v in roles.values()),
    Youtside=sum(q['Yover']for q in tail),Goutside=sum(q['Gover']for q in tail),both=sum(q['Yover']*q['Gover']for q in tail),
    expected_straight_keys=expected)
store('review_check.json',(json.dumps(report,indent=2)+'\n').encode())
print(report)
