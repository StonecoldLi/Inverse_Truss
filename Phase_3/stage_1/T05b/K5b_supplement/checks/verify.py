"""Post-K5b static executor check, separate implementation. No stage scripts or solves."""
import sys,os,csv,math,json,io,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from itertools import zip_longest
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
D=Path(__file__).resolve().parent
R=D.parents[1];P=R/'logs/pre_alarm_fix';K=R.parent/'T05b_Review_KR'
assert R.name=='T05b' and D==R/'K5b_supplement/checks'
files={'receipt.json','paired_groups.csv','changes.csv','mechanism.csv','lost_joint.csv'}
def guard(e,args):
    if e!='open' or not isinstance(args[0],(bytes,str,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0]))).resolve()
    wr=bool(args[2]&(os.O_RDWR|os.O_WRONLY|os.O_APPEND|os.O_CREAT|os.O_TRUNC))
    if wr:ok=p.parent==D and p.name in files
    else:ok=p.is_relative_to(R) or p in [K/'decision.md',K/'evidence.md']
    if not ok and (wr or p.is_relative_to(R.parents[2])):raise PermissionError(p)
sys.addaudithook(guard)
def save(name,data):
    if (D/name).exists():assert (D/name).read_bytes()==data,name
    else:
        with (D/name).open('xb')as f:f.write(data)
def table(name,v):
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=list(v[0]));w.writeheader();w.writerows(v);save(name,s.getvalue().encode())
def rows(name,root=R):
    with (root/(name+'.csv')).open(encoding='utf8',newline='') as f:yield from csv.DictReader(f)
def sha(p):
    a=hashlib.sha256()
    with p.open('rb')as f:
        for block in iter(lambda:f.read(1048576),b''):a.update(block)
    return a.hexdigest()
def check(r,/,**expect):
    for k,v in expect.items():
        if isinstance(v,float):assert math.isclose(float(r[k]),v,abs_tol=1e-13,rel_tol=1e-12),(k,r[k],v)
        else:assert r[k]==str(v),(k,r[k],v)
def idx(data,key):
    a={}
    for r in data:
        k=key(r);assert k not in a,k;a[k]=r
    return a
def inv(root,name,n):
    m=idx(rows(name,root),lambda r:r['path']);assert len(m)==n
    for k,v in m.items():
        path=root/k;assert path.resolve().is_relative_to(root)
        check(v,bytes=path.stat().st_size,sha256=sha(path))
    return m
m0=inv(P,'manifest',87);m1=inv(R,'manifest',97);inv(R,'exploration_manifest',20)
assert set(m0)<=set(m1)
assert sha(P/'manifest.csv')=='afe1d399e33c6478745fc55096f8823e2b5fa73248af9f8109018ac9a7806c29'
assert sha(R/'manifest.csv')=='48f1e9c44994c9aab140e33e2e58850896053e7559411b932c237e341195c045'
mutated=sorted(k for k in m0 if m1[k]!=m0[k])
assert set(mutated)==set('audit.json audit.py cost.csv dashboard.html dashboard.py failure_counts.csv failures.csv hard_scores.csv infer.py known_subset.csv operations.md paired.csv README.md replay.ps1 results.csv score_method.md scored.csv stages.csv stratified.csv submission.json submitted.csv third.csv third.json third_summary.csv timing.py'.split())
report=dict(source_hashes={p.name:sha(p)for p in [K/'decision.md',K/'evidence.md',D/'verify.py']},manifest_verified=[87,97,20],changed_paths=mutated)
case=lambda r:(r['layout'],r['method'],r['id'])
method=lambda r:(r['layout'],r['method'])
def compare(name,possible):
    fields=Counter();n=0
    for old,new in zip_longest(rows(name,P),rows(name)):
        assert old and new and old.keys()==new.keys()
        diff={k for k in old if old[k]!=new[k]}
        assert diff<=set(possible.split()),(name,diff)
        fields.update(diff);n+=1
        yield old,new,diff
    report[name]=dict(rows=n,difference_by_field=dict(sorted(fields.items())))
truth=idx(rows('truth'),lambda v:v['id'])
cand=idx(rows('candidates'),lambda v:(v['layout'],v['known'],v['id']))
T={i for i,v in truth.items() if v['known']=='1'}
assert len(truth)==1344 and len(T)==128
changes={};sc=defaultdict(dict);classes=('H','M','B','BM')
seen=set()
for a,b,diff in compare('submitted','alarm'):
    l,m,i=k=case(b);assert k not in seen;seen.add(k)
    c=cand[l,str(int(m=='known_node')),i]
    assert int(c['alarm'])<=int(b['alarm'])
    t=truth[i];j=t['member']
    if diff:
        check(a,alarm=0);check(c,alarm=1)
        check(b,alarm=1,top='',first=0,pred='R',locref=1,d='',r='',status='screen_exhausted',excluded=c['top'])
        changes[k]=dict(layout=l,method=m,id=i,truth=t['mech'],member=j,excluded=c['top'],score=c['best'],threshold=c['threshold'])
    if m=='known_node' and i not in T:continue
    alarm=int(b['alarm']);pred=b['pred'];h=int(j=='0')
    target=1-h;top=b['top'].split('|')if b['top'] else []
    assert len(set(top))==len(top)<=3
    hit=int(target and alarm and not int(b['locref']) and j in top);first=int(hit and j==b['first'])
    ok=int(t['mech']==pred)
    sc[l,m][i]=dict(id=i,healthy=h,target=target,alarm=alarm,false_alarm=h*alarm,damaged_alarm=target*alarm,
        screened=int(target and j in c['top'].split('|')),hit3=hit,hit1=first,joint3=hit*ok,joint1=first*ok,
        loc_reject=int(b['locref']),mech_reject=int(pred=='R'),class_hit=ok,reads=int(b['reads']),predicted=pred)
assert len(seen)==45696 and len(changes)==68 and len(sc)==34
probes=defaultdict(list)
for q in rows('probes'):
    if case(q) in changes:
        check(q,status='unaffected',support=0)
        probes[case(q)].append(q['member'])
for k,v in changes.items():assert len(probes[k])==3 and '|'.join(probes[k])==v['excluded']
table('changes.csv',list(changes.values()))
report.update(distinct_ids=len({k[2]for k in changes}),probe_checks=sum(map(len,probes.values())),health_changes=sum(q['truth']=='H'for q in changes.values()))
assert report['distinct_ids']==37 and report['health_changes']==19
seen=set()
for a,b,d in compare('scored','alarm false_alarm'):
    k=case(b);assert k not in seen;seen.add(k)
    r=sc[method(b)][b['id']]
    assert bool(d)==(k in changes)
    check(b,**{f:r[f] for f in r if f in b})
assert len(seen)==sum(map(len,sc.values()))==43264
def frac(x,n):return x/n if n else ''
def metrics(v):
    total=lambda k:sum(r[k]for r in v)
    h=total('healthy');t=len(v)-h;tp=total('damaged_alarm');fp=total('false_alarm');hit=total('hit3')
    return dict(healthy=h,targets=t,damaged_alarm=tp,missed_alarm=t-tp,false_alarm=fp,FPR=frac(fp,h),TPR=frac(tp,t),
        post_alarm_top3=frac(hit,tp),hit3=hit,top3=frac(hit,t),local_total=total('reads'),
        **{k:total(k)for k in 'hit1 joint3 joint1 screened loc_reject mech_reject class_hit'.split()})
allowed='false_alarm FPR damaged_alarm missed_alarm TPR post_alarm_top3'
for a,b,d in compare('results',allowed):
    l,m=method(b);v=sc[l,m];assert set(v)==(T if m=='known_node' else set(truth))
    counts=metrics(list(v.values()))
    cm=Counter((truth[i]['mech'],q['predicted'])for i,q in v.items())
    f=sum(2*cm[g,g]/sum(n*((i==g)+(j==g)) for (i,j),n in cm.items())for g in classes)/4
    check(b,**counts,macro_f1=f,node_reads=4*int(l),all_reads=counts['local_total']+4*int(l)*len(v))
for a,b,d in compare('known_subset','false_alarm alarm'):
    v=[sc[method(b)][i]for i in T];counts=metrics(v)
    check(b,alarm=sum(r['alarm']for r in v),**{k:counts[k]for k in counts if k in b})
for a,b,d in compare('paired','lost both1 net net_rate'):
    l,m=method(b);event=b['event'];v=sc[l,m];w=sc[l,b['baseline']]
    use=[i for i in v if (v[i]['healthy'] if event=='false_alarm' else v[i]['target'] if event in ('hit3','hit1','joint3','joint1') else True)]
    p=Counter((w[i][event],v[i][event])for i in use)
    net=p[0,1]-p[1,0]
    check(b,n=len(use),both0=p[0,0],both1=p[1,1],gained=p[0,1],lost=p[1,0],net=net,net_rate=net/len(use),
          local_read_delta=sum(v[i]['reads']-w[i]['reads'] for i in use))
    if d:assert event=='false_alarm'
for a,b,d in compare('stratified',allowed):
    if d:
        facets=b['facet'].split('|')
        def level(i):
            return '|'.join(str(abs(float(truth[i]['r']))) if x=='abs_r' else truth[i][x] for x in facets)
        check(b,**metrics([r for i,r in sc[method(b)].items() if (r['target'] or b['facet']=='mech') and level(i)==b['level']]))
pairs=list(rows('hard_pairs'))
for a,b,d in compare('hard_scores',allowed):
    v=sc[method(b)]
    ids={x[k] for x in pairs if x['scope']==b['scope'] and x['close']>=b['close_only'] and x['id1'] in v and x['id2'] in v for k in ['id1','id2']}
    check(b,**metrics([v[i]for i in ids]))
report['tables_rechecked']='all main / paired / hard / known rows; changed strata only; full changed-field whitelist'
third=defaultdict(list);seen=set()
for a,b,d in compare('third','group'):
    k=case(b);assert k not in seen;seen.add(k)
    q=sc[method(b)][b['id']]
    group='healthy' if q['healthy']else 'hit3' if q['hit3']else 'wrong_location' if q['alarm']else 'missed_alarm'
    check(b,group=group)
    if d:
        assert k in changes;check(a,group='missed_alarm');check(b,group='wrong_location',healthy_fallback=1,result='tie')
    for g in [group,'all']+(['targets'] if q['target']else []):third[method(b),g].append(b)
assert len(seen)==43264 and report['third']['difference_by_field']=={'group':49}
means='total_mm increment_mm total_error_mm increment_error_mm healthy_error_mm delta_mm'
for a,b,d in compare('third_summary','n tie fallback '+means):
    v=third[method(b),b['group']];n=len(v);counts=Counter(x['result']for x in v)
    check(b,n=n,fallback=sum(int(x['healthy_fallback'])for x in v),**{k:counts[k]for k in ('better','tie','worse','failed')},
          **{k:math.fsum(float(x[k])for x in v)/n for k in means.split()})
    if d:assert b['group'] in ('wrong_location','missed_alarm')
del third
def failed(root):
    events=Counter();counts=Counter()
    for b in rows('failures',root):
        k=case(b);s=b['stage'];q=b['reason']
        events[k,s,q,b['detail']]+=1;counts[method(b),s,q]+=1
    assert counts=={(method(v),v['stage'],v['reason']):int(v['n']) for v in rows('failure_counts',root)}
    return events
old=failed(P);new=failed(R)
for k,r in changes.items():
    reason='false_alarm' if r['truth']=='H' else 'alarm_without_hit3'
    if r['truth']!='H':old[k,'final','missed_alarm','screen_exhausted']-=1
    old[k,'final',reason,'screen_exhausted']+=1
assert +old==new and sum(new.values())==223157
report['failure_events']=sum(new.values())
groups=[];mechanisms=[];lost=[]
for l in ['8','72']:
    v=sc[l,'guide_V'];w=sc[l,'node']
    for label in ['all_targets','M','B','BM','weak','lower_same','B_or_BM']:
        def include(i):
            r=truth[i]
            if label=='weak':return r['weak']=='1'
            if label=='lower_same':return r['kind']=='lower_chord' and r['reverse']=='0'
            if label=='B_or_BM':return r['mech'] in ('B','BM')
            return label in ['all_targets',r['mech']]
        ids=[i for i in v if v[i]['target'] and include(i)]
        def count(fn):return sum(int(fn(w[i],v[i]))for i in ids)
        out=dict(layout=l,group=label,targets=len(ids),out_silent=count(lambda a,b:not b['screened'] and not b['alarm']),
            out_wrong=count(lambda a,b:not b['screened'] and b['alarm'] and not b['loc_reject']),
            out_reject=count(lambda a,b:not b['screened'] and b['alarm'] and b['loc_reject']),
            in_silent=count(lambda a,b:b['screened'] and not b['alarm']),hit3=count(lambda a,b:b['hit3']),
            gain=count(lambda a,b:b['hit3'] and not a['hit3']),loss=count(lambda a,b:a['hit3'] and not b['hit3']),
            new_from_no_alarm=count(lambda a,b:b['hit3'] and not a['alarm'] and b['screened']),
            joint3=count(lambda a,b:b['joint3']),joint_gain=count(lambda a,b:b['joint3'] and not a['joint3']),
            joint_loss=count(lambda a,b:a['joint3'] and not b['joint3']))
        assert out['gain']==out['new_from_no_alarm'] and out['loss']==0
        assert sum(out[k] for k in ['out_silent','out_wrong','out_reject','in_silent','hit3'])==len(ids)
        groups.append(out)
    for i,b in v.items():
        if w[i]['joint3'] and not b['joint3']:
            assert b['hit3'] and b['mech_reject'];lost.append(dict(layout=l,id=i,member=truth[i]['member'],truth=truth[i]['mech'],node=w[i]['predicted'],guide=b['predicted']))
        if b['screened'] and not b['alarm']:assert truth[i]['mech']=='M'
    for g in ['M','B','BM','all_targets']:
        ys=Counter(b['predicted']for i,b in v.items()if b['hit3'] and g in [truth[i]['mech'],'all_targets'])
        a=[b for i,b in v.items() if b['hit3'] and g in [truth[i]['mech'],'all_targets']]
        mechanisms.append(dict(layout=l,truth=g,n=len(a),correct=sum(b['joint3']for b in a),joint1=sum(b['joint1']for b in a),**{k:ys[k] for k in ['H','M','B','BM','R']}))
    assert not v['498']['screened']
assert sc['72','guide_V']['1033']['joint3'] and not sc['72','guide_V']['1033']['joint1']
assert sc['72','guide_V']['1031']['hit1'] and sc['72','guide_V']['1031']['mech_reject']
table('paired_groups.csv',groups);table('mechanism.csv',mechanisms);table('lost_joint.csv',lost)
report['outcome']='PASS'
save('receipt.json',(json.dumps(report,indent=2,sort_keys=True)+'\n').encode())
print(report['outcome'],len(changes),len(probes),report['third'],len(lost))
