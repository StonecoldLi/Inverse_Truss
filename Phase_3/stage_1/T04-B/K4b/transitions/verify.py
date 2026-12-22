"""Executor cross-check of paired changes from frozen case tables; Python 3.9+, standard library."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,hashlib,sys,os,datetime,io,json,math,time,threading,traceback
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
begin=time.perf_counter()
cpu=time.process_time()
clock=datetime.datetime.now().astimezone()
D=Path(__file__).resolve().parent
B=D.parent.parent
A=B/'revision'
assert B.name=='T04-B' and D.name=='transitions' and D.parent.name=='K4b'
inputs=['cases.csv','revision/scale/cases.csv','revision/scale/paired.csv','revision/refusal/decisions.csv',
        'revision/refusal/paired.csv']+[f'revision/scale/cuts{i}.csv' for i in range(3)]
manifests={'manifest.csv':'ff32ab5105fcecef46ac28d8ab1aa9e7d27865bb1658693d9a3556147b99cc8c',
           'revision/manifest.csv':'e86252e04d062c980ca22e9c253ddd1683c7c017358a6dd480054e371fcd9c21'}
log=D/('receipt_'+clock.strftime('%Y%m%d_%H%M%S_%f')+'.json')
outputs={D/p for p in ['flows.csv','changed.csv','checks.json']}|{log}
allowed={B/p for p in inputs+list(manifests)}|outputs|{D/'verify.py',D/'plan.md'}
events=[]
def guard(ev,args):
    if ev!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if B.parents[2] not in p.parents:return
    write=bool(args[2] & (os.O_WRONLY|os.O_RDWR|os.O_APPEND|os.O_CREAT|os.O_TRUNC))
    ok=p in (outputs if write else allowed)
    events.append([p.relative_to(B.parents[2]).as_posix(),'w' if write else 'r',ok])
    if not ok:raise PermissionError(p)
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as h:yield from csv.DictReader(h)
def put(p,b):
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
def save(p,d):put(p,(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def table(name,x):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(x[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(x)
    put(D/name,s.getvalue().encode())
def key(r):return (r['condition'],r['g'],r['row'])
def almost(a,b):
    assert abs(float(a)-float(b))<=1e-9,(a,b)
def values(r,alarm,issue):
    members={k:float(v) for k,v in ((r['member'],r['d']),(r['member2'],r['d2'])) if k}
    picked=r['first'] if issue else ''
    show=set(r['top'].split('|')) if issue else set()
    hit=bool(issue and members.keys()=={picked})
    found=bool(members and members.keys()<=show)
    wrong=bool(issue and picked not in members)
    estimate={picked:float(r['rate'])} if issue else {}
    l1=sum(abs(members.get(k,0)-estimate.get(k,0)) for k in sorted(members.keys()|estimate.keys()))
    return dict(alarm=int(alarm),issued=int(issue),refusal=int(alarm and not issue),wrong=int(wrong),
                hit=int(hit),top_hit=int(found),recovered=len(show&members.keys()),extra=len(show-members.keys()),l1=l1,
                other_top=int(wrong and found and len(members)==1),outside=int(wrong and not found and len(members)==1))
def main():
    hashes={}
    for p,digest in manifests.items():
        assert sha(B/p)==digest
        for r in rows(B/p):
            k=((B/p).parent/r['path']).relative_to(B).as_posix()
            if k in inputs:
                assert sha(B/k)==r['sha256']
                hashes[k]=r['sha256']
    assert set(hashes)==set(inputs)
    cases={key(r):r for r in rows(B/'cases.csv')}
    assert len(cases)==7200
    conditions={r['condition'] for r in cases.values()}
    assert len(conditions)==6
    base={(c,g,i,p) for c,g,i in cases for p in (['frozen'] if c=='geo10' else ['frozen','matched'])}
    assert len(base)==13200
    slopes={}
    cuts={}
    def adjusted(r,m,f):
        return float(r['score'])-slopes[m,f]*math.log(int(r['candidates']))
    for f in range(3):
        fit=defaultdict(list)
        for r in cases.values():
            if r['scope']=='healthy' and r['condition']=='geo10' and int(r['fold'])==(f+2)%3:
                fit[(r['g'],int(r['candidates']))].append(float(r['score']))
        assert len(fit)==10 and all(len(l)==12 for l in fit.values())
        xy=[(math.log(m),math.fsum(h)/12) for (_,m),h in fit.items()]
        dx=math.fsum(a for a,b in xy)/10
        dy=math.fsum(b for a,b in xy)/10
        slopes['fitMean',f]=math.fsum((a-dx)*(b-dy) for a,b in xy)/math.fsum((a-dx)**2 for a,b in xy)
        slopes['log15',f]=1.5
        slopes['base',f]=0.
        for r in rows(A/f'scale/cuts{f}.csv'):
            c,m=r['condition'],r['method']
            assert int(r['fold'])==f and int(r['rank'])==115
            almost(slopes[m,f],r['c'])
            h=sorted((adjusted(t,m,f),t['g'],t['row']) for t in cases.values() if t['condition']==c
                     and int(t['fold'])==(f+1)%3 and t['scope']=='healthy')
            assert len(h)==120 and h[114][1:]==(r['at_g'],r['at_row'])
            cuts[c,m,f]=h[114][0]
            almost(r['cut'],cuts[c,m,f])
    assert len(cuts)==54
    groups=defaultdict(Counter)
    changed=[]
    seen=set()
    def incr(z,old,new):
        z['n']+=1
        for k in old:
            if k in ['extra','recovered','l1']:continue
            z[k+'_pre']+=old[k]
            z[k+'_post']+=new[k]
            z[k+'_in']+=int(old[k]<new[k])
            z[k+'_out']+=int(old[k]>new[k])
    for isgate in [False,True]:
        for r in rows(A/('refusal/decisions.csv' if isgate else 'scale/cases.csv')):
            c,g,i=key(r)
            t=cases[c,g,i]
            f=int(t['fold'])
            s=t['scope']
            assert s==r['scope'] and not int(t['failed']) and t['first']==t['top'].split('|')[0] and int(t['group_n'])==1
            m='half' if isgate else r['method']
            policy=r['policy'] if isgate else {'clean':'frozen','matched':'matched'}[r['threshold']]
            pre='' if policy=='frozen' else 'matched_'
            k=(c,g,i,policy,m)
            assert k not in seen
            seen.add(k)
            source='geo10' if policy=='frozen' else c
            def decide(method):
                threshold=cuts[source,method,f]
                value=adjusted(t,method,f)
                alert=(value>threshold and int(t['tol_ok'])==1)
                issue=alert and float(t['cal_in'])>=float(t['q_cut'])
                return alert,issue
            old=values(t,*decide('base'))
            for col,v in old.items():
                if col not in ['other_top','outside']:almost(v,t[pre+col])
            almost(cuts[source,'base',f],t[pre+'cut'])
            if isgate:
                almost(t['raw_in'],r['q'])
                new=values(t,old['alarm'],old['issued'] and float(t['raw_in'])>.5)
                assert old['alarm']==new['alarm']==int(r['alarm'])
            else:
                almost(adjusted(t,m,f),r['adjusted'])
                almost(cuts[source,m,f],r['cut'])
                assert r['top']==t['top'] and r['first']==t['first'] and r['member']==t['member']
                new=values(t,*decide(m))
            for code,d in [(('old_' if isgate else 'base_'),old),('',new)]:
                for col,v in d.items():
                    if col in ('other_top','outside'):continue
                    field=code+('l1_sum' if not isgate and col=='l1' else col)
                    if isgate and code and col in ('alarm','refusal'):continue
                    if r[field]=='':assert v==0
                    else:almost(r[field],v)
            strata=['all']
            if c=='geo10':
                if s=='healthy':strata.append(t['scale'])
                if s in ('primary','strong'):
                    strata.extend(['d'+str(round(float(t['d'])*100)),'design'+t['design']])
            for a in strata:incr(groups[c,policy,m,s,a],old,new)
            if new['issued']!=old['issued'] or new['alarm']!=old['alarm']:
                tag='primary' if s=='primary' else s
                target=old if old['issued'] else new
                category=('healthy' if s=='healthy' else 'pair' if s=='pair' else
                          'first' if target['hit'] else 'other_top' if target['other_top'] else 'outside')
                changed.append(dict(condition=c,g=g,row=i,policy=policy,method=m,scope=tag,scale=t['scale'],design=t['design'],
                                    d=t['d'],member=t['member'],member2=t['member2'],top=t['top'],category=category,
                                    alert_pre=old['alarm'],alert_post=new['alarm'],issued_pre=old['issued'],issued_post=new['issued'],
                                    L1_pre=old['l1'],L1_post=new['l1']))
    assert seen=={(*v,m) for v in base for m in ['log15','fitMean','half']}
    checks=Counter()
    for gate in [False,True]:
        for p in rows(A/('refusal/paired.csv' if gate else 'scale/paired.csv')):
            c=p['condition']
            scale=p.get('scale','all')
            scope=p.get('scope',p.get('band'))
            if scope not in ('healthy','primary','strong','pair'):continue
            if gate:
                policy=p['policy']
                col=p['metric']
                if col not in ('wrong','issued','hit','top_hit'):continue
                m='half'
                before,after,plus,minus='before','after','increased','decreased'
            else:
                policy={'clean':'frozen','matched':'matched'}[p['threshold']]
                m=p['method']
                col={'alarm_rate':'alarm','wrong_rate':'wrong','effective':'top_hit','first_rate':'hit','refusal_rate':'refusal'}.get(p['metric'])
                if not col:continue
                if scale!='all' and (scope!='healthy' or c!='geo10'):continue
                before,after,plus,minus='base','new','gains','losses'
            v=groups[c,policy,m,scope,scale]
            n=v['n']
            assert n==int(p.get('denom',p.get('n')))
            almost(v[col+'_pre']/n,p[before])
            almost(v[col+'_post']/n,p[after])
            assert v[col+'_in']==int(p[plus]) and v[col+'_out']==int(p[minus])
            checks[m]+=1
    summary=[]
    for (c,policy,m,s,a),z in groups.items():
        output=dict(condition=c,policy=policy,method=m,scope=s,stratum=a,n=z['n'])
        for col in ('alarm','issued','wrong','hit','top_hit','other_top','outside'):
            applicable=not ((s=='healthy' and col=='top_hit') or (s in ('healthy','pair') and col in ('hit','other_top','outside')))
            assert z[col+'_post']-z[col+'_pre']==z[col+'_in']-z[col+'_out']
            for flag in ('pre','post','in','out'):
                if col in ('other_top','outside') and flag in ('pre','post'):continue
                output[col+'_'+flag]=z[col+'_'+flag] if applicable else ''
        if s in ('primary','strong'):
            for tag in ('in','out'):
                assert z['issued_'+tag]==z['hit_'+tag]+z['wrong_'+tag]
                assert z['top_hit_'+tag]==z['hit_'+tag]+z['other_top_'+tag]
                assert z['wrong_'+tag]==z['other_top_'+tag]+z['outside_'+tag]
        summary.append(output)
    table('flows.csv',summary)
    table('changed.csv',changed)
    info=dict(inputs=hashes,manifest=manifests,code=sha(D/'verify.py'),plan=sha(D/'plan.md'),arms=len(seen),
              original_rows=len(cases),cuts=len(cuts),paired_columns_checked=dict(checks),
              summaries=len(summary),changed_keys=len(changed),checked_examples=dict(Counter(r['category'] for r in changed)),
              outputs={s:sha(D/s) for s in ['flows.csv','changed.csv']},mismatches=0)
    save(D/'checks.json',info)
    print({k:info[k] for k in ['arms','cuts','paired_columns_checked','summaries','changed_keys','mismatches']})
error=None
try:
    assert threading.active_count()==1
    main()
except BaseException:
    error=traceback.format_exc()
    raise
finally:
    save(log,dict(start=clock.isoformat(),python=sys.version,command=[sys.executable,'-I','-B']+sys.argv,source=sha(D/'verify.py'),
                  elapsed_s=time.perf_counter()-begin,cpu_s=time.process_time()-cpu,threads=threading.active_count(),
                  events=events,denied=sum(not e[-1] for e in events),error=error))
