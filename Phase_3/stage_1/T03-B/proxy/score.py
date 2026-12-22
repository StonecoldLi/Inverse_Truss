"""Open only the development labels after run.py infer has committed predictions."""
import numpy as np
from collections import Counter,defaultdict
import math
from itertools import product
def group(data,key):
    d=defaultdict(list)
    for q in data:d[key(q)].append(q)
    return d
def key(q):return q['g'],q['row']
def values(s):return set(s.split('|'))-{''}
def summarize(meta,t,H):
    n=len(t);alarm=sum(q['alarm'] for q in t);top=sum(q['top_hit'] for q in t)
    hit=sum(q['hit'] for q in t);mae=[q['error'] for q in t if q['hit']]
    den=len(H);fp=sum(q['alarm'] for q in H)
    is_step=t[0]['method'].startswith('D_step')
    screened=t[0]['method'] in ('D_A10_0a','D_A10_B11','D_0a10','D_B1110')
    pair=t[0]['scope']=='pair';issued=[q for q in t if q['issued']]
    l1=sum(q['l1'] for q in t)
    times=np.array([float(q['ms']) for q in t])
    return dict(**meta,graphs=len(set(q['g'] for q in t)),n=n,alarm=alarm,alarm_rate=alarm/n,top_hit=top,top_hit_rate=top/n,
        top_after_alarm=top/alarm if alarm else '',hit=hit,hit_rate=hit/n,valid=hit,valid_rate=hit/n,err05=sum(v<=.05 for v in mae),
        mae_hit=np.mean(mae) if mae else '',l1_sum=l1,l1_mean=l1/n,health_n=den,false_alarm=fp,false_rate=fp/den if den else '',
        issued=len(issued),refusal=sum(q['refusal'] for q in t),failed=sum(q['failed'] for q in t),
        wrong=len(issued)-hit,recovered=sum(q['recovered'] for q in t),extra=sum(q['extra'] for q in t),
        pair_recall=sum(q['recovered'] for q in t)/(2*n) if pair else '',
        in_screen=sum(q['in_screen'] for q in t) if screened else '',
        in_screen_rate=sum(q['in_screen'] for q in t)/n if screened else '',
        per_rod_screen_recall=sum(q['in_screen_n'] for q in t)/(n*(1+pair)) if screened else '',
        swept=sum(int(q['swept']) for q in t),refined=sum(int(q['refined']) for q in t),
        candidate_lt0=sum(int(q['lower_n']) for q in t) if is_step else '',
        candidate_gt08=sum(int(q['upper_n']) for q in t) if is_step else '',
        issued_raw_lt0=sum(float(q['raw_winner'])<0 for q in issued) if is_step else '',
        issued_raw_gt08=sum(float(q['raw_winner'])>.8 for q in issued) if is_step else '',
        issued_at08=sum(float(q['rate'])==.8 for q in issued),
        hit_clipped=sum(int(q['winner_clipped']) for q in issued if q['hit']) if is_step else '',
        median_ms=np.median(times),p95_ms=np.percentile(times,95))
def paired(t):
    # Clustered resampling, one pair of method outcomes on each physical observation.
    contrasts=[('D_gridA','D_A0'),('D_0a','D_gridA'),('D_B11','D_gridA'),
        ('D_0a10','D_A10_0a'),('D_B1110','D_A10_B11'),('D_step0a','D_stepA'),('D_stepB11','D_stepA')]
    out=[];rng=np.random.default_rng(30611)
    for field in ('overall','scale_group'):
        for (scope,ns,tag),q in group(t,lambda r:(r['scope'],r['noise'],r[field])).items():
            if scope not in ('primary','strong','pair'):continue
            data=group(q,lambda r:r['method'])
            gids=sorted(set(r['g'] for r in q));n=len(gids)
            idx=rng.integers(n,size=(2000,n))
            for a,b in contrasts:
                ra={key(r):int(r['top_hit']) for r in data[a]};rb={key(r):int(r['top_hit']) for r in data[b]}
                assert ra.keys()==rb.keys()
                z={k:ra[k]-rb[k] for k in ra}
                x=np.array([np.mean([d for (g,row),d in z.items() if g==tag_]) for tag_ in gids])
                assert abs(np.mean(x)-sum(z.values())/len(ra))<1.e-12
                lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5])
                out.append(dict(scope=scope,noise=ns,subset=tag,left=a,right=b,graphs=n,n=len(ra),left_top=sum(ra.values()),right_top=sum(rb.values()),
                    gain=sum(d==1 for d in z.values()),loss=sum(d==-1 for d in z.values()),difference=np.mean(x),lo95=lo,hi95=hi))
    return out
def exposure(h,store):
    catalog={k:h.obj(v) for k,v in h.catalog.items()};D=h.D;T=h.T
    assert len(catalog['train'])==130 and len(catalog['dev'])==30
    all_items={**catalog['train'],**catalog['dev']};assert len(all_items)==160
    for k in ('parent','geometry_id','project_id'):assert len(set(q[k] for q in all_items.values()))==160
    split={q['tag']:q for q in h.split.values()};by_tag={};by_member={};historical=[]
    for tag,q in all_items.items():
        trained=q['role']=='train'
        case='train130' if trained else 'select18' if q['scale'] in ('S1','S2','S3') else 'large12'
        old=[]
        for j in range(1,4):
            mj=q['states'][f'M{j}'];gj=q['states'][f'G{j}']
            member,=mj['members'];assert mj['members']==gj['members'] and mj['d']==gj['d']
            old.append(member)
            by_member[tag,member]=(j,mj['d'])
            historical.append(dict(tag=tag,parent=q['parent'],stratum=case,member=member,state=f'M{j}|G{j}',historical_rate=mj['d'],
              D0_explicit_damage_fit=trained,D0_legacy_dev_diagnostic=not trained,B11_explicit_damage_fit=False))
        assert len(set(old))==3
        if tag in split:
            assert all(split[tag][k]==q[k] for k in ('tag','role','parent','project_id','geometry_id','inputs_sha','family','scale'))
        by_tag[tag]=dict(tag=tag,parent=q['parent'],geometry_id=q['geometry_id'],family=q['family'],scale=q['scale'],stratum=case,
          g=split[tag]['g'] if tag in split else '',T03A_tagged=tag in split,design=split[tag]['design'] if tag in split else '',
          D0_fit=trained,D0_healthy_selection=(case=='select18'),D0_explicit_positions=3 if trained else 0,
          B11_healthy_fit=trained,B11_healthy_selection_cohort=case=='select18',B11_explicit_positions=0,
          dev_prior_diagnostic=not trained,legacy_rods='|'.join(old),T03A_rods=0,legacy_match=0)
    assert sum(q['T03A_tagged'] for q in by_tag.values())==55
    selected=h.read(T/'private/selected.csv');exclude=h.read(T/'exclude.csv')
    exclusions={(q['tag'],q['member']) for q in exclude}
    assert len(exclusions)==75 and exclusions=={k for k in by_member if k[0] in split and split[k[0]]['role']=='train'}
    named=set();members=[]
    for q in selected:
        tag=h.split[q['g']]['tag'];key=(tag,q['member']);b=by_tag[tag]
        assert key not in exclusions and key not in named;named.add(key)
        found=key in by_member;b['T03A_rods']+=1;b['legacy_match']+=int(found)
        slot,d=by_member.get(key,('',''))
        members.append(dict(**q,tag=tag,parent=b['parent'],stratum=b['stratum'],legacy_slot=slot,legacy_d=d,
          legacy_MG_overlap=found,D0_explicit_fit=found and b['D0_fit'],B11_explicit_fit=False,design=b['design']))
    assert len(named)==930 and all(not m['D0_explicit_fit'] for m in members)
    for cohort,n in [('train130',130),('select18',18),('large12',12)]:
        rows=[q for q in by_tag.values() if q['stratum']==cohort]
        assert len(rows)==n;store(cohort,rows)
    store('members',members);store('legacy_members',historical)
    return set(named)&set(by_member)
def run(h):
    D=h.D;T=h.T;E=D/'evaluation';P=D/'pred'
    files={};pending={}
    def store(name,data,fields=None):pending[name]=(data,fields)
    commit=h.obj(P/'submit.json')
    confirm=h.obj(D/'logs'/('infer_'+commit['stamp']+'.json'))
    assert confirm['ok'] and confirm['blocked']==0 and confirm['results']['receipt']==h.sha(P/'submit.json')
    assert commit['anonymous']==h.sha(P/'anonymous.csv') and commit['setup']==h.sha(P/'setup.csv')
    pred=h.read(P/'anonymous.csv')
    assert len(pred)==11*2436
    overlap=exposure(h,store)
    truth={key(q):q for q in h.read(T/'private/cases.csv') if q['pool']=='dev'}
    assert len(truth)==2436
    for (g,ns),qs in group([q for q in truth.values() if q['noise']!='clean'],lambda q:(q['g'],q['noise'])).items():
        assert len(qs)==40 and Counter(q['kind'] for q in qs)=={'single':24,'healthy':12,'pair':4}
        for d in (.10,.25,.50,.80):
            assert Counter(q['role'] for q in qs if q['kind']=='single' and float(q['d'])==d)=={'web':2,'upper_chord':2,'lower_chord':2}
    ids={g:h.load(T/f'registry/{g}.npz',['member_ids'])['member_ids'] for g in h.GS}
    a0={g:h.load(T/f'a0/{g}.npz') for g in h.GS}
    thresholds=[];cal=defaultdict(list);maximum=0.
    by_case=group(pred,key);assert len(by_case)==len(truth) and all(len(v)==11 for v in by_case.values())
    for k,rows in by_case.items():
        data={r['method']:r for r in rows}
        assert len(data)==11
        for pair in [('D_A10_0a','D_0a10'),('D_A10_B11','D_B1110')]:
            assert data[pair[0]]['candidates']==data[pair[1]]['candidates']
            for m in pair:
                assert len(values(data[m]['screen']))==int(data[m]['candidates'])<=10
                assert values(data[m]['screen'])>=values(data[m]['top'])
    for t in pred:
        q=truth[key(t)];g=q['g'];j=int(q['row'])
        if t['method']=='D_A0':
            a=a0[g];ix=a['top'][j];top=ix[ix>=0]
            assert '|'.join(ids[g][top])==t['top'] and int(t['group'])==a['group'][j]
            assert all(abs(float(t0)-v)<1.e-12 for t0,v in zip(t['amplitudes'].split('|') if t['amplitudes'] else [],a['d'][j]))
            diff=abs(float(t['score'])-a['score'][j]);maximum=max(maximum,diff)
            assert diff<1.e-6+1.e-10*a['score'][j],(key(t),diff)
        if q['kind']=='healthy':cal[t['method'],q['noise'],int(q['fold'])].append(t)
    cut={}
    for k,w in cal.items():
        method,ns,fold=k;rank=math.ceil((len(w)+1)*.95)
        gids=sorted(set(q['g'] for q in w))
        assert len(gids)==10 and len(w)==120 and rank==115
        v=sorted(float(q['score']) for q in w)[rank-1];cut[k]=v
        thresholds.append(dict(method=method,noise=ns,cal_fold=fold,eval_fold=(fold+2)%3,cal_n=len(w),rank=rank,cut=v,
            calibration_graphs='|'.join(gids),strict_exceed=sum(float(q['score'])>v for q in w)))
    assert len(cut)==66
    results=[];control=[];third=[]
    for t in pred:
        q=truth[key(t)];g=q['g'];info=h.split[g];ns=q['noise'];fold=int(q['fold'])
        assert q['tag']==info['tag'] and q['fold']==info['fold']
        if ns=='clean':
            control.append(dict(**t,member=q['member'],d=q['d'],raw_hit=q['member'] in values(t['top'])))
            continue
        cf=(fold+1)%3;z=cut[t['method'],ns,cf];group_n=int(t['group'])
        alarm=float(t['score'])>z and t['tol_ok']=='1'
        refusal=group_n==0 or (alarm and group_n>3)
        issued=alarm and group_n==1
        rate=float(t['rate']) if issued else 0.
        assert 0.<=rate<=.8
        first=t['first'] if issued else ''
        target={q[k]:float(q[d]) for k,d in [('member','d'),('member2','d2')] if q[k]}
        assert set(target)==({q['member'],q['member2']}-{''})
        if target:scope='pair' if len(target)==2 else 'primary' if float(q['d'])<=.25 else 'strong'
        else:scope='healthy'
        truth_set=set(target);hit=len(target)==1 and first in target
        l1=sum(target.values())+rate-2*min(rate,target.get(first,0.))
        top=values(t['top']) if alarm and not refusal else set()
        top_hit=bool(target and truth_set<=top)
        screen=values(t['screen']);screen_n=len(screen&truth_set)
        r=dict(**t,tag=q['tag'],parent=q['parent'],family=info['family'],scale=info['scale'],design=info['design'],overall='all',
              scale_group='select18' if info['scale'] in ('S1','S2','S3') else 'large12',fold=fold,cal_fold=cf,noise=ns,scope=scope,
              role=q['role'],member=q['member'],d=q['d'],member2=q['member2'],d2=q['d2'],legacy_MG_overlap=any((q['tag'],u) in overlap for u in target),
              cut=z,alarm=alarm,refusal=refusal,issued=issued,hit=hit,top_hit=top_hit,recovered=len(truth_set&top),extra=len(top-truth_set),
              failed=0,in_screen_n=screen_n,in_screen=bool(target and truth_set<=screen),l1=l1,error=abs(target[first]-rate) if hit else '')
        results.append(r)
        third.append(dict(g=g,row=t['row'],method=t['method'],seed=11,issued=issued,first=first,rate=rate,hit=hit,alarm=alarm,top_hit=top_hit))
    assert len(results)==26400 and len(control)==396
    for ns,expected in [('main',(26,4,6)),('fixed',(108,46,68))]:
        nominal=[r for r in results if r['method']=='D_A0' and r['scope']=='primary' and r['noise']==ns]
        assert tuple(sum(r[k] for r in nominal) for k in ('alarm','hit','top_hit'))==expected
    example,=[q for q in results if q['g']=='25' and q['row']=='6' and q['method']=='D_A0']
    assert example['first']==example['member']=='11' and example['hit'] and example['top_hit']
    store('for_third',third);store('cases',results);store('thresholds',thresholds);store('blind',control)
    store('failures',[],['g','row','method','reason']);store('misses',[{k:q[k] for k in ('g','row','method','member','member2','scope','alarm','top')} for q in results if q['scope']!='healthy' and not q['top_hit']])
    damaged=[q for q in results if q['scope']!='healthy']
    healthy=[q for q in results if q['scope']=='healthy']
    for label,cols in [('results',[]),('by_exposure',['scale_group']),('by_scale',['scale']),('by_family_scale',['family','scale']),
         ('by_graph',['g','tag','design','family','scale']),('by_rate',['d','role'])]:
        base=['method','seed','noise'];hk=base+([] if label=='by_rate' else cols);dk=base+cols+['scope']
        ht=group(healthy,lambda r:tuple(r[k] for k in hk))
        dt=group(damaged,lambda r:tuple(r[k] for k in dk))
        out=[]
        for k,w in sorted(dt.items()):
            if label=='by_rate' and w[0]['scope']=='pair':continue
            res=summarize(dict(zip(dk,k)),w,ht[tuple(w[0][ix] for ix in hk)])
            out.append(res)
        store(label,out)
    store('paired',paired(damaged))
    for name,(data,fields) in pending.items():
        file=E/(name+'.csv')
        h.table(file,data,fields)
        files[name]=h.sha(file)
    rec=dict(time=h.now(),stamp=h.stamp,submit=h.sha(P/'submit.json'),groups=len(cut),rows=len(results),control=len(control),a0_match=2436,
      a0_max_gap=maximum,legacy_overlap=sorted(overlap),files=files,score=h.sha(D/'score.py'),plan=h.sha(D/'plan.md'),run=h.sha(D/'run.py'))
    h.dump(E/'receipt.json',rec)
    return dict(rows=len(results),receipt=h.sha(E/'receipt.json'),third_sha=files['for_third'],matched=maximum)
