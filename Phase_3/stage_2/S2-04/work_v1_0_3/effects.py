"""Post-submission accounting. No inference and no new H4 scoring."""
BR=('physics','0a-P','B11-S')
METHODS=['zero']+[b+str(j) for b in BR for j in (1,3,5)]
PAIRS=[(ref,b+'5') for b in BR for ref in ('zero',b+'1',b+'3')]+[('physics5',b+'5') for b in BR[1:]]
def meta(r):
    return {k:r[k] for k in 'group g j row scope family scale design role weak d'.split()}
def sliced(v):
    yield 'all','all',v
    for field in ['g','family','scale','design','role','weak','d']:
        for (name,),w in group(v,field).items():
            if name and not(field in ('role','weak','d') and w[0]['scope']=='pair'):
                yield field,name,w
def trace_data():
    paths=defaultdict(list)
    states=Counter()
    for r in parse(get('traces.csv')):
        k=r['group'],r['g'],r['j'],r['branch'],r['candidate']
        t=paths[k]
        initial=t[-1][0] if t else .05
        assert float(r['before'])==initial and int(r['step'])==len(t)+1<=5
        if t:assert t[-1][2]=='accepted'
        v=float(r['after']);rr=float(r['r_after']);s=r['status']
        assert 0<=v<=.8 and rr<=float(r['r_before']) and (rr<float(r['r_before']))==(s=='accepted')
        t.append((v,rr,s));states[s]+=1
    assert sum(states.values())==106791
    assert len(paths)==(12000+360)*3
    return paths,states
def main():
    here('pilot.json')
    paths,states=trace_data()
    pool={tuple(r[k] for k in ('group','g','j')):r for r in rows('pools.csv')}
    rec=group(rows('recovery.csv'),'group g j')
    assert rec.keys()==pool.keys() and len(rec)==1560
    statuses=Counter()
    orient={(r['g'],r['member'],r['branch']):float(r['cos']) for r in rows('gradients.csv') if float(r['h'])==1e-4 and float(r['d'])==.05}
    stations={};parents={};cross=[];loss_rows=[];effects=[]
    for k,rr in rec.items():
        r=rr[0];data={q['method']:q for q in rr};known=k[0]=='known'
        assert len(rr)==11 and set(data)==set(METHODS+['closed'])
        p=pool[k];ids=p['pool'].split('|')
        assert len(ids)==len(set(ids))==(1 if known else 10)
        assert stations.setdefault(k[1],int(r['p']))==int(r['p'])
        assert parents.setdefault(k[1],r['parent'])==r['parent']
        gate=p['gate']=='1'
        actual={r['member'+suffix]:float(r['d'+suffix]) for suffix in ('','2') if r['member'+suffix]}
        single=len(actual)==1
        all_in=bool(actual) and set(actual)<=set(ids)
        available=set(actual).intersection(ids)
        floor=sum(actual.values())-(max([actual[i] for i in available] or [0.]) if gate else 0.)
        def loss(i,d):
            if not i:return sum(actual.values())
            return sum(v for j,v in actual.items() if j!=i)+abs(d-actual.get(i,0.))
        def at(m,i):
            if not i:return 0.
            if m=='zero':return .05
            t=paths[k+(m[:-1],i)]
            return t[min(len(t),int(m[-1]))-1][0]
        for m,v in data.items():
            assert all(v[f]==r[f] for f in ('group','g','j','member','d','member2','d2','scope','parent','pool','gate','in_pool'))
            assert v['pool']==p['pool'] and v['gate']==p['gate']
            i=v['member_hat']
            assert bool(i)==(known or gate) and int(v['published'])==int(bool(i))
            assert not i or (i==v['issued'].split('|')[0] and i in ids)
            assert set(v['pre'].split('|'))<=set(ids) and len(v['pre'].split('|'))<=3
            assert not any(int(v[u]) for u in ('failed','refused','diverged'))
            if not known and actual:
                assert int(v['in_pool'])==all_in
                assert bool(int(v['top3']))==(gate and set(actual)<=set(v['issued'].split('|')))
                assert bool(int(v['unique']))==(single and i in actual)
                assert sum(int(v[u]) for u in ('omitted','rerank_miss','gate_miss','post_miss','top3'))==1
                assert int(v['top3'])<=int(gate and all_in)
            if m!='closed' and i:near(v['d_hat'],at(m,i),0)
            near(loss(i,float(v['d_hat'] or 0.)),v['L1'])
            if not known:assert float(v['L1'])>=floor-1e-12
        if known:
            for b in BR:
                i=ids[0];s=paths[k+(b,i)][0][2]
                theta=orient[k[1],i,b]
                assert (theta<0)==(s=='rejected')
                statuses[b,s]+=1
            continue
        cell=('pool' if all_in else 'omitted')+('_alarm' if gate else '_quiet') if actual else ('alarm' if gate else 'quiet')
        x=meta(r)
        cross.append(dict(**x,member=r['member'],member2=r['member2'],d2=r['d2'],pool=p['pool'],gate=int(gate),cell=cell,
             all_in=int(all_in) if actual else '',any_in=int(bool(available)) if actual else '',
             eligible=int(all_in and gate) if actual else '',L1_zero=sum(actual.values()),L1_floor=floor,
             **{m+'_hit':data[m]['top3'] for m in METHODS+['closed']}))
        if single:
            for method in METHODS:
                pred=data[method];i=pred['member_hat']
                truth=r['member'];d=actual[truth]
                d_true=at(method,truth) if all_in else None
                abs_error=abs(d_true-d) if all_in else None
                f=abs_error if gate and all_in else 0.
                rerank=loss(i,at(method,i))-f if gate and all_in else 0.
                extra=at(method,i) if gate and not all_in else 0.
                near(floor+f+rerank+extra,pred['L1'])
                loss_rows.append(dict(**x,method=method,member=truth,cell=cell,in_pool=int(all_in),eligible=int(gate and all_in),
                     fixed_estimate=d_true if all_in else '',fixed_abs_error=abs_error if all_in else '',
                     issued=i,issued_d=pred['d_hat'],top3=int(pred['top3']),unique=int(pred['unique']),
                     floor=floor,fixed=f,rerank=rerank,miss_extra=extra,L1=float(pred['L1'])))
        for a,b in PAIRS:
            qa,qb=data[a],data[b];i=qa['member_hat'];j=qb['member_hat']
            aa,ab,ba,bb=(loss(z,at(m,z)) for z,m in [(i,a),(i,b),(j,a),(j,b)])
            near(aa,qa['L1']);near(bb,qb['L1'])
            # The two replacements need not commute as attributions.
            amp1=ab-aa;sel2=bb-ab
            sel1=ba-aa;amp2=bb-ba
            amp=(amp1+amp2)/2;sel=(sel1+sel2)/2
            near(amp+sel,bb-aa)
            if i==j:near(sel,0.)
            label=lambda u:'right' if single and u in actual else 'partial' if u in actual else 'wrong'
            trans='none' if not gate else ('same_' if i==j else 'switch_')+label(i)+'_'+label(j)
            effects.append(dict(**x,reference=a,target=b,cell=cell,member=r['member'],member2=r['member2'],d2=r['d2'],
             published=int(gate),switched=int(i!=j),transition=trans,ref_id=i,target_id=j,
             ref_at_ref=at(a,i) if i else '',target_at_ref=at(b,i) if i else '',
             ref_at_target=at(a,j) if j else '',target_at_target=at(b,j) if j else '',
             L_AA=aa,L_AB=ab,L_BA=ba,L_BB=bb,amplitude_first=amp1,selection_last=sel2,selection_first=sel1,amplitude_last=amp2,
             interaction=bb-ba-ab+aa,amplitude=amp,selection=sel,delta_L1=bb-aa,
             delta_H4=float(qb['H4'])-float(qa['H4']),delta_fit=float(qb['best_r'])-float(qa['best_r']),
             delta_top3=int(qb['top3'] or 0)-int(qa['top3'] or 0),delta_unique=int(qb['unique'] or 0)-int(qa['unique'] or 0)))
    assert len(cross)==1200 and len(loss_rows)==7200 and len(effects)==13200
    assert len(set(parents.values()))==len(stations)==30
    export('opportunities.csv',cross)
    export('fixed_candidate_cases.csv',loss_rows)
    export('switch_cases.csv',effects)
    dump('trace_checks.json',dict(counts=dict(states),known_first={b+'_'+s:n for (b,s),n in statuses.items()},stations=sum(stations.values()),
         n_cases=len(rec),rows_checked=len(rec)*11,paths=len(paths)))
    code('summaries.py')
    summarize(cross,loss_rows,effects)
