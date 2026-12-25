"""Paired comparisons at the registered budgets and precision levels."""
def main():
    rpt=module('report',pin(W/'report.py'))
    data=rows(get('score',0,W/'scored.csv'))
    costs=rows(get('collect',0,W/'cost.csv'))
    null={r['cfg']:r for r in rows(get('collect',0,W/'null_summary.csv'))}
    times=defaultdict(list)
    for v in rows(get('collect',0,W/'online.csv')):times[int(v['g']),v['ref']].append(float(v['ms']))
    combos=[]
    for rate,n in [(10,t) for t in ['main']+rules['precision']]+[(r,'main') for r in (1,25,100)]:
        pairs=[('axis','site','fixed_direction'),('rand','site','random_direction'),('axis','rand','direction_rule'),
               ('pool','z','joint_vs_z'),('pool','axis','joint_vs_fixed'),('xyz','site','extra_axes'),
               ('xyz','z3','equal_3p'),('z3','z','extra_z'),('site','z','station_eligibility')]
        if rate==10:
            pairs.extend([('one','axis','relocate_one_axis'),('pool','one','allow_multiple'),
                          ('pool','random','joint_rule'),('one','z','joint_single_vs_z'),
                          ('random','z','random_pool_vs_z'),('xyz','pool','xyz_vs_joint_p')])
            if n=='main':pairs.extend([('z','geo','gain_vs_geometry'),('pool','geo','joint_vs_geometry')])
        for a,b,tag in pairs:
            if rate==100 and 'z3' in (a,b):continue
            combos.append((cfg(rate,a,n),cfg(rate,b,n),tag))
    for n in rules['precision']:
        for a in rules['base'][1:]:combos.append((cfg(10,a,n),cfg(10,a),'precision_'+n))
    for r,s in ((10,1),(25,10),(100,25)):
        for a in rules['rates_only']:
            if r==100 and a=='z3':continue
            combos.append((cfg(r,a),cfg(s,a),'rate'))
    assert len(set(c[:2] for c in combos))==len(combos)
    table(W/'comparisons.csv',[dict(A=a,B=b,contrast=c) for a,b,c in combos])
    # A layout comparison counts actual physical changes even when scores are identical.
    slots=defaultdict(set)
    with get('collect',0,W/'layout.csv').open(encoding='utf-8',newline='') as f:
        for v in csv.DictReader(f):slots[int(v['g']),v['cfg']].add(int(v['dof0']))
    assert len(slots)==1710
    layout_pairs=[]
    for a,b,c in combos:
        for i in G:
            u,v=slots[i,a],slots[i,b]
            left,right={j//3 for j in u},{j//3 for j in v}
            layout_pairs.append(dict(g=i,A=a,B=b,contrast=c,same_components=int(u==v),same_sites=int(left==right),
                A_only_components=len(u-v),B_only_components=len(v-u),common_components=len(u&v),
                A_only_stations=len(left-right),B_only_stations=len(right-left),common_stations=len(left&right),
                A_horizontal=sum(j%3!=2 for j in u),B_horizontal=sum(j%3!=2 for j in v)))
            if c in ('fixed_direction','random_direction','direction_rule','extra_axes'):assert left==right
            if c.startswith('precision_') or c=='station_eligibility':assert u==v
            if c in ('equal_3p','fixed_direction','joint_vs_z','random_direction','relocate_one_axis','allow_multiple'):assert len(u)==len(v)
    table(W/'layout_pairs.csv',layout_pairs)
    def save(name,items):
        budget()
        table(W/name,items)
        allrows=[v for v in items if v['level']=='all']
        if name=='paired.csv':
            table(W/'paired_overview.csv',allrows)
            return
        totals={(v['cfg'],v['scope']):v for v in allrows if v['scope']!='grade'}
        summary=[]
        for k,n in null.items():
            group=[v for v in costs if v['cfg']==k]
            assert len(group)==30 and all(v['status']=='ok' for v in group)
            base=totals[k,'primary']
            stat={j:sum(int(v[j]) for v in group) for j in ('target_p','components','stations','X','Y','Z','extra_axes','scalars')}
            tm=[m for v in group for m in times[int(v['g']),v['ref']]]
            assert len(tm)==1200
            row=dict(cfg=k,rate=base['rate'],arm=base['arm'],noise=base['noise'],graphs=len(group),**stat,
                 aliases=n['aliases'],check_alarms=n['alarms'],check_n=n['n'],check_rate=n['rate'],
                 healthy_fp=totals[k,'healthy']['alarm'],healthy_n=totals[k,'healthy']['n'],
                 primary_n=base['n'],pre=base['pre_hit'],alarm=base['alarm'],top=base['top_hit'],
                 top_lo=base['top_hit_lo'],top_hi=base['top_hit_hi'],unique=base['unique_hit'],
                 issued=base['published'],wrong_first=base['wrong_first'],wrong_list=base['any_wrong'],
                 refusal=base['refusal'],failed=base['failed'],mae=base['conditional_mae'],L1=base['mean_l1'],
                 zero=base['constant_zero'],strong_top=totals[k,'strong']['top_hit'],strong_n=totals[k,'strong']['n'],
                 pair_top=totals[k,'pair']['top_hit'],pair_n=totals[k,'pair']['n'],
                 median_ms=np.median(tm),p95_ms=np.percentile(tm,95))
            summary.append(row)
        table(W/'overview.csv',summary)
    rpt.summarize(data,combos,save)
