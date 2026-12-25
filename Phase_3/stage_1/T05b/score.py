"""T05b scoring. Takes frozen predictions and sealed-off truth as arguments, no IO."""


def score(truth, final, node, extra):
    from collections import Counter, defaultdict
    from itertools import combinations
    import math

    def keyed(rows, fn):
        out = {fn(v): v for v in rows}
        if len(out) != len(rows):
            raise ValueError('duplicate scoring key')
        return out

    def div(num, den):
        return num / den if den else ''

    def mean(v):
        values = [x for x in v if x != '']
        return div(math.fsum(values), len(values))

    def seq(v):
        return tuple(int(x) for x in str(v).split('|') if x)

    def number(v):
        if v is None or v == '':
            return ''
        x = float(v)
        return x if math.isfinite(x) else ''

    cls = ['H', 'M', 'B', 'BM']
    T = keyed(truth, lambda t: str(t['id']))
    known = {i for i, t in T.items() if int(t['known'])}
    N = keyed([v for v in node if not int(v.get('known', 0))],
              lambda t: (str(t['layout']), str(t['id'])))
    answers = keyed(final, lambda r: (str(r['layout']), r['method'], str(r['id'])))
    methods = sorted(set(k[:2] for k in answers),
                     key=lambda v: (int(v[0]), {'node': 0, 'fixed_V': 1, 'guide_V': 2}.get(v[1], 3), v[1]))
    failures = []
    scored = []
    indices = {}

    def flag(key, stage, reason, detail):
        failures.append(dict(**key, stage=stage, reason=reason, detail=detail))

    for layout, method in methods:
        rows = indices[layout, method] = {}
        isknown = method == 'known_node'
        for i, t in T.items():
            if isknown and i not in known:
                continue
            rowkey = dict(id=i, layout=layout, method=method)
            f = answers.get((layout, method, i))
            if f is None:
                flag(rowkey, 'final', 'absent_submission', 'score_as_reject')
                f = dict(top='', first=0, alarm=0, pred='R', status='absent', locref=1, reads=0,
                         localref=0, missing=0)
            m = int(t['member'])
            goal = t['mech'] != 'H'
            valid = bool(int(t['valid']))
            if not valid:
                flag(rowkey, 'truth', 'invalid_trial', 'retained')
            candidate = f if isknown else N.get((layout, i))
            if candidate is None:
                flag(rowkey, 'screen', 'no_node_record', '')
            before = seq(candidate['top']) if candidate else ()
            pre = goal and valid and 0 < len(before) <= 3 and m in before
            if goal and not pre:
                flag(rowkey, 'screen', 'screen_miss', '|'.join(map(str, before)))
            alarm = bool(int(f['alarm']))
            top = seq(f['top'])
            first = int(f['first'] or 0)
            reject = bool(int(f['locref']))
            if len(top) > 3 or len(top) != len(set(top)) or any(x < 1 or x > 336 for x in top):
                reject = True
                flag(rowkey, 'final', 'invalid_list', f['top'])
            if first and first not in top:
                flag(rowkey, 'final', 'first_not_listed', first)
                first = 0
            if alarm and not top:
                reject = True
            hit3 = goal and valid and alarm and not reject and m in top
            hit1 = hit3 and first == m
            pred = f['pred'] if valid and f['pred'] in cls else 'R'
            if reject:
                flag(rowkey, 'final', 'location_reject', f['status'])
            if pred == 'R':
                flag(rowkey, 'mechanism', 'mechanism_reject', f['status'])
            elif pred != t['mech']:
                flag(rowkey, 'mechanism', 'wrong_class', pred)
            if goal and not alarm:
                flag(rowkey, 'final', 'missed_alarm', f['status'])
            if goal and alarm and not hit3:
                flag(rowkey, 'final', 'alarm_without_hit3', f['status'])
            if not goal and alarm:
                flag(rowkey, 'final', 'false_alarm', f['status'])
            if int(f['localref']):
                flag(rowkey, 'local', 'local_abstention', int(f['localref']))
            if int(f['missing']):
                flag(rowkey, 'local', 'missing', int(f['missing']))
            dh = number(f.get('d'))
            rh = number(f.get('r'))
            d = float(t['d'] or 0)
            r = abs(float(t['r'] or 0))
            estimate = alarm and first != 0 and not reject and pred in cls[1:] and dh != '' and rh != ''
            dh, rh = (dh, abs(rh)) if estimate else (0., 0.)
            p = number(f.get('p')) if method in ('node', 'known_node') else ''
            if p != '' and not 0 <= p <= 1:
                flag(rowkey, 'probability', 'invalid_probability', p)
                p = ''
            row = dict(**rowkey, group=t['group'], member=m, kind=t['kind'], mech=t['mech'],
                       d=d, abs_r=r, reverse=int(t['reverse'] or 0), weak=int(t['weak'] or 0),
                       valid=int(valid), target=int(goal), predicted=pred, alarm=int(alarm),
                       false_alarm=int(not goal and alarm), screened=int(pre),
                       hit3=int(hit3), hit1=int(hit1), joint3=int(hit3 and t['mech'] == pred),
                       joint1=int(hit1 and t['mech'] == pred), class_hit=int(t['mech'] == pred),
                       loc_reject=int(reject), mech_reject=int(pred == 'R'), localref=int(f['localref']),
                       missing=int(f['missing']), status=f['status'], reads=int(f['reads']),
                       unique_est=int(goal and estimate), valid_est=int(hit1 and estimate),
                       d_error=abs(d-dh) if hit1 and estimate else '',
                       r_error=abs(r-rh) if hit1 and estimate else '',
                       d_L1=abs(d-dh) if hit1 else d+dh, r_L1=abs(r-rh) if hit1 else r+rh,
                       probability=p, brier=(p-int(goal))**2 if p != '' else '')
            rows[i] = row
            scored.append(row)

    def aggregate(data):
        values = list(data)
        damaged = [v for v in values if v['target']]
        n, d = len(values), len(damaged)
        h = n-d

        def total(k):
            return sum(v[k] for v in values)

        a = total('false_alarm')
        b = total('alarm')-a
        c = total('hit3')
        first = total('hit1')
        return dict(healthy=h, false_alarm=a, FPR=div(a,h), targets=d, hit3=c, top3=div(c,d),
                    damaged_alarm=b, TPR=div(b,d), post_alarm_top3=div(c,b), hit1=first, top1=div(first,d),
                    joint3=total('joint3'), joint3_rate=div(total('joint3'),d),
                    joint1=total('joint1'), joint1_rate=div(total('joint1'),d),
                    screened=total('screened'), recall=div(total('screened'),d),
                    missed_screen=d-total('screened'), missed_alarm=d-b, failed_trials=n-total('valid'),
                    loc_reject=total('loc_reject'), mech_reject=total('mech_reject'),
                    target_loc_reject=sum(v['loc_reject'] for v in damaged),
                    target_mech_reject=sum(v['mech_reject'] for v in damaged),
                    local_rejected_rods=total('localref'), missing_rods=total('missing'),
                    class_hit=total('class_hit'), class_accuracy=div(total('class_hit'),n),
                    estimated=total('unique_est'), valid_est=total('valid_est'),
                    effective_est_rate=div(total('valid_est'),d), d_MAE=mean(v['d_error'] for v in values),
                    r_MAE=mean(v['r_error'] for v in values), d_L1_sum=math.fsum(v['d_L1'] for v in values),
                    d_L1_mean=mean(v['d_L1'] for v in values), r_L1_mean=mean(v['r_L1'] for v in values),
                    local_total=total('reads'), local_avg=div(total('reads'),n),
                    local_max=max((v['reads'] for v in values),default=0))

    results, stratified, confusion, reliability, paired = [], [], [], [], []
    for (layout, method), rows in indices.items():
        head = dict(layout=layout, method=method)
        sample = list(rows.values())
        count = Counter((v['mech'],v['predicted']) for v in sample)
        f1s = []
        for k in cls:
            byclass = {p: count[k,p] for p in cls+['R']}
            n = sum(byclass.values())
            tp = byclass[k]
            called = sum(count[g,k] for g in cls)
            f1 = div(2*tp,n+called)
            confusion.append(dict(**head, actual=k, n=n, **byclass, precision=div(tp,called),
                                  recall=div(tp,n), f1=f1))
            f1s.append(f1)
        probs = [v for v in sample if v['probability'] != '']
        if probs:
            for j in range(10):
                z = [v for v in probs if min(9,int(10*v['probability'])) == j]
                reliability.append(dict(**head, bin=j, n=len(z), mean_p=mean(v['probability'] for v in z),
                                        empirical=mean(v['target'] for v in z)))
        nread = 4*int(layout)
        results.append(dict(**head, **aggregate(sample), macro_f1=mean(f1s) if '' not in f1s else '',
                            node_reads=nread, all_reads=nread*len(sample)+sum(v['reads'] for v in sample),
                            n_probability=len(probs), brier=mean(v['brier'] for v in probs)))
        for facets in [('kind',),('reverse',),('weak',),('mech',),('kind','reverse'),('kind','reverse','mech'),
                       ('mech','d'), ('mech','abs_r')]:
            bins = defaultdict(list)
            for v in sample:
                if v['target'] or facets == ('mech',):
                    bins['|'.join(str(v[f]) for f in facets)].append(v)
            for key, part in sorted(bins.items()):
                stratified.append(dict(**head, facet='|'.join(facets), level=key, **aggregate(part)))
        comparators = [] if method == 'node' else ['node']
        if method.startswith('guide_'):
            comparators.append('fixed_'+method[6:])
        for base in comparators:
            if (layout,base) not in indices:
                continue
            old = indices[layout,base]
            for event in ['false_alarm','hit3','hit1','joint3','joint1','class_hit','loc_reject','mech_reject']:
                ids = [i for i,v in rows.items() if
                       event not in ('false_alarm','hit3','hit1','joint3','joint1') or
                       v['target'] == int(event!='false_alarm')]
                x = Counter((old[i][event],rows[i][event]) for i in ids)
                delta = x[0,1]-x[1,0]
                paired.append(dict(**head, baseline=base, event=event, n=len(ids), both0=x[0,0], lost=x[1,0],
                                   gained=x[0,1], both1=x[1,1], net=delta, net_rate=div(delta,len(ids)),
                                   local_read_delta=sum(rows[i]['reads']-old[i]['reads'] for i in ids)))

    # Hard cases are selected for scoring only. Cross-member nearest pairs are deduplicated.
    hard_pairs, hard_scores = [], []
    level = {k:j for j,k in enumerate(cls)}
    ids = [i for i,t in T.items() if t['mech'] != 'H' and int(t['valid']) and number(t['amp'])!='']
    groups = defaultdict(list)
    for i in ids:
        groups[T[i]['member']].append(i)
    amplitudes = {i:float(T[i]['amp']) for i in ids}
    def pair(x,y,scope):
        if level[T[x]['mech']]>level[T[y]['mech']]:
            x,y=y,x
        a,b=amplitudes[x],amplitudes[y]
        ratio=div(a,b)
        return dict(scope=scope, id1=x, id2=y, member1=T[x]['member'],member2=T[y]['member'],
                    mech1=T[x]['mech'],mech2=T[y]['mech'],amp1=a,amp2=b,ratio=ratio,delta_mm=abs(a-b),
                    close=int(ratio!='' and .95<=ratio<=1.05))
    for g in groups.values():
        for x,y in combinations(g,2):
            if T[x]['mech']!=T[y]['mech']:
                hard_pairs.append(pair(x,y,'same'))
    other=set()
    for i in ids:
        j=min((j for j in ids if T[j]['mech']!=T[i]['mech'] and T[j]['member']!=T[i]['member']),
              key=lambda j:(abs(amplitudes[i]-amplitudes[j]),j),default=None)
        if j is not None:
            other.add(tuple(sorted((i,j))))
    hard_pairs.extend(pair(x,y,'cross') for x,y in sorted(other))
    for (layout,method), rows in indices.items():
        for scope in ['same','cross']:
            candidates=[q for q in hard_pairs if q['scope']==scope and q['id1'] in rows and q['id2'] in rows]
            for restrict in [0,1]:
                selected=[q for q in candidates if q['close'] or not restrict]
                unique=sorted({q[k] for q in selected for k in ('id1','id2')})
                pairs={('both_'+k):sum(rows[q['id1']][k]*rows[q['id2']][k] for q in selected)
                       for k in ['hit3','joint3','class_hit']}
                hard_scores.append(dict(layout=layout,method=method,scope=scope,close_only=restrict,
                                        pairs=len(selected),**pairs,**aggregate(rows[i] for i in unique)))
    return {'results.csv':results,'stratified.csv':stratified,'confusion.csv':confusion,
            'paired.csv':paired,'hard_pairs.csv':hard_pairs,'hard_scores.csv':hard_scores,
            'scored.csv':scored,'score_failures.csv':failures,'reliability.csv':reliability}
