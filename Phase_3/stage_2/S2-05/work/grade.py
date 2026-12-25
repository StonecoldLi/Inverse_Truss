"""S2-05 1.0.0. Evaluate frozen decisions only. No access to files, models or RNG."""


def grade(truth, submitted):
    import math
    from collections import Counter, defaultdict

    labels = ('H', 'M', 'B', 'BM')
    layouts = ('Z72', 'D24', 'R1', 'R2', 'R3', 'X72')
    arms = [(l, m) for l in layouts for m in ('node', 'local') if (l, m) != ('X72', 'local')]
    scopes = dict(H=('H',), M=('M',), B=('B',), BM=('BM',), bent=('B', 'BM'),
                  targets=('M', 'B', 'BM'), all=labels)
    T = {t['id']: t for t in truth}
    if len(T) != len(truth) or Counter(t['mech'] for t in truth) != Counter({k:336 for k in labels}):
        raise ValueError('truth keys or class denominators')
    for k in labels[1:]:
        if {int(t['member']) for t in truth if t['mech'] == k} != set(range(1,337)):
            raise ValueError(('target member coverage', k))
    A = {(a['layout'], a['method'], a['id']):a for a in submitted}
    if len(A) != len(submitted) or any((l,m) not in arms or i not in T for l,m,i in A):
        raise ValueError('submission keys')

    def div(a,b):
        return a / b if b else ''

    def seq(s):
        return tuple(int(x) for x in str(s).split('|') if x)

    def number(s):
        if s is None or s == '':
            return ''
        x = float(s)
        return x if math.isfinite(x) else ''

    def legal(z):
        return len(z) <= 3 and len(set(z)) == len(z) and all(1 <= x <= 336 for x in z)

    results = {k+'.csv':[] for k in ('screen','mechanisms','severity','strata','paired',
                                     'scored','rod322','failures')}
    table = {}
    for layout,method in arms:
        records = table[layout,method] = {}
        for i,t in T.items():
            key = dict(id=i,layout=layout,method=method)
            f = A.get((layout, method, i))
            absent = f is None
            if absent:
                f = dict(pre='',initial=0,fine=0,reads=0,alarm=0,top='',first=0,pred='R',
                         locref=1,localref=0,missing=0,status='absent_submission',added='',excluded='',probes='')
            actual = t['mech']
            goal = actual != 'H'
            member = int(t['member'] or 0)
            if not goal and member:
                raise ValueError(('healthy case given a target',i))
            valid = int(t['valid']) == 1
            d = float(t['d'] or 0) if goal else 0.
            signed = float(t['r'] or 0) if goal else 0.
            r = abs(signed)
            if not math.isfinite(d+r):
                raise ValueError(('nonfinite truth',i))
            pre,top = seq(f['pre']),seq(f['top'])
            initial,alarm = int(f['initial']),int(f['alarm'])
            first,fine = int(f['first'] or 0),int(f['fine'] or 0)
            reads = int(f['reads'])
            if not (0 <= initial <= alarm <= 1) or (method == 'node' and initial != alarm):
                raise ValueError(('alarm monotonicity',key))
            if not absent and method == 'local':
                node = A.get((layout,'node',i))
                if node and (node['pre'] != f['pre'] or int(node['initial']) != initial):
                    raise ValueError(('screen changed',key))
                if fine and (not pre or fine != pre[0]):
                    raise ValueError(('unauthorized fine rod',key))
            if reads > 488 and layout != 'X72':
                raise ValueError(('budget violation',key))
            badlist = not (legal(pre) and legal(top) and set(top) <= set(pre)) or bool(first and first not in top)
            if not valid or badlist:
                first = 0
            locref = bool(int(f['locref']) or (alarm and not top) or not valid or badlist)
            pred = f['pred'] if valid and not badlist and f['pred'] in labels else 'R'
            if locref:
                pred = 'R'
            prehit = goal and valid and legal(pre) and member in pre
            posted = bool(alarm and top and not locref)
            unique = bool(posted and first)
            hit3 = posted and goal and member in top
            hit1 = hit3 and first == member
            mechok = actual == pred
            asked = method == 'local' and fine != 0
            dh,rh,dl,du,rl,ru = [number(f.get(k)) for k in ('d','r','d025','d975','r025','r975')]
            published = bool(unique and pred in labels[1:] and dh != '' and rh != '')
            effective = published and hit1
            have_ci = published and '' not in (dl,du,rl,ru) and 0 <= dl <= du and 0 <= rl <= ru
            cov_eligible = bool(effective and have_ci)
            dc = cov_eligible and dl <= d <= du
            rc = cov_eligible and rl <= r <= ru
            pd,pr = (dh,abs(rh)) if published else (0.,0.)
            dloss = abs(d-pd) if hit1 else d+abs(pd)
            rloss = abs(r-pr) if hit1 else r+pr
            x = dict(**key,group=t['group'],member=member,kind=t['kind'],mech=actual,
                     true_d=d,true_r=signed,abs_r=r,reverse=t['reverse'],weak=t['weak'],
                     lower_unreversed=int(goal and t['kind']=='lower_chord' and t['reverse']=='0'),
                     C06=t['C06'],WX=t['WX'],valid=int(valid),target=int(goal),
                     pre=f['pre'],initial=initial,fine=fine,reads=reads,over_budget=int(reads>488),
                     eligible_budget=int(layout!='X72' and reads<=488 and not absent),
                     alarm=alarm,top=f['top'],first=first,pred=pred,
                     d=dh,r=rh,d025=dl,d975=du,r025=rl,r975=ru,
                     locref=int(locref),mechref=int(pred=='R'),refused=int(locref or pred=='R'),
                     localref=int(f['localref']),missing=int(f['missing']),status=f['status'],
                     added=f['added'],excluded=f['excluded'],probes=f['probes'],
                     failed=int(not valid or absent or badlist),absent=int(absent),
                     prehit=int(prehit),missed_screen=int(goal and not prehit),
                     posted=int(posted),unique=int(unique),hit3=int(hit3),hit1=int(hit1),
                     joint3=int(hit3 and mechok),joint1=int(hit1 and mechok),class_correct=int(mechok),
                     false_alarm=int(not goal and alarm),missed_alarm=int(goal and not alarm),
                     target_alarm=int(goal and alarm),alarm_added=alarm-initial,
                     alarm_no_hit=int(goal and alarm and not hit3),wrong_top=int(goal and posted and not hit3),
                     wrong_first=int(goal and unique and not hit1),alarm_locref=int(alarm and locref),
                     fine_asked=int(asked),fine_target=int(goal and asked),fine_true=int(goal and asked and fine==member),
                     fine_wrong=int(goal and asked and fine!=member),fine_healthy=int(not goal and asked),
                     fine_missed_pre=int(prehit and asked and fine!=member),
                     published=int(published),estimated=int(goal and published),valid_est=int(effective),
                     d_abs_error=abs(d-pd) if effective else '',r_abs_error=abs(r-pr) if effective else '',
                     d_L1=dloss,r_L1=rloss,d_zero=d,r_zero=r,ci_eligible=int(cov_eligible),
                     d_covered=int(dc),r_covered=int(rc),both_covered=int(dc and rc))
            records[i] = x
            results['scored.csv'].append(x)
            if member==322 and goal:
                results['rod322.csv'].append(x.copy())
            def flag(stage, reason):
                results['failures.csv'].append(dict(**key,mech=actual,member=member,stage=stage,reason=reason,
                    pre=f['pre'],fine=fine,alarm=alarm,top=f['top'],first=first,pred=pred,status=f['status']))
            for stage,reason,event in [
                ('input','invalid_trial',not valid),('input','absent_submission',absent),
                ('screen','screen_miss',x['missed_screen']),('screen','invalid_list',badlist),
                ('fine','wrong_fine_rod',x['fine_wrong']),('local','local_abstention',x['localref']),
                ('local','missing',x['missing']),('final','location_reject',locref),
                ('final','missed_alarm',x['missed_alarm']),('final','false_alarm',x['false_alarm']),
                ('final','alarm_without_hit3',x['alarm_no_hit']),('final','wrong_first',x['wrong_first']),
                ('mechanism','mechanism_reject',pred=='R'),('mechanism','wrong_class',not mechok and pred!='R'),
                ('severity','no_target_estimate',goal and not published),
                ('severity','estimate_without_interval',published and not have_ci),
                ('severity','interval_miss',cov_eligible and not(dc and rc)),
                ('budget','diagnostic_only',reads>488)]:
                if event:
                    flag(stage,reason)

    count_fields = ('prehit initial alarm target_alarm alarm_added posted unique hit3 hit1 joint3 joint1 '
                    'false_alarm missed_screen missed_alarm alarm_no_hit wrong_top wrong_first locref '
                    'mechref refused alarm_locref localref missing failed absent fine_asked fine_target '
                    'fine_true fine_wrong fine_healthy fine_missed_pre class_correct over_budget').split()
    def screen(rows):
        n = len(rows)
        nt = sum(x['target'] for x in rows)
        s = dict(n=n,healthy=n-nt,targets=nt)
        for field in count_fields:
            s[field] = sum(x[field] for x in rows)
        s.update(localref_cases=sum(x['localref']>0 for x in rows),
                 missing_cases=sum(x['missing']>0 for x in rows),
                 FPR=div(s['false_alarm'],n-nt),TPR=div(s['target_alarm'],nt),
                 post_alarm_rate=div(s['hit3'],s['target_alarm']),
                 fine_wrong_rate=div(s['fine_wrong'],s['fine_target']))
        for field in ('prehit','hit3','hit1','joint3','joint1'):
            s[field+'_rate'] = div(s[field],nt)
        return s

    def severity(rows):
        n = len(rows)
        nt = sum(x['target'] for x in rows)
        pub = sum(x['published'] for x in rows)
        est = sum(x['estimated'] for x in rows)
        ok = sum(x['valid_est'] for x in rows)
        ci = sum(x['ci_eligible'] for x in rows)
        s = dict(n=n,targets=nt,published=pub,published_rate=div(pub,n),estimated=est,
                 estimate_rate=div(est,nt),valid_est=ok,effective_est_rate=div(ok,nt),ci_eligible=ci)
        for col in ('d','r'):
            s[col+'_MAE'] = div(math.fsum(x[col+'_abs_error'] for x in rows if x['valid_est']),ok)
            for metric in ('L1','zero'):
                k = col+'_'+metric
                total = math.fsum(x[k] for x in rows)
                s[k+'_sum'] = total
                s[k+'_mean'] = div(total,n)
        for col in ('d','r','both'):
            k = col+'_covered'
            s[k] = sum(x[k] for x in rows)
            s[col+'_coverage'] = div(s[k],ci)
            s[col+'_end_to_end'] = div(sum(x[k]*x['prehit'] for x in rows),nt)
        return s

    for (l,m), rec in table.items():
        key = dict(layout=l,method=m,diagnostic=int(l=='X72'))
        counts = Counter((x['mech'],x['pred']) for x in rec.values())
        confusion = []
        for label in labels:
            row = {k:counts[label,k] for k in labels+('R',)}
            actual = sum(row.values())
            guesses = sum(counts[k,label] for k in labels)
            confusion.append(dict(**key,mech=label,n=actual,**row,predicted=guesses,
                                  f1=div(2*row[label],actual+guesses)))
        macro = sum(x['f1'] for x in confusion)/4
        for c in confusion:
            results['mechanisms.csv'].append(dict(**c,macro_f1=macro))
        for scope,kinds in scopes.items():
            group = [x for x in rec.values() if x['mech'] in kinds]
            results['screen.csv'].append(dict(**key,scope=scope,**screen(group)))
            results['severity.csv'].append(dict(**key,scope=scope,**severity(group)))
        facets = defaultdict(list)
        for x in rec.values():
            facets['mech',x['mech']].append(x)
            if x['target']:
                for field in ('kind','weak','reverse','lower_unreversed','true_d','abs_r'):
                    value = x[field]
                    if value != '':
                        name = 'd' if field=='true_d' else field
                        facets[name,str(value)].append(x)
                        facets[name+'|mech',str(value)+'|'+x['mech']].append(x)
                        if x['mech'] in scopes['bent']:
                            facets[name+'|bent',str(value)+'|bent'].append(x)
        for (facet,level),rows in sorted(facets.items()):
            values = screen(rows)
            values.update(severity(rows))
            results['strata.csv'].append(dict(**key,facet=facet,level=level,**values))

    comparisons = [('vs_Z72', ('Z72',m), (l,m)) for l,m in arms if l!='Z72']
    comparisons += [('node_to_local',(l,'node'),(l,'local')) for l in layouts[:-1]]
    comparisons += [('D24_vs_random',(l,m),('D24',m)) for l in layouts[2:5] for m in ('node','local')]
    for comparison,base,trial in comparisons:
        a,b = table[base],table[trial]
        for scope,kinds in scopes.items():
            ids = [i for i in T if T[i]['mech'] in kinds]
            fields = ['alarm','locref','mechref','refused','class_correct','published','failed']
            if scope=='H':
                fields.extend(['false_alarm','fine_healthy'])
            if scope not in ('H','all'):
                fields.extend(['prehit','hit3','hit1','joint3','joint1','wrong_top','wrong_first',
                               'missed_screen','missed_alarm','fine_true','fine_wrong','valid_est'])
            for field in fields:
                z = Counter((a[i][field], b[i][field]) for i in ids)
                inc,dec = z[0,1],z[1,0]
                results['paired.csv'].append(dict(comparison=comparison,base_layout=base[0],base_method=base[1],
                    layout=trial[0],method=trial[1],diagnostic=int(trial[0]=='X72'),scope=scope,event=field,
                    n=len(ids),base=z[1,1]+dec,current=z[1,1]+inc,both0=z[0,0],lost=dec,gained=inc,
                    both1=z[1,1],net=inc-dec,net_rate=div(inc-dec,len(ids))))
    return results
