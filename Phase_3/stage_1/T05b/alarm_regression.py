"""Post-score audit against the archived first submission. No inference dependencies."""
def compare_alarms(truth,current):
    prev=R/'logs/pre_alarm_fix'
    assert sha(prev/'manifest.csv')=='afe1d399e33c6478745fc55096f8823e2b5fa73248af9f8109018ac9a7806c29'
    inventory=rows(prev/'manifest.csv')
    for q in inventory:
        p=prev/q['path']
        assert p.parent==prev and p.stat().st_size==int(q['bytes']) and sha(p)==q['sha256']
    fixed='plan.md config.json node_commit.json request_commit.json meter_commit.json candidates.csv candidates_detail.npz requests.csv frames.npz issued.csv intervals.npz thresholds.csv truth.csv probes.csv confusion.csv third_profiles.npz interval_summary.csv'.split()
    for f in fixed:assert sha(prev/f)==sha(R/f),f
    key=lambda v:(v['layout'],v['id'],v['method'])
    cand={(x['layout'],x['id'],x['known']):x for x in rows('candidates.csv')}
    old=rows(prev/'submitted.csv')
    assert len(old)==len(current)==45696
    changes={}; stats=defaultdict(Counter)
    with np.load(take(R/'candidates_detail.npz'),allow_pickle=False)as f:
        scores={l:f['ll_u'+l].max(axis=-1) for l in ['8','72']}
    for a in old:
        l,i,m=k=key(a)
        c=cand[l,i,str(int(m=='known_node'))]
        b=current[k]
        assert int(c['alarm'])<=int(b['alarm'])
        if a==b:
            assert b['status']!='screen_exhausted'
            continue
        assert b==dict(a,alarm='1') and a['alarm']=='0' and c['alarm']=='1'
        assert b['status']=='screen_exhausted' and b['locref']=='1' and b['pred']=='R' and b['first']=='0'
        assert b['d']==b['r']==b['top']=='' and c['top']==b['excluded']
        t=truth[i];j=int(t['member'])
        rank_lo=rank_hi=''
        if j:
            s=scores[l][int(i)];v=s[j-1]
            rank_lo=1+int((s>v+cfg['tau']).sum());rank_hi=int((s>=v-cfg['tau']).sum())
        stats[l,m]['target' if j else 'healthy']+=1
        changes[k]=dict(layout=l,method=m,id=i,truth=t['mech'],member=j,base_best=c['best'],threshold=c['threshold'],
            excluded=c['top'],rank_min=rank_lo,rank_max=rank_hi,old_alarm=0,alarm=1,location_rejected=1,pred='R')
    probe=defaultdict(list)
    for v in rows('probes.csv'):
        if key(v) in changes:
            assert (v['status'],v['support'])==('unaffected','0')
            probe[key(v)].append(int(v['member']))
    for k,q in changes.items():assert probe[k]==unpack(q['excluded'])
    table('alarm_changes.csv',list(changes.values()))
    c0={(x['layout'],x['method']):x for x in rows(prev/'results.csv')}
    comparisons=[];n=0
    for x in rows('results.csv'):
        l,m=k=x['layout'],x['method'];base=c0[k];c=stats[k]
        allowed={'false_alarm','FPR','damaged_alarm','TPR','missed_alarm','post_alarm_top3'}
        assert {field for field in x if x[field]!=base[field]}<=allowed
        h=int(base['false_alarm'])+c['healthy'];d=int(base['damaged_alarm'])+c['target']
        assert (h,d)==(int(x['false_alarm']),int(x['damaged_alarm']))
        assert int(x['missed_alarm'])==int(x['targets'])-d
        assert float(x['FPR'])==h/int(x['healthy']) and float(x['TPR'])==d/int(x['targets'])
        assert float(x['post_alarm_top3'])==int(x['hit3'])/d
        n+=int(bool(c))
        comparisons.append(dict(layout=l,method=m,H_restored=c['healthy'],D_restored=c['target'],
            old_fp=base['false_alarm'],new_fp=h,old_tp=base['damaged_alarm'],new_tp=d,
            old_cond=base['post_alarm_top3'],new_cond=x['post_alarm_top3'],hit3=x['hit3'],hit1=x['hit1'],joint3=x['joint3'],macro_f1=x['macro_f1']))
    table('alarm_comparison.csv',comparisons)
    for x in rows('scored.csv'):
        if key(x) in changes:
            assert x['alarm']==x['loc_reject']==x['mech_reject']=='1' and x['hit3']=='0'
            assert int(x['false_alarm'])==1-int(x['target'])
    reclassified=0
    before=rows(prev/'third.csv');after=rows('third.csv')
    assert len(before)==len(after)==43264
    for a,b in zip(before,after):
        if key(b) in changes:
            assert b['healthy_fallback']=='1' and b['result']=='tie'
        if a!=b:
            assert key(a) in changes and a['group']=='missed_alarm' and b==dict(a,group='wrong_location')
            reclassified+=1
    assert len(changes)==68 and reclassified==49 and n==8
    return dict(originals_verified=len(inventory),unchanged_checks=len(fixed),submitted=len(old),changes=len(changes),
        distinct_ids=len({k[1]for k in changes}),methods_changed=n,healthy=len(changes)-reclassified,targets=reclassified,
        probe_checks=sum(map(len,probe.values())),third_reclassified=reclassified,third_error_changes=0)
