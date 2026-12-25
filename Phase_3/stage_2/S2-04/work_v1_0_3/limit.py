"""Check proposals, stop causes, fixed denominators, cost and parent intervals without a new fit."""
def check_limit():
    fix=obj('probe/fixed.json',V)
    assert len(fix['files'])==112 and fix['at']<obj('logs/compare.json',V)['start']
    for k,h in fix['files'].items():assert registry[V][k]==h
    old={(int(r['g']),int(r['j']),r['method']):r for r in rows('recovery.csv') if r['group']=='known'}
    cases=rows('probe_cases.csv',V)
    ix={(int(r['g']),int(r['j'])):r for r in cases}
    gs=[g for g in range(25,55) if g not in (35,53)]
    assert set(ix)==set(itertools.product(gs,range(12))) and len(cases)==336
    details=[];steps=0
    for g in gs:
        traces=group(rows(f'probe/g{g}/traces.csv',V),'j')
        for z in rows(f'probe/g{g}/submission.csv',V):
            j=int(z['j']);r=ix[g,j]
            full=old[g,j,'B11-S5'];best=old[g,j,'closed']
            for col in ('d','member','parent','family','role','design'):assert r[col]==full[col]
            assert r['member']==z['member_hat'] and not int(z['failed']) and not int(z['diverged'])
            d=.05;fe=1;complete=0;first_bad=0
            path=traces[str(j),]
            for i,t in enumerate(path,1):
                assert i==int(t['step'])<=5 and d==float(t['before']) and t['candidate']==r['member']
                steps+=1
                jn=float(t['Jnorm']);slope=float(t['slope'])
                proposed=-slope/jn**2 if jn>1e-7 else 0.
                near(proposed,t['gn_delta'],1e-10)
                a=d+max(-.15,min(.15,proposed))
                near(a,t['bounded_proposal'])
                assert int(t['limited'])==(abs(proposed)>.15)
                scale=float(t['alpha']);n=int(t['trials']);fe+=n
                assert 0<=n<=5 and (scale>0)==(t['status']=='accepted')
                if scale:
                    assert scale==2.**(1-n) and float(t['r_after'])<float(t['r_before'])
                else:
                    assert i==len(path) and t['r_before']==t['r_after']
                    if t['status']=='rejected':assert n==5
                expected=d+scale*(min(.8,max(0.,a))-d)
                near(expected,t['after']);d=float(t['after'])
                if scale==1. and proposed>=.15 and i==complete+1:complete+=1
                elif first_bad==0:first_bad=i
            assert z['d_hat']==r['cap_hat'] and d==float(r['cap_hat']) and 0<=d<=.8
            assert fe==int(z['fe'])==int(r['cap_FE'])<=26 and len(path)==int(z['jac'])==int(r['cap_J'])
            assert r['old_hat']==full['d_hat'] and r['old_FE']==full['fe'] and r['old_J']==full['jac']
            near(float(z['best_r'])-float(best['best_r']),r['cap_gap'])
            for who in ('old','cap'):
                near(abs(float(r[who+'_hat'])-float(r['d'])),r[who+'_L1'])
                assert int(r[who+'_matched'])==(float(r[who+'_gap'])<=1e-6)
            near(r['old_gap'],full['gap'])
            diff=float(r['cap_L1'])-float(r['old_L1'])
            details.append(dict(g=g,j=j,member=r['member'],d=r['d'],old_estimate=r['old_hat'],estimate=d,
               full_positive_prefix=complete,first_not_full=first_bad or '',first_status=path[0]['status'],
               last_status=t['status'],last_step=len(path),last_delta=proposed,old_match=r['old_matched'],
               new_match=r['cap_matched'],delta_L1=diff,delta_FE=fe-int(r['old_FE'])))
    assert len(details)==336 and steps==1261
    export('limit_paths.csv',details)
    levels=[]
    for (d,),v in sorted(group(details,'d').items()):
        losses=[r for r in v if r['delta_L1']>1e-9]
        neg=[r for r in losses if r['last_status']=='rejected' and r['last_delta']<0]
        levels.append(dict(d=d,n=len(v),old_hits=sum(int(r['old_match']) for r in v),hits=sum(int(r['new_match']) for r in v),
           three_full_match=sum(r['full_positive_prefix']==3 and r['new_match']=='1' for r in v),
           five_full_match=sum(r['full_positive_prefix']==5 and r['new_match']=='1' for r in v),
           rejected_first=sum(r['first_status']=='rejected' for r in v),loss_cases=len(losses),
           loss_sum=sum(r['delta_L1'] for r in losses),negative_rejected_losses=len(neg),
           negative_rejected_sum=sum(r['delta_L1'] for r in neg)))
    export('limit_grades.csv',levels)
    draw=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026122504]))).integers(0,28,(10000,28))
    err=[];n_ci=0
    for s in rows('probe_summary.csv',V):
        v=cases if s['axis']=='all' else [r for r in cases if r[s['axis']]==s['value']]
        assert len(v)==int(s['n'])
        for k in ('L1','FE','J','matched'):
            vals=[float(r['cap_'+k])-float(r['old_'+k]) for r in v]
            near(statistics.mean(vals),s[k+'_mean_diff'])
            eps=1e-9 if k=='L1' else 0.
            good=[x if k=='matched' else -x for x in vals]
            assert int(s[k+'_gain'])==sum(x>eps for x in good) and int(s[k+'_loss'])==sum(x< -eps for x in good)
            if s[k+'_lower']:
                means=np.array([statistics.mean(x for x,r in zip(vals,v) if int(r['g'])==g) for g in gs])
                p=np.percentile(means[draw].mean(axis=1),[2.5,97.5])
                for x,f in zip(p,('lower','upper')):
                    near(x,s[k+'_'+f]);err.append(abs(x-float(s[k+'_'+f])))
                n_ci+=1
    return dict(steps=steps,graphs=len(gs),cases=len(details),n_intervals=n_ci,max_ci_gap=max(err))
