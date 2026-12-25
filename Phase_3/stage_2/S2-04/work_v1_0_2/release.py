"""Post-submission interval reconstruction. Loaded exclusively by v1.0.2 run.py."""
def case(r):return r['group'],r['g'],r['j']
def key(r):return case(r)+(r['method'],)
def publish(rec,bygroup,fix):
    libengine=lib('engine',here('engine.py'))
    pp=json.loads(old('artifacts/known/g25/worker.json'))['files']
    src=lib('sources',read(ROOT/pp['src'][0],pp['src'][1]))
    mc=lib('threshold',read(ROOT/pp['mc'][0],pp['mc'][1]))
    detail=[]
    for g in range(25,55):
        these=bygroup[str(g)]
        x=npz(f'artifacts/known/g{g}/nominal.npz')
        model=mc.prepare(src.spec(x,these[0]['family'],'main'),'main','raw')
        assert model['model_id']==rows(f'artifacts/known/g{g}/gate.csv')[0]['model_id']
        lookup={k:i for i,k in enumerate(model['ids'])}
        frames={s:npz(f'artifacts/{s}/g{g}/frames.npz')['delta_mm'] for s in ('known','submit')}
        dots={}
        for r in these:
            pub=int(r['published'])
            r.update(a0_status='unpublished',a0_at_cap='',a0_truth_covered=r['coverage'],d_hat_in_ci='',
                     lo_raw=r['lo'],hi_raw=r['hi'])
            if not pub:
                assert not any(r[k] for k in ('lo','hi','d_hat','member_hat','coverage'))
                continue
            i=lookup[r['member_hat']]
            obs=frames[r['group']][int(r['j'])].ravel()
            U,W0=model['U'],model['W']
            if r['group']=='known':
                dot=(U[[i]]@(W0@obs))[0]
            else:
                if r['j'] not in dots:dots[r['j']]=(obs[None,:]@W0.T@U.T)[0]
                dot=dots[r['j']][i]
            a,cap,rho=(model[k][i] for k in ('a','cap','rho'))
            mid=dot/a;half=1.959963984540054/np.sqrt(a)
            l=max(0.,mid-half);h=min(cap,mid+half)
            lo,hi=libengine.a0_interval(dot,a,rho,cap)
            assert (l>h)==bool(int(r['interval_empty']))
            if l>h:
                assert lo==hi==r['lo']==r['hi']==r['coverage']==''
                r['a0_status']='empty'
                continue
            oldlo=float(r['lo']);oldhi=float(r['hi']);d=float(r['d_hat'])
            assert oldlo==l/(1+rho*l) and oldhi==h/(1+rho*h),(key(r),oldhi,h/(1+rho*h))
            assert 0<=lo<=hi<=.8 and (h!=cap or hi==.8)
            r.update(a0_status='nonempty',a0_at_cap=int(h==cap),d_hat_in_ci=int(lo<=d<=hi))
            if oldhi!=hi or oldlo!=lo:
                assert h==cap and oldhi in (math.nextafter(.8,0.),math.nextafter(.8,1.)) and lo==oldlo
                detail.append(dict(**{k:r[k] for k in 'scope group g j row method member_hat d_hat'.split()},
                    old_hi=r['hi_raw'],new_hi=hi,cap=cap,upper_unclipped=mid+half,source='physical_cap',
                    previous_coverage_fix=int(key(r) in fix),d_hat_in_raw=int(oldlo<=d<=oldhi),d_hat_in_ci=r['d_hat_in_ci']))
                r['hi']=str(hi)
            if r['coverage']!='':
                assert int(r['coverage'])==int(lo<=float(r['d'])<=hi)
        assert len(these)==572
        budget()
    assert {key(r) for r in detail if r['previous_coverage_fix']}==fix
    table('endpoint_changes.csv',detail)
    table('recovery.csv',rec)
    return detail
def counts(v):
    present=[r for r in v if r['a0_status']=='nonempty']
    covered=[int(r['a0_truth_covered']) for r in v if r['a0_truth_covered']!='']
    yes=sum(r['d_hat_in_ci'] for r in present)
    return dict(a0_eligible_n=len(covered),a0_truth_covered_n=sum(covered) if covered else '',
       a0_truth_coverage_rate=sum(covered)/len(covered) if covered else '',
       ci_nonempty_n=len(present),d_hat_in_ci_n=yes,d_hat_out_ci_n=len(present)-yes,
       d_hat_in_ci_rate=yes/len(present) if present else '',ci_empty_top3_n=sum(
           r['a0_status']=='empty' and r['top3']=='1' for r in v))
def main():
    previous('compare')
    rec=rows('recovery.csv');assert len(rec)==17160 and len(set(map(key,rec)))==len(rec)
    ix=defaultdict(list);by=defaultdict(list)
    for r in rec:
        by[r['g']].append(r);ix[r['scope'],r['method']].append(r)
    changes=publish(rec,by,set(map(key,rows('coverage_corrections.csv'))))
    for k in ('summary.csv','strata.csv'):
        rs=rows(k)
        for r in rs:
            v=ix[r['scope'],r['method']]
            if k=='strata.csv':
                v=[a for a in v if '|'.join(a[u] for u in r['axis'].split('|'))==r['value']]
            r.update(counts(v))
            assert int(r['n'])==len(v) and int(r['published'])==r['ci_nonempty_n']+int(r['interval_empty'])
            assert int(r['conditional_n'])==r['a0_eligible_n'] and str(r['a0_truth_covered_n'])==r['coverage']
            assert r['coverage_rate']==str(r['a0_truth_coverage_rate'])
        table(k,rs)
    empty=[{k:r[k] for k in 'group g j row scope method member_hat d_hat location top3 unique a0_status'.split()} for r in rec if r['a0_status']=='empty']
    table('empty_intervals.csv',empty)
    print(len(rec),len(changes),len(empty),counts(rec))
