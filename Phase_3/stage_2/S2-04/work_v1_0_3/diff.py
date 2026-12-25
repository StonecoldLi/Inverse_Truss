"""Assessment only. Reconstruct selected-rod intervals from archived nominal columns."""
def sets(z):
    return sorted(q['internal_api'] for q in z)
def inputs_test():
    # Test absence of BLAS, a non-serial pool, and both one- and two-pool backends.
    good=[{'user_api':'blas','num_threads':1}]
    require_pools(good);require_pools(good+[{'user_api':'openmp','num_threads':1}])
    cases=[(require_pools,([],)),(require_pools,(good+[{'user_api':'openmp','num_threads':2}],)),
           (reconcile,(.2,.6,0.,0.,.8)),(reconcile,(.3,.6,0.,0.,.79)),
           (reconcile,(.3,.6,0.,0.,.8-2e-14)),(reconcile,(.3,.1,0.,.2,.4+5e-9))]
    for fn,args in cases:
        try:fn(*args)
        except ValueError:continue
        raise AssertionError((fn,args))
    for h in [.8,math.nextafter(.8,0.),math.nextafter(.8,1.)]:
        assert reconcile(.4,.6,0.,0.,h)[1]==.8
    assert reconcile(.3,.1,0.,.2,.4)[1]==.4
    assert reconcile(-1.,.1,0.,'','')[:2]==('','')
def intervals():
    a=rows('recovery.csv');b=rows('recovery.csv',V)
    assert len(a)==len(b)==17160
    ix=group(b,'scope method')
    d=defaultdict(list)
    for r,z in zip(a,b):
        assert all(r[k]==z[k] for k in r if k!='hi')
        assert (r['lo'],r['hi'])==(z['lo_raw'],z['hi_raw'])
        d[int(r['g'])].append((r,z))
    stats=[];diff=[]
    for g,v in sorted(d.items()):
        T,sigma,rho,ids=arr(f'artifacts/known/g{g}/nominal.npz','T sigma rho member_ids')
        mm={str(y):j for j,y in enumerate(ids)}
        frames={k:arr(f'artifacts/{k}/g{g}/frames.npz','delta_mm')[0] for k in ('known','submit')}
        W0=np.linalg.solve(np.linalg.cholesky(np.diag(np.tile(2*sigma**2,len(T[0])))),np.eye(T.shape[1]*2))
        U=T.reshape(len(T),-1)@W0.T
        energy=np.einsum('ij,ij->i',U,U)
        dots={};z=Counter();worst=stable=0.
        for old,r in v:
            z['n']+=1
            if not int(r['published']):
                assert not any(r[j] for j in ('lo','hi','coverage','d_hat_in_ci','a0_at_cap','a0_truth_covered'))
                assert r['a0_status']=='unpublished'
                continue
            z['pub']+=1
            i=mm[r['member_hat']];j=int(r['j'])
            x=frames[r['group']][j].ravel()
            if r['group']=='known':
                dot=(U[[i]]@(W0@x))[0]
            else:
                if j not in dots:dots[j]=(x[None,:]@W0.T@U.T)[0]
                dot=dots[j][i]
            mid=dot/energy[i];half=1.959963984540054/np.sqrt(energy[i])
            lo,hi,sat,err,changed=reconcile(mid,half,rho[i],old['lo'],old['hi'])
            # Second check uses scalar sums, no matrix multiplication.
            t=T[i].ravel()/np.tile(math.sqrt(2)*sigma,len(T[i]))
            y=x/np.tile(math.sqrt(2)*sigma,len(T[i]))
            denom=math.fsum(vv*vv for vv in t)
            c=math.fsum(u*v2 for u,v2 in zip(t,y))/denom
            q=statistics.NormalDist().inv_cdf(.975)/math.sqrt(denom)
            cap=.8/(1-.8*rho[i]);left=max(0,c-q);right=min(c+q,cap)
            assert (left>right)==(r['a0_status']=='empty')==(sat is None)
            assert int(r['interval_empty'])==(sat is None)
            if sat is None:
                z['empty']+=1
                assert r['hi']==r['lo']==r['d_hat_in_ci']==r['a0_truth_covered']==''
                continue
            assert int(r['a0_at_cap'])==sat==(right==cap)
            assert lo==float(r['lo']) and hi==float(r['hi']) and 0<=lo<=hi<=.8
            assert int(r['d_hat_in_ci'])==(lo<=float(r['d_hat'])<=hi)
            assert r['coverage']==r['a0_truth_covered']
            eligible=(r['scope']=='known' or r['unique']=='1')
            assert (r['coverage']!='')==eligible
            if eligible:assert int(r['coverage'])==(lo<=float(r['d'])<=hi)
            check=max(abs(lo-left/(1+rho[i]*left)),abs(hi-(.8 if sat else right/(1+rho[i]*right))))
            assert check<1e-12
            stable=max(stable,check);worst=max(worst,err);z['not_identical']+=changed
            if r['hi']!=old['hi']:
                assert sat and hi==.8
                z['up' if float(old['hi'])>.8 else 'down']+=1
                diff.append((r['group'],r['g'],r['j'],r['method']))
        stats.append(dict(g=g,n=z['n'],published=z['pub'],empty=z['empty'],nonempty=z['pub']-z['empty'],
             upper_raw=z['up'],lower_raw=z['down'],legacy_not_bitwise=z['not_identical'],
             max_backend_gap=worst,max_scalar_gap=stable))
        budget()
    assert set(diff)=={(r['group'],r['g'],r['j'],r['method']) for r in rows('endpoint_changes.csv',V)}
    export('interval_replay.csv',stats)
    for name in ('summary.csv','strata.csv'):
        prior=rows(name);after=rows(name,V)
        assert len(prior)==len(after)
        for p,r in zip(prior,after):
            assert all(r[k]==p[k] for k in p)
            v=ix[r['scope'],r['method']]
            if 'axis' in r:v=[q for q in v if '|'.join(q[k] for k in r['axis'].split('|'))==r['value']]
            e=[q for q in v if q['a0_truth_covered']!='']
            h=[q for q in v if q['a0_status']=='nonempty']
            assert len(v)==int(r['n'])
            for num,den,row,flag,rate in [('a0_truth_covered_n','a0_eligible_n',e,'a0_truth_covered','a0_truth_coverage_rate'),
                    ('d_hat_in_ci_n','ci_nonempty_n',h,'d_hat_in_ci','d_hat_in_ci_rate')]:
                numerator=sum(int(q[flag]) for q in row)
                assert int(r[num] or 0)==numerator and len(row)==int(r[den])
                if row:near(numerator/len(row),r[rate])
                else:assert r[rate]==''
            assert len(h)-int(r['d_hat_in_ci_n'])==int(r['d_hat_out_ci_n'])
            assert sum(q['a0_status']=='empty' and q['top3']=='1' for q in v)==int(r['ci_empty_top3_n'])
    return dict(rec=len(a),changes=len(diff),summary=len(rows('summary.csv',V)),strata=len(rows('strata.csv',V)),
         nonempty=sum(q['nonempty'] for q in stats),empty=sum(q['empty'] for q in stats),
         backend_not_bitwise=sum(q['legacy_not_bitwise'] for q in stats),max_backend_gap=max(q['max_backend_gap'] for q in stats),
         max_scalar_gap=max(q['max_scalar_gap'] for q in stats))
def threads():
    buckets=Counter()
    for base,name in ((O,'v100'),(V,'v102')):
        for k in registry[base]:
            is_parent=(k.startswith('logs/') and (k.endswith('/session.json') if base==O else k.endswith('.json')))
            is_worker=k.endswith('/worker.json')
            post=k in ('artifacts/release.json','artifacts/quality.json')
            if not (is_parent or is_worker or post):continue
            a=obj(k,base)
            for f in ('before','after'):require_pools(a[f])
            buckets[name,'worker' if is_worker else 'post' if post else 'parent',','.join(sets(a['before'])),','.join(sets(a['after']))]+=1
    export('thread_evidence.csv',[dict(version=v,process=p,before=b,after=a,count=n) for (v,p,b,a),n in sorted(buckets.items())])
    assert sum(buckets.values())==94+60+2+28+6
def main():
    inputs_test()
    for k in ('engine.py','worker.py','release.py','quality.py','trial.py','compare.py','verify.py','plan.md','README.md','reproduction.md'):get(k,V)
    ci=intervals();threads()
    code('limit.py')
    limit=check_limit()
    dump('version_check.json',dict(intervals=ci,limit=limit))
    print(ci,limit)
