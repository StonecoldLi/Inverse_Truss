"""Postfix evaluation only. No holdout construction, no new model selection."""
def main():
    previous('seal')
    signed=json.loads(here('probe/fixed.json'))
    assert signed['graphs']==G and signed['n']==336
    for k,h in signed['files'].items():assert H(here(k))==h
    rec=rows('recovery.csv')
    subset={(int(r['g']),int(r['j']),r['method']):r for r in rec if r['scope']=='known' and int(r['g']) in G}
    cases=[];events=Counter();peak_w=0
    for i in G:
        z=json.loads(here(f'probe/g{i}/worker.json'))
        assert all({q['user_api'] for q in z[t]}=={'blas','openmp'} and all(q['num_threads']==1 for q in z[t]) for t in ['before','after'])
        peak_w=max(peak_w,z['peak_mib'])
        ts=defaultdict(list)
        for a in decode(here(f'probe/g{i}/traces.csv')):
            ts[int(a['j'])].append(a)
            events[a['status']]+=1
        for r in decode(here(f'probe/g{i}/submission.csv')):
            j=int(r['j'])
            a=subset[i,j,'B11-S5']
            c=subset[i,j,'closed']
            assert a['member']==r['member_hat'] and not int(r['failed']) and not int(r['diverged'])
            d=float(r['d_hat']);truth=float(a['d']);tr=ts[j]
            assert d==float(tr[-1]['after']) and len(tr)==int(r['jac'])<=5
            assert sum(int(t['trials']) for t in tr)+1==int(r['fe'])<=26
            gap=float(r['best_r'])-float(c['best_r'])
            assert gap>=-1e-7
            old_loss=float(a['L1']);new_loss=abs(d-truth)
            cases.append(dict(g=i,j=j,family=a['family'],role=a['role'],design=a['design'],parent=a['parent'],member=a['member'],d=truth,
                old_hat=a['d_hat'],cap_hat=d,old_L1=old_loss,cap_L1=new_loss,
                old_FE=int(a['fe']),cap_FE=int(r['fe']),old_J=int(a['jac']),cap_J=int(r['jac']),
                old_matched=int(a['same_precision']),cap_matched=int(gap<=1.e-6),
                old_gap=float(a['gap']),cap_gap=gap,ms=float(r['ms']),limited_steps=sum(int(t['limited']) for t in tr),
                status=tr[-1]['status'],failed=int(r['failed']),diverged=int(r['diverged'])))
    assert len(cases)==len({(a['g'],a['j']) for a in cases})==336
    assert len(set(a['parent'] for a in cases))==28
    boot=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026122504]))).integers(0,28,(10000,28))
    reports=[]
    def report(axis,name,v):
        gg=sorted(set(r['g'] for r in v))
        r=dict(axis=axis,value=name,n=len(v),graphs=len(gg),
               n_limited=sum(a['limited_steps']>0 for a in v),ms_median=np.median([a['ms'] for a in v]),
               ms_p95=np.percentile([a['ms'] for a in v],95),
               failures=sum(a['failed'] for a in v),diverged=sum(a['diverged'] for a in v))
        for k in ('L1','FE','J','matched'):
            old=np.array([a['old_'+k] for a in v])
            new=np.array([a['cap_'+k] for a in v])
            f=new-old
            good=(1 if k=='matched' else -1)*f
            eps=1e-9 if k=='L1' else 0
            base=old.sum() if k=='matched' else old.mean()
            alt=new.sum() if k=='matched' else new.mean()
            lo=hi=''
            if gg==G:
                by=np.array([np.mean([x for a,x in zip(v,f) if a['g']==g]) for g in G])
                assert abs(by.mean()-f.mean())<1e-10
                lo,hi=np.percentile(by[boot].mean(1),[2.5,97.5])
            r.update({k+'_'+field:value for field,value in zip(
                ['old','cap','mean_diff','lower','upper','gain','loss','same'],
                [base,alt,f.mean(),lo,hi,(good>eps).sum(),(good< -eps).sum(),(abs(good)<=eps).sum()])})
        reports.append(r)
    report('all','known28',cases)
    for key in ('d','g','role','family','design'):
        for level in sorted({v[key] for v in cases}):
            report(key,level,[a for a in cases if a[key]==level])
    table('probe_cases.csv',cases)
    table('probe_summary.csv',reports)
    a=reports[0]
    dump('probe_result.json',dict(**a,decision=bool(a['L1_upper']<0 and a['FE_upper']<0 and a['matched_cap']>=a['matched_old']),
        peak_worker_mib=peak_w,status_steps=events,fixed_at=signed['at'],all_checked=True))
    print(a)
