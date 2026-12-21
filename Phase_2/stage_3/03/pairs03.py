"""Explicit planned observations and a conservative decision gate for 03."""
from model03 import A, seeds, dv, sel, evalkeys, R, rows, table, dump, np
from collections import Counter

def coverage(X,ok,seen,step,reasons,modes,groups):
    """Keep failed and missing observations separate. Never impute a score."""
    joint=ok.all(axis=3)
    missing=[]
    for m,t,s,a,k in np.argwhere(~ok):
        loc=(m,t,s,a,k)
        missing.append(dict(mode=modes[m],tag=dv[t],seed=seeds[s],arm=A[a],key=evalkeys[k],
            step=step[A[a],seeds[s],modes[m]],reason=reasons.get(loc,'missing_row'),
            row_present=int(seen[loc]),new_vs_B00=int(ok[m,t,s,0,k])))
    summary=[]
    for im,mode in enumerate(modes):
        for cohort in ('ID','large'):
            tags=[j for j,t in enumerate(dv) if (t in sel)==(cohort=='ID')]
            for group in ('inner','template','outer','local','Y','Cprime','aux'):
                ids=list(groups[group])
                for j,seed in enumerate(seeds):
                    common=joint[im,tags,j][:,ids]
                    success=ok[im,tags,j][:,:,ids]
                    present=seen[im,tags,j][:,:,ids]
                    # Descriptive statistics use the same observed rows in each arm.
                    # A partially observed parent does not receive replacement weight.
                    vals=X[im,tags,j][:,:,ids,:4]
                    for arm,a in enumerate(A):
                        eligible=success[:,arm]
                        paired=vals[:,arm][common]
                        record=dict(mode=mode,scope=cohort,group=group,seed=seed,arm=a,
                                    planned=common.size,valid=int(eligible.sum()),
                                    failed=int((~eligible & present[:,arm]).sum()),
                                    missing=int((~present[:,arm]).sum()),
                                    new_vs_B00=int((success[:,0]&~eligible).sum()),
                                    common=int(common.sum()),complete_parents=int(common.all(1).sum()))
                        for col,name in enumerate(('E','u','N','R')):
                            record['observed_common_'+name]=float(paired[:,col].mean()) if len(paired) else ''
                        summary.append(record)
    counts=Counter(r['reason'] for r in missing)
    status=dict(planned=ok.size,valid=int(ok.sum()),missing=int((~seen).sum()),
                explicit_failures=int((~ok&seen).sum()),reasons=dict(counts),
                fixed_evaluation_intersection=int(joint[0,:,:,:50].sum()),
                fixed_plan=len(dv)*len(seeds)*50,failures=missing,
                gate='pause' if missing else 'complete')
    return joint,summary,status

def report(summary,status):
    # Never overwrite the historical decision with one computed on incomplete keys.
    if status['gate']=='pause':
        import hashlib, json
        name=hashlib.sha256(json.dumps([summary,status],sort_keys=True).encode()).hexdigest()[:16]
        folder='incomplete/'+name+'/'
    else:
        folder=''
    table(folder+'paired_coverage.csv',summary)
    dump(folder+'pair_status.json',status)
    if status['gate']=='pause':
        table(folder+'failures.csv',status['failures'])
        raise ValueError('incomplete comparison, no D decision. See '+folder)

def comparable_times(runs,device):
    # Use a complete set of fresh equal-budget runs only. B00 is a short replay.
    result={}
    if not device:return result
    for a in A[1:]:
        records=[r for r in runs if r['arm']==a]
        if sorted(int(r['seed']) for r in records)!=sorted(seeds):continue
        if not all(r['source']=='fit' and int(r['measured_steps'])==int(r['steps'])==20000
                   and r.get('device',device)==device for r in records):continue
        times=[float(r.get('wall_s') or 'nan') for r in records]
        if all(np.isfinite(x) and x>0 for x in times):result[a]=sum(times)/len(times)
    return result

def winners(decisions,times):
    eligible=[r for r in decisions if r['D'] and not r['new_fail']]
    if not eligible:return ['B00']
    for field in ('primary','axial_P95'):
        best=min(r[field] for r in eligible)
        eligible=[r for r in eligible if r[field]==best]
    tied=[r['arm'] for r in eligible]
    if len(tied)>1 and all(a in times and np.isfinite(times[a]) and times[a]>0 for a in tied):
        fastest=min(times[a] for a in tied)
        tied=[a for a in tied if times[a]==fastest]
    return sorted(tied)

