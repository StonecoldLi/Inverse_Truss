"""Group-balanced summaries and paired, within-cell parent bootstrap. Units are ratios."""
from model03 import *
from score03 import modes
from pairs03 import coverage,report,comparable_times,winners
stats=['E','u','N','R','critical_MAE','equil','constitutive','reaction']
other=[q+'_'+k for q,k in product(Q,['RMSE','near','hit2','hit99','joint','R2'])]
cols=stats+other+['critical_mean_signed','FE_z','pred_z','FE_tension','pred_tension','FE_compression','pred_compression']
groups={'inner':[34,35,38,39],'inner_S':[34,35],'inner_W':[38,39],'outer':[36,37,40,41],
 'outer_low':[36,40],'outer_high':[37,41],'outer_S':[36,37],'outer_W':[40,41],
 'outer_S_low':[36],'outer_S_high':[37],'outer_W_low':[40],'outer_W_high':[41],
 'template':range(30),'local':range(42,46),'patch':[42,43],'point':[44,45],
 'Y':range(46,50),'Y_S':[46,47],'Y_W':[48,49],'Cprime':range(30,34),'aux':range(50,54)}
assert [evalkeys[i] for i in groups['inner']]==inner
cohorts={'ID':sel,'large':[t for t in dv if t not in sel],'all':dv}
def gather(read_scores=None):
    reasons={}
    X=np.full((3,30,3,4,54,len(cols)),np.nan);success=np.zeros(X.shape[:-1],bool);seen=success.copy()
    step={(r['arm'],int(r['seed']),m):int(r[m]) for r in rows('runs.csv') for m in modes}
    for it,t in enumerate(dv):
        path=R/'scores'/(t+'.csv')
        data=read_scores(t) if read_scores else rows(path) if path.is_file() else []
        for r in data:
            a,s,m,k=r['arm'],int(r['seed']),r['mode'],r['key']
            assert r['tag']==t and int(r['step'])==step[a,s,m]
            loc=modes.index(m),it,seeds.index(s),A.index(a),evalkeys.index(k)
            assert not seen[loc],loc
            seen[loc]=True
            if r['valid']!='1':
                reasons[loc]=r.get('reason') or 'explicit_failure'
                continue
            X[loc]=[float(r[c]) if r[c] else np.nan for c in cols]
            if not np.isfinite(X[loc][:8]).all():
                reasons[loc]='nonfinite_score'
                continue
            success[loc]=True
    joint,description,status=coverage(X,success,seen,step,reasons,modes,groups)
    report(description,status)
    assert np.max(abs(X[...,0]-X[...,1:4].mean(-1)))<1e-12
    return X,success,joint
def resample(tags):
    rng=np.random.default_rng(3104)
    groups=defaultdict(list)
    for j,t in enumerate(tags):groups[tuple(t.split('_')[1:3])].append(j)
    assert all(len(v)==2 for v in groups.values())
    take=np.column_stack([rng.choice(v,(2000,len(v))) for v in groups.values()])
    weights=np.zeros((2000,len(tags)))
    np.add.at(weights,(np.arange(2000)[:,None],take),1/len(tags))
    return weights
def get(X,k):return X[...,cols.index(k)]
def summary():
    X,ok,common=gather()
    perf=[];effect=[];parent=[];check=[];protection=[];decisions=[]
    contrasts=np.array([[.5,-.5,.5,-.5],[.5,.5,-.5,-.5],[-1,1,1,-1],
                     [1,-1,0,0],[0,0,1,-1],[1,0,-1,0],[0,1,0,-1],[1,0,0,-1]])
    cn=['load','architecture','interaction','B00-B01','B10-B11','B00-B10','B01-B11','B00-B11']
    for scope,tags in cohorts.items():
        boot=resample(tags);idx=[dv.index(t) for t in tags]
        for im,m in enumerate(modes):
            part=X[im,idx]
            for group,keys0 in groups.items():
                Z=part[:,:,:,list(keys0),:]
                mask=ok[im,idx][:,:,:,list(keys0)]
                inter=common[im,idx][:,:,list(keys0)]
                assert mask.shape==(len(tags),3,4,len(keys0))
                P=Z[...,:8].mean(axis=3)
                effect_values=np.einsum('tsaf,ca->tscf',P,contrasts)
                if scope=='all' and m=='fixed':
                    for h,t in enumerate(tags):
                        for iseed,s in enumerate(seeds):
                            for ia,a in enumerate(A):
                                parent.append(dict(**meta(t),group=group,arm=a,seed=s,paired=len(keys0),
                                            **dict(zip(stats,P[h,iseed,ia]))))
                for ia,a in enumerate(A):
                    for iseed,s in enumerate(seeds):
                        block=Z[:,iseed,ia]
                        row=dict(mode=m,scope=scope,group=group,arm=a,seed=s,graphs=len(tags),
                            planned=len(tags)*len(keys0),valid=int(mask[:,iseed,ia].sum()),
                            intersection=int(inter[:,iseed].sum()),new_fail=int((mask[:,iseed,0]&~mask[:,iseed,ia]).sum()))
                        for q in stats[:4]:
                            values=get(block,q)
                            row[q]=values.mean()
                            row[q+'_median']=np.median(values);row[q+'_P95']=np.quantile(values,.95)
                            row[q+'_parent95']=np.quantile(values.mean(1),.95)
                            if q!='E':
                                row[q+'_RMSE']=get(block,q+'_RMSE').mean()
                                for suffix in ['near','hit2','hit99','joint']:row[q+'_'+suffix]=int(get(block,q+'_'+suffix).sum())
                                row[q+'_undefined_R2']=int(np.isnan(get(block,q+'_R2')).sum())
                        for k in stats[4:]+['critical_mean_signed']:row[k]=get(block,k).mean()
                        for k in ['z','tension','compression']:
                            row[k+'_peak_MAE']=abs(get(block,'pred_'+k)-get(block,'FE_'+k)).mean()
                        perf.append(row)
                # Per-seed and equally averaged seed effects; resample parents, keeping seeds and arms paired.
                if m!='fixed':continue
                vals=np.concatenate([effect_values,effect_values.mean(1,keepdims=True)],axis=1)
                assert np.allclose(vals[:,:,0]-vals[:,:,1],vals[:,:,3]-vals[:,:,5])
                base=np.concatenate([P,P.mean(1,keepdims=True)],axis=1)
                for j,q in enumerate(stats[:5]):
                    V=vals[:,:,:,j]
                    bs=(boot@V.reshape(len(tags),-1)).reshape(2000,4,len(cn))
                    ci=np.quantile(bs,[.025,.975],axis=0)
                    for iseed,s in enumerate([*seeds,'mean']):
                        for ic,c in enumerate(cn):
                            diff=V[:,iseed,ic].mean()
                            denom=None if ic==2 else (base[:,iseed,:,j]@np.maximum(contrasts[ic],0)).mean()
                            effect.append(dict(scope=scope,group=group,seed=s,q=q,contrast=c,
                                parents=len(tags),common_per_seed=len(tags)*len(keys0),step=20000,delta=diff,
                                delta_pp=100*diff if j<4 else '',gain=diff/denom if denom is not None and denom>1e-12 else '',
                                lo=ci[0,iseed,ic],hi=ci[1,iseed,ic]))
    table('performance.csv',perf);table('parents.csv',parent);table('paired_effects.csv',effect)
    lookup={(r['mode'],r['scope'],r['group'],r['arm'],r['seed']):r for r in perf}
    timeline={(r['arm'],int(r['seed']),int(r['step'])):r for r in rows('learning.csv')}
    for r in rows('runs.csv'):
        a,s=r['arm'],int(r['seed'])
        for m in modes:
            hist=timeline[a,s,int(r[m])]
            for k,n in [('template','template'),('inner','primary')]:
                actual=lookup[m,'ID',k,a,s]['E']
                assert abs(float(hist[n])-actual)<1e-10,(m,a,s,k,actual,hist)
                check.append(dict(mode=m,arm=a,seed=s,step=r[m],group=k,from_vectors=actual,logged=hist[n],diff=actual-float(hist[n])))
    table('selection_checks.csv',check)
    for a in A:
        d={}
        for k,c,name in [('inner','E','primary'),('template','E','template'),('template','N','template_N'),
                         ('inner','E_parent95','parent_P95'),('inner','N_parent95','axial_P95')]:
            d[name]=np.array([lookup['fixed','ID',k,a,s][c] for s in seeds])
        if a=='B00':ref=d
        gains=1-d['primary']/ref['primary']
        for j,s in enumerate(seeds):protection.append(dict(arm=a,seed=s,gain=gains[j],**{k:u[j] for k,u in d.items()}))
        degrade={k+'_degradation':d[k].mean()/ref[k].mean()-1 for k in ['template','template_N','parent_P95']}
        rr=[lookup['fixed','ID',k,a,s] for s,k in product(seeds,('template','inner'))]
        valid=all(v['planned']==v['intersection'] and not v['new_fail'] for v in rr)
        passed=bool(valid and np.median(gains)>=.05 and (gains>0).sum()>=2 and max(degrade.values())<=.05)
        ci=next((r for r in effect if r['scope']=='ID' and r['group']=='inner' and r['q']=='E' and r['seed']=='mean' and r['contrast']=='B00-'+a),None)
        decisions.append(dict(arm=a,paired=sum(v['intersection'] for v in rr),new_fail=sum(v['new_fail'] for v in rr),
            **{k:v.mean() for k,v in d.items()},median_gain=np.median(gains),improved=int((gains>0).sum()),**degrade,D=int(passed),
            ci_low=ci['lo'] if ci else '',ci_high=ci['hi'] if ci else '',cross_zero=int(ci['lo']<=0<=ci['hi']) if ci else ''))
    table('D_by_seed.csv',protection);table('D.csv',decisions)
    chosen=winners(decisions,comparable_times(rows('runs.csv'),read('budget.json')['device']))
    print('selection',chosen)
    result=dict(selected=chosen[0] if len(chosen)==1 else None,condition_A=read('bounds_gate.json')['A']>0,
        condition_B=any(sum(int(r['condition']) for r in rows('condition_B.csv') if r['q']==q)>=2 for q in Q),
        bootstrap=2000,seed=3104,failures=int((~ok).sum()),fixed_intersection=int(common[0,:,:,:50].sum()))
    if len(chosen)>1:result['tied']=chosen
    dump('D.json',result)
if __name__=='__main__':summary()

