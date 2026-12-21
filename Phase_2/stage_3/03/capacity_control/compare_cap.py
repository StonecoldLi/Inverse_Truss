"""Capacity comparison. B00, B01 and B11 scores are read from the prior release."""
from cap_plan import *
from effects03 import stats,cols,groups,resample,modes
arms=('B00','B01','B01W','B11')
comparisons=((0,1),(0,2),(0,3),(1,2),(2,3),(1,3))
families=['inner','inner_S','inner_W','template','Cprime','outer','outer_S','outer_W','local','patch','point','Y','Y_S','Y_W','aux']
splits={'ID':sel,'large':[t for t in dv if t not in sel]}
def join():
    shape=(3,30,3,4,54)
    seen=np.zeros(shape,bool);ok=seen.copy();X=np.full(shape+(len(cols),),np.nan)
    reasons={};steps={(r['arm'],int(r['seed']),m):int(r[m]) for r in rows('runs.csv')+rows(P/'runs.csv') for m in modes}
    for j,t in enumerate(dv):
        for root,allowed in [(Path('.'),('B00','B01','B11')),(P,('B01W',))]:
            f=root/'scores'/(t+'.csv')
            for r in rows(f) if (R/f).is_file() else []:
                a=r['arm']
                if a not in allowed:continue
                s=int(r['seed']);m=r['mode'];k=r['key']
                ix=(modes.index(m),j,seeds.index(s),arms.index(a),evalkeys.index(k))
                assert not seen[ix] and r['tag']==t and steps[a,s,m]==int(r['step'])
                seen[ix]=True
                if r['valid']!='1':
                    reasons[ix]=r.get('reason') or 'declared_failure'
                    continue
                X[ix]=[float(r[c]) if r[c] else np.nan for c in cols]
                if not np.isfinite(X[ix][:8]).all():
                    reasons[ix]='nonfinite'
                    continue
                assert abs(X[ix][0]-X[ix][1:4].mean())<1e-12
                for q,d in zip(Q,o.FLOOR):
                    assert int(r[q+'_hit2'])==int(float(r[q+'_norm'])>d and float(r[q])<=.02)
                ok[ix]=True
    fails=[]
    for m,j,s,a,k in np.argwhere(~ok):
        ix=(m,j,s,a,k)
        fails.append(dict(mode=modes[m],tag=dv[j],seed=seeds[s],arm=arms[a],key=evalkeys[k],
            reason=reasons.get(ix,'missing_row'),new_vs_B00=int(ok[m,j,s,0,k]),new_vs_B01=int(ok[m,j,s,1,k]),new_vs_B01W=int(ok[m,j,s,2,k]),new_vs_B11=int(ok[m,j,s,3,k])))
    coverage=[]
    for name,tags in splits.items():
        js=[dv.index(t) for t in tags]
        for m,s,g in product(range(3),range(3),['inner','template','Cprime','outer','local','Y','aux']):
            ix=list(groups[g]);v=ok[m,js,s][:,:,ix];complete=v.all(1)
            for a,b in comparisons:
                both=v[:,a]&v[:,b]
                values=X[m,js,s][:,:,ix,0]
                coverage.append(dict(scope=name,group=g,seed=seeds[s],mode=modes[m],contrast=arms[a]+'-'+arms[b],
                        planned=both.size,ref_ok=v[:,a].sum(),candidate_ok=v[:,b].sum(),common=both.sum(),all_arms=complete.sum(),
                        new_fail=(v[:,a]&~v[:,b]).sum(),lost_ref=(~v[:,a]&v[:,b]).sum(),
                        observed_delta_E=(values[:,a]-values[:,b])[both].mean() if both.any() else ''))
    table(P/'coverage.csv',coverage)
    dump(P/'pair_status.json',dict(planned=int(ok.size),valid=int(ok.sum()),missing=int((~seen).sum()),
        fixed_common=int(ok[0,:,:,:,:50].all(2).sum()),failures=fails,complete=bool(ok.all())))
    if fails:
        table(P/'failed_keys.csv',fails)
        raise ValueError('incomplete pairs, see coverage and failed_keys')
    return X,steps

def summarize():
    X,steps=join()
    perf=[];effects=[];parents=[];checkpoints=[]
    history={(r['arm'],int(r['seed']),int(r['step'])):r for r in rows('learning.csv')+rows(P/'learning.csv')}
    for scope,tags in splits.items():
        boot=resample(tags)
        for im,m in enumerate(modes):
            block=X[im,[dv.index(t) for t in tags]]
            for g in families:
                ix=list(groups[g])
                v=block[:,:,:,ix,:];u=v[...,:8].mean(3)
                for a,s in product(range(len(arms)),range(3)):
                    col=v[:,s,a]
                    rec=dict(scope=scope,group=g,mode=m,arm=arms[a],seed=seeds[s],step=steps[arms[a],seeds[s],m],
                             parents=len(tags),common=len(tags)*len(ix))
                    for j,q in enumerate(stats):
                        r=col[...,j]
                        rec[q]=r.mean()
                        if j<4:
                            rec[q+'_median']=np.median(r);rec[q+'_P95']=np.quantile(r,.95);rec[q+'_parent95']=np.quantile(r.mean(1),.95)
                    for q in Q:
                        rec[q+'_RMSE']=col[...,cols.index(q+'_RMSE')].mean()
                        for suffix in ['near','hit2','hit99','joint']:
                            key=q+'_'+suffix;rec[key]=int(col[...,cols.index(key)].sum())
                        rec[q+'_undefined_R2']=int(np.isnan(col[...,cols.index(q+'_R2')]).sum())
                    rec['critical_mean_signed']=col[...,cols.index('critical_mean_signed')].mean()
                    for k in ['z','tension','compression']:
                        rec[k+'_peak_MAE']=abs(col[...,cols.index('pred_'+k)]-col[...,cols.index('FE_'+k)]).mean()
                    perf.append(rec)
                    if scope=='ID' and g in ('inner','template'):
                        log=history[arms[a],seeds[s],rec['step']]
                        logged=float(log['primary' if g=='inner' else 'template'])
                        assert abs(rec['E']-logged)<1e-10
                        checkpoints.append({k:rec[k] for k in ('group','mode','arm','seed','step','E')}|dict(logged=logged,diff=rec['E']-logged))
                    if m=='fixed':
                        for j,t in enumerate(tags):
                            parents.append(dict(**meta(t),group=g,arm=arms[a],seed=seeds[s],common=len(ix),**dict(zip(stats,u[j,s,a]))))
                if m!='fixed':continue
                raw=np.concatenate([u[...,:4],u[...,:4].mean(1,keepdims=True)],axis=1)
                for a,b in comparisons:
                    diff=raw[:,:,a]-raw[:,:,b]
                    sampled=(boot@diff.reshape(len(tags),-1)).reshape(2000,4,4)
                    lo,hi=np.quantile(sampled,[.025,.975],axis=0)
                    for s,seed in enumerate([*seeds,'mean']):
                        for j,q in enumerate(stats[:4]):
                            old=raw[:,s,a,j].mean();new=raw[:,s,b,j].mean()
                            effects.append(dict(scope=scope,group=g,seed=seed,q=q,contrast=arms[a]+'-'+arms[b],
                                step=20000,parents=len(tags),common_per_seed=len(tags)*len(ix),ref=old,candidate=new,
                                delta_pp=100*(old-new),lo_pp=100*lo[s,j],hi_pp=100*hi[s,j],gain=1-new/old if old>1e-12 else '',
                                improved_parents=int((diff[:,s,j]>0).sum())))
    table(P/'performance.csv',perf);table(P/'paired_effects.csv',effects);table(P/'parents.csv',parents)
    table(P/'selection_checks.csv',checkpoints)
    summary=[]
    for scope,m,g,arm in product(splits,modes,families,arms):
        lines=[r for r in perf if (r['scope'],r['mode'],r['group'],r['arm'])==(scope,m,g,arm)]
        assert len(lines)==3
        r=dict(scope=scope,mode=m,group=g,arm=arm,parents=lines[0]['parents'],seeds=3)
        for c in list(lines[0])[7:]:
            add=c=='common' or c.endswith(('_near','_hit2','_hit99','_joint','_undefined_R2'))
            values=[l[c] for l in lines]
            r[c]=sum(values) if add else np.mean(values)
        summary.append(r)
    table(P/'summary.csv',summary)
    # Reconcile the unchanged B01-B11 with its original fixed-step estimates and intervals.
    old={(r['scope'],r['group'],str(r['seed']),r['q']):r for r in rows('paired_effects.csv') if r['contrast']=='B01-B11'}
    deviations=[]
    for r in effects:
        if r['contrast']!='B01-B11':continue
        orig=old[r['scope'],r['group'],str(r['seed']),r['q']]
        deviations.extend(abs(r[c+'_pp']-float(orig[c])*100) for c in ['delta','lo','hi'])
    assert max(deviations)<1e-10
    envelope=[]
    ref=rows('envelopes.csv')+rows(P/'envelopes.csv')
    for scope,tags in splits.items():
        for arm,m,s,sign in product(arms,modes,seeds,['tension','compression']):
            w=[v for v in ref if v['tag'] in tags and v['arm']==arm and v['mode']==m and v['seed']==str(s) and v['sign']==sign]
            assert len(w)==len(tags)
            envelope.append(dict(scope=scope,arm=arm,mode=m,seed=s,sign=sign,parents=len(tags),
                hits=sum(int(v['control_hits']) for v in w),eligible=sum(int(v['eligible']) for v in w),
                mean_parent_hit=np.mean([int(v['control_hits'])/int(v['eligible']) for v in w]),
                mean_parent_MAE_N=np.mean([float(v['MAE']) for v in w])))
    table(P/'envelope_summary.csv',envelope)
    dump(P/'reconciliation.json',dict(n_previous_values=len(deviations),max_previous_pp=max(deviations),
        selection_max=max(abs(r['diff']) for r in checkpoints),bootstrap=2000,seed=3104))
    for r in effects:
        if r['group']=='inner' and r['scope']=='ID' and r['q']=='E' and r['seed']=='mean':print(r)
if __name__=='__main__':summarize()

