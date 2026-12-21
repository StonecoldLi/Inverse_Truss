"""04.3 paired effects. No selection, no resampling of one-parent cells."""
from plan43 import *
def values(rs,k):
    y=np.array([float(r[k]) for r in rs]);assert np.isfinite(y).all()
    return y
def average(rs,k):return float(values(rs,k).mean())
def ratio(rs):
    ref=average(rs,'original_E')
    assert ref>1e-12
    return average(rs,'E')/ref-1
def summary(rs):
    assert rs and all(int(a['common'])==int(a['valid'])==int(a['original_valid'])==1 and not int(a['new_failure']) for a in rs)
    ts=sorted(set(a['tag'] for a in rs));seeds=sorted(set(a['seed'] for a in rs))
    keys=sorted(set(a['key'] for a in rs))
    assert len(ts)*len(seeds)*len(keys)==len(index(rs,'tag','key','seed'))
    per_t=[[r for r in rs if r['tag']==t] for t in ts];per_s=[[r for r in rs if r['seed']==s] for s in seeds]
    by_s=[ratio(v) for v in per_s];by_t=[ratio(v) for v in per_t]
    out=dict(parents=len(ts),planned=len(rs),common=len(rs),new_failure=sum(int(r['new_failure']) for r in rs),
        original_E=average(rs,'original_E'),E=average(rs,'E'),gain_pp=100*average(rs,'gain_E'),
        deterioration=ratio(rs),seed_median=np.median(by_s),parent_median=np.median(by_t),
        case_median=np.median(values(rs,'deterioration')),parents_above20=sum(x>.2 for x in by_t))
    for k in ['E','u','N','R','delta_E','delta_u','delta_N','delta_R']:
        out[k]=average(rs,k)
        for label,f in [('median',.5),('P95',.95)]:
            out[k+'_'+label]=np.mean([np.quantile(values(v,k),f) for v in per_s])
    for k in ['equil','constitutive','reaction','critical_mean_signed','critical_MAE','critical_max_abs']:
        out[k]=average(rs,k)
    for k in ['z','tension','compression']:
        out[k+'_peak_MAE']=np.mean(abs(values(rs,'FE_'+k)-values(rs,'pred_'+k)))
    for q in b.Q:
        for suffix in ('_FE_change_rel','_pred_change_rel','_FE_change_norm','_pred_change_norm'):
            out[q+suffix]=average(rs,q+suffix)
        out['original_'+q]=average(rs,'original_'+q)
        for k in (q,'delta_'+q):
            out[k+'_RMSE']=average(rs,k+'_RMSE')
            out[k+'_abs']=average(rs,k+'_abs')
            for suf in ('_near','_hit2','_hit99','_joint'):out[k+suf]=int(sum(int(a[k+suf]) for a in rs))
            out[k+'_R2_undefined']=sum(a[k+'_R2']=='' for a in rs)
    if all(r['phase']=='rebuilt' for r in rs):out['rebuild_vs_fixed_pp']=average(rs,'rebuild_vs_fixed_pp')
    return out
def main():
    data=read(R/'condition_pairs.csv')
    keyed=index(data,'condition','phase','tag','key','seed')
    loads=read(HERE/'loads.csv')
    expected={(a['condition'],p,a['tag'],a['key'],str(s)) for a in loads for p in (('fixed','rebuilt') if int(a['changed']) else ('fixed',)) for s in SEEDS}
    assert set(keyed)==expected and len(expected)==243
    out=[];parents=[];decision=[]
    for c in TRIALS:
        fixed=[a for a in data if a['condition']==c and a['phase']=='fixed']
        added=[a for a in data if a['condition']==c and a['phase']=='rebuilt']
        assert len(fixed)==54
        modes=[('fixed',fixed)]
        if added:modes.append(('rebuilt_only',added))
        # For the secondary complete two-load comparison, unchanged rows point to the same fixed result.
        rebuilt=[keyed.get((c,'rebuilt',a['tag'],a['key'],a['seed']),a) for a in fixed]
        for name,rs in modes:
            groups={'all':rs}
            for k in ['key','family','scale']:
                for v in sorted(set(a[k] for a in rs)):groups[v]=[a for a in rs if a[k]==v]
            for scope,z in groups.items():
                for s in (*map(str,SEEDS),'mean'):
                    v=[a for a in z if s=='mean' or a['seed']==s]
                    out.append(dict(condition=c,phase=name,group=scope,seed=s,**summary(v)))
            for t in TAGS:
                part=[a for a in rs if a['tag']==t]
                if part:parents.append(dict(condition=c,phase=name,tag=t,parent=part[0]['parent'],**summary(part)))
        h=summary(fixed);a=summary(rebuilt)
        decision.append(dict(condition=c,fixed=h['planned'],extra=len(added),unchanged_aliases=len(fixed)-len(added),
           original_E=h['original_E'],E=h['E'],gain_pp=h['gain_pp'],delta_E=h['delta_E'],
           **{'deterioration_'+str(s):ratio([r for r in fixed if r['seed']==str(s)]) for s in SEEDS},
           median_seed=h['seed_median'],median_parent=h['parent_median'],median_case=h['case_median'],
           above20_parents=h['parents_above20'],rebuilt_two_load_E=a['E'],rebuilt_two_load_median=a['seed_median'],
           eligible_fixed=int(h['seed_median']>.20),additional_training=0))
    table(HERE/'summary.csv',out);table(HERE/'parents.csv',parents);table(HERE/'threshold.csv',decision)
    for a in decision:print(a['condition'],a['median_seed'],a['above20_parents'],a['rebuilt_two_load_median'])
if __name__=='__main__':main()
