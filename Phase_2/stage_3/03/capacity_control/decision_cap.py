"""D versus pre-specified B00 and matched H+ diagnostic comparisons. No reselection."""
from cap_plan import *
from effects03 import resample
def by_family():
    # Descriptive split of the same fixed primary comparison. Never used for selection.
    values={(r['tag'],int(r['seed']),r['arm']):float(r['E']) for r in rows(P/'parents.csv')
            if r['group']=='inner' and r['cohort']=='ID'}
    out=[]
    for family in ['F1','C1','C2']:
        tags=[t for t in sel if meta(t)['family']==family]
        assert len(tags)==6
        boot=resample(tags)
        a,b=[np.array([[values[t,s,arm] for s in seeds] for t in tags]) for arm in ('B01W','B11')]
        for i,s in enumerate([*seeds,'mean']):
            x,y=(a[:,i],b[:,i]) if i<3 else (a.mean(1),b.mean(1))
            d=(x-y)*100
            lo,hi=np.quantile(boot@d,[.025,.975])
            out.append(dict(family=family,seed=s,step=20000,parents=len(tags),keys_per_seed=len(tags)*4,
                B01W=x.mean(),B11=y.mean(),delta_pp=d.mean(),lo_pp=lo,hi_pp=hi,improved_parents=int((d>0).sum())))
    table(P/'family_diagnostic.csv',out)
def analyze():
    plan=read(P/'plan.json')
    assert plan['original_D']==sha('D.json') and plan['D_ref']=='B00'
    status=read(P/'pair_status.json')
    assert status['complete'] and status['fixed_common']==4500 and not status['failures']
    def keep(r):return r['scope']=='ID' and r['mode']=='fixed' and r['group'] in ('inner','template')
    perf={(r['arm'],int(r['seed']),r['group']):r for r in rows(P/'performance.csv') if keep(r)}
    cov=[r for r in rows(P/'coverage.csv') if keep(r)]
    effects={r['contrast']:r for r in rows(P/'paired_effects.csv') if r['scope']=='ID' and r['group']=='inner'
        and r['q']=='E' and r['seed']=='mean'}
    report=[];each=[]
    fields=[('inner','E','primary'),('template','E','template'),('template','N','template_N'),
            ('inner','E_parent95','parent_P95'),('inner','N_parent95','axial_P95')]
    def metrics(a):
        return {field:np.array([float(perf[a,s,g][q]) for s in seeds]) for g,q,field in fields}
    for comp in ['B00-B01','B00-B01W','B00-B11']+plan['diagnostic_D_pairs']:
        ref,arm=comp.split('-')
        view=[r for r in cov if r['contrast']==comp]
        n=sum(int(r['common']) for r in view);new=sum(int(r['new_fail']) for r in view)
        assert len(view)==6 and n==1836 and all(int(r['common'])==int(r['planned'])==int(r['all_arms']) for r in view)
        b=metrics(ref);w=metrics(arm)
        gain=1-w['primary']/b['primary']
        deg={k+'_degradation':w[k].mean()/b[k].mean()-1 for k in ('template','template_N','parent_P95')}
        same=int(sum(gain>0))
        rules={'median':np.median(gain)>=.05,'direction':same>=2,'no_new_failure':new==0}
        rules.update({k:e<=.05 for k,e in deg.items()})
        e=effects[comp]
        for i,s in enumerate(seeds):
            each.append(dict(contrast=comp,seed=s,ref_primary=b['primary'][i],gain=gain[i],
                **{k:v[i] for k,v in w.items()}))
        report.append(dict(kind='D' if ref=='B00' else 'matched_Hplus_diagnostic',ref=ref,arm=arm,contrast=comp,paired=n,
            new_fail=new,**{k:v.mean() for k,v in w.items()},median_gain=np.median(gain),improved=same,**deg,
            D=int(all(rules.values())),failed_rules='|'.join(k for k,v in rules.items() if not v),
            delta_pp=e['delta_pp'],lo_pp=e['lo_pp'],hi_pp=e['hi_pp'],cross_zero=int(float(e['lo_pp'])<=0<=float(e['hi_pp']))))
    # Check D against the original decisions before applying the same code to the new arm.
    for r in report:
        if r['kind']=='D' and r['arm'] in ('B01','B11'):
            old=next(t for t in rows('D.csv') if t['arm']==r['arm'])
            for k in set(r)&set(old)-{'arm'}:assert abs(float(r[k])-float(old[k]))<1e-11,(k,r[k],old[k])
    table(P/'D_by_seed.csv',each);table(P/'D.csv',report)
    print('Original D unchanged',read('D.json')['selected'])
    for r in report:print(r['contrast'],r['D'],r['failed_rules'],r['median_gain'],r['improved'],*[r[k] for k in deg])
if __name__=='__main__':
    analyze()
    by_family()

