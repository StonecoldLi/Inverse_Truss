"""D for B11L against B11 and separate comparison against the original B00. No reselection."""
from long_model import *
from effects03 import resample
def analyze():
    plan=read(P/'plan.json')
    assert plan['old_D']==sha('D.json') and plan['D_ref']=='B11'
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
    for comp in ['B11-B11L','B00-B11L','B00-B11']:
        ref,arm=comp.split('-')
        view=[r for r in cov if r['contrast']==comp]
        n=sum(int(r['common']) for r in view);new=sum(int(r['new_fail']) for r in view)
        assert len(view)==6 and n==1836 and all(int(r['common'])==int(r['planned'])==int(r['all3']) for r in view)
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
        report.append(dict(kind='D' if ref=='B11' else 'P0_baseline',ref=ref,arm=arm,contrast=comp,paired=n,
            new_fail=new,**{k:v.mean() for k,v in w.items()},median_gain=np.median(gain),improved=same,**deg,
            D=int(all(rules.values())),failed_rules='|'.join(k for k,v in rules.items() if not v),
            delta_pp=e['delta_pp'],lo_pp=e['lo_pp'],hi_pp=e['hi_pp'],cross_zero=int(float(e['lo_pp'])<=0<=float(e['hi_pp']))))
    # Check D against the original decisions before applying the same code to the new arm.
    for r in report:
        if r['contrast']=='B00-B11':
            old=next(t for t in rows('D.csv') if t['arm']==r['arm'])
            for k in set(r)&set(old)-{'arm'}:assert abs(float(r[k])-float(old[k]))<1e-11,(k,r[k],old[k])
    table(P/'D_by_seed.csv',each);table(P/'D.csv',report)
    print('Original D unchanged',read('D.json')['selected'])
    for r in report:print(r['contrast'],r['D'],r['failed_rules'],r['median_gain'],r['improved'],*[r[k] for k in deg])
if __name__=='__main__':
    analyze()


