"""Joint signs on the pre-existing key set, plus two extremes per subset for review."""
from balance import *
out=P/'evaluation'
def recount():
    rows=read(out/'physics_pairs.csv')
    counts=[];cases=[]
    for g,n in [('ID_inner',216),('dev_template',1620),('large_inner',144)]:
        part=[r for r in rows if r['group']==g]
        assert len(part)==n
        for s in [*seeds,'all']:
            take=[r for r in part if s=='all' or str(s)==r['seed']]
            joint=[r for r in take if r['common']=='1']
            assert len(joint)==len(take)
            for r in joint:
                for m in ['hard','balance']:
                    assert float(r[m+'_equil'])>0
                    np.testing.assert_allclose(float(r[m+'_residual_N'])**2/max(float(r['free_force_N'])**2,FLOOR_N2),
                        float(r[m+'_equil_sq']),rtol=1e-11,atol=1e-14)
            def delta(r,k):return float(r['hard_'+k])-float(r['balance_'+k])
            q=np.array([[delta(r,k) for k in ['equil','E','u','N','R']] for r in joint])
            assert np.isfinite(q).all()
            counts.append(dict(group=g,seed=s,planned=len(take),common=len(joint),
                fail_added=sum(int(r['new_fail']) for r in take),
                **{'improved_'+k:int(i) for k,i in zip(['equil','E','u','N','R'],(q>0).sum(0))},
                improved_equil_worse_E=int(((q[:,0]>0)&(q[:,1]<0)).sum()),
                both_improved=int(((q[:,0]>0)&(q[:,1]>0)).sum()),
                balance_equil_gt_one=sum(float(r['balance_equil'])>1 for r in joint),
                min_balance_equil=min(float(r['balance_equil']) for r in joint)))
            if s!='all':continue
            for label,r in [('largest_E_loss_despite_residual_gain',min((r for r in joint if delta(r,'equil')>0),key=lambda r:delta(r,'E'))),
                            ('largest_residual_increase',min(joint,key=lambda r:delta(r,'equil')))]:
                cases.append(dict(reason=label,**{k:r[k] for k in ('group','tag','parent','key','seed','force_sha','step')},
                    **{m+'_'+q:r[m+'_'+q] for m in ['hard','balance'] for q in ('E','equil','u','N','R','critical_MAE','dPi_ratio_FE')}))
    return counts,cases
if __name__=='__main__':
    counts,cases=recount()
    table(out/'paired_counts.csv',counts)
    table(out/'counterexamples.csv',cases)
    for r in counts[3::4]:print(r)

