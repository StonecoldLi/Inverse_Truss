"""06.1A evidence accounting. No inference, training, or solves."""
from base06 import *
from collections import Counter

def avg(rows,k):
    return float(np.mean([float(r[k]) for r in rows]))
def mx(rows,k):
    return max(abs(float(r[k])) for r in rows if r[k]!='')
def cnt(rows,k):
    return sum(int(r[k]) for r in rows)
def audit():
    A0=read('representation.csv');Z=read('recovery_checks.csv')
    cross=keyed(read('independent.csv'),'tag','key')
    actu=keyed(Z,'tag','key','seed')
    counts=[];variance=[];exceptions=[];keyflags=[]
    for x in A0:
        g=x['group'];key=x['tag'],x['key'];ind=cross.pop(key)
        rows=[actu.pop((*key,str(s))) for s in seeds]
        assert all(z['group']==g and z['common']=='1' and z['new_fail']=='0' for z in rows)
        base=dict(group=g,tag=x['tag'],key=x['key'])
        for z in rows:
            assert z['direct_u']==z['recovered_u'] and z['direct_equil']==z['recovered_equil']
            assert float(z['u_change'])==float(z['free_change'])==0.
            assert float(z['recovered_constitutive'])==float(z['recovered_reaction'])==0.
        for q in 'uNRJ':
            t=q+'_'
            results=[float(x[t+k]) for k in ['sq10','sq12','sq14','alt_sq10','alt_sq12','alt_sq14','bal_sq12']]
            ranks=[int(x[t+k]) for k in ['rank10','rank12','rank14','alt_rank10','alt_rank12','alt_rank14','bal_rank12']]
            assert np.isfinite(results).all() and min(results)>=0
            norms=[float(x[h+'_norm']) for h in Q]
            if q!='J':
                j=Q.index(q)
                assert float(x[q+'_den'])==max(norms[j],floors[j])
                near=norms[j]<=floors[j]
            else:near=any(n<=f for n,f in zip(norms,floors))
            assert int(near)==int(x[t+'near'])
            actual=[float(z['direct_'+q])**2 if q!='J' else np.mean([float(z['recovered_'+h])**2 for h in Q]) for z in rows]
            assert abs(np.mean(actual)-float(x[t+'actual_sq_mean']))<1.e-12
            assert min(actual)>=max(results[:6])-1e-9,(key,q)
            assert float(x[t+'min_gap_all'])>=-1e-9
            if int(x[t+'reliable']):
                assert len(set(ranks))==1 and max(results)-min(results)<1e-9
                assert int(ind[t+'gelsy_rank'])==ranks[1] and float(ind[t+'gelsy_diff'])<1e-9
            is_over=bool(int(x[t+'reliable']) and not near and min(results)>.000400001)
            assert is_over==bool(int(x[t+'over2']))
            reason=[]
            if int(x[t+'rank_changed']):reason.append('rank_changed')
            if not int(x[t+'reliable']):reason.append('sensitive')
            if int(x[t+'critical']):reason.append('threshold')
            if near:reason.append('near')
            if q=='N' and not is_over:reason.append('N_not_over')
            if reason:
                exceptions.append(dict(**base,channel=q,reason='|'.join(reason),
                    rank10=ranks[0],rank12=ranks[1],rank14=ranks[2],gelsy_rank=ind[t+'gelsy_rank'],
                    sq10=results[0],sq12=results[1],sq14=results[2],bal_sq12=results[6],
                    gelsy_sq=ind[t+'gelsy_sq'],actual_sq=np.mean(actual),reliable_over=int(is_over)))
        keyflags.append(dict(**base,**{q+'_'+s:x[q+'_'+s] for q in 'uNRJ' for s in ('over2','rank_changed','critical','near')}))
    assert not cross and not actu and len(A0)==930 and len(Z)==2790
    for g,n in groups.items():
        a=[x for x in A0 if x['group']==g];z=[x for x in Z if x['group']==g]
        assert len(a)==n and len(z)==3*n
        for q in 'uNRJ':
            t=q+'_'
            rec=dict(group=g,channel=q,loads=n,seed_keys=len(z),cols=int(a[0][t+'cols']),
                min_rank12=min(int(x[t+'rank12']) for x in a),max_rank12=max(int(x[t+'rank12']) for x in a),
                reliable=cnt(a,t+'reliable'),rank_changed=cnt(a,t+'rank_changed'),critical=cnt(a,t+'critical'),
                near=cnt(a,t+'near'),reliable_over=cnt(a,t+'over2'),
                max_spread=mx(a,t+'spread'),max_cross=mx(a,t+'check_diff'),max_balanced_diff=mx(a,t+'bal_diff'),
                min_sq12=min(float(x[t+'sq12']) for x in a),
                min_gap_all=min(float(x[t+'min_gap_all']) for x in a))
            for cut in ('10','12','14'):
                rec['mean_sq'+cut]=avg(a,t+'sq'+cut)
                rec['over_raw'+cut]=sum(float(x[t+'sq'+cut])>.0004 and x[t+'near']=='0' for x in a)
            rec.update(actual_sq_mean=avg(a,t+'actual_sq_mean'),gap_sq12=avg(a,t+'gap12'))
            for s in seeds:rec['actual_sq_'+str(s)]=avg(a,t+'actual_sq_'+str(s))
            rec.update(mean_min_error12=avg(a,t+'min_error12') if q!='J' else '',
                actual_error=avg(z,'direct_'+q) if q!='J' else '',
                actual_hit2=cnt(z,'direct_'+q+'_hit2') if q!='J' else '',
                actual_ms_over=sum(float(r['recovered_MS'])>.0004 for r in z) if q=='J' else '')
            counts.append(rec)
        variance.append(dict(group=g,loads=n,keys=len(z),failures=cnt(z,'new_fail'),
            E_worse=sum(float(r['recovered_E'])>float(r['direct_E']) for r in z),
            N_worse=sum(float(r['recovered_N'])>float(r['direct_N']) for r in z),
            R_worse=sum(float(r['recovered_R'])>float(r['direct_R']) for r in z),
            min_direct=avg(a,'direct_min_MS12'),direct=avg(z,'direct_MS'),
            min_joint=avg(a,'J_sq12'),recovered=avg(z,'recovered_MS'),
            **{k:mx(z,k) for k in ('FE_N','FE_R','FE_endpoint_N','FE_endpoint_R','FE_free','FE_endpoint_free',
               'free_cross','u_change','free_change','recovered_N_cross','recovered_R_cross','space_max','joint_sq_check',
               'R_target_check','axial_cross_abs_N')}))
    table('bound_summary.csv',counts);table('check_summary.csv',variance)
    table('exceptions.csv',exceptions);table('bound_keys.csv',keyflags)
    env=read('envelopes.csv'); e=[]
    for g,n in [('dev_template',18),('train_template',9)]:
        for sign in ('tension','compression'):
            for method in ('direct','recovered'):
                for seed in ('11','29','47','mean'):
                    sub=[r for r in env if r['group']==g and r['method']==method and r['sign']==sign and (r['seed']==seed or seed=='mean')]
                    assert len(sub)==n*(3 if seed=='mean' else 1)
                    e.append(dict(group=g,sign=sign,method=method,seed=seed,graphs=n,MAE_N=avg(sub,'MAE_N'),
                            control_rate=avg(sub,'control_rate'),ties=cnt(sub,'tied'),eligible=cnt(sub,'eligible')))
    table('envelope_summary.csv',e)
    c=read('independent.csv')
    limits=('space_max','joint_sq_check','FE_N','FE_R','FE_endpoint_N','FE_endpoint_R','FE_free','FE_endpoint_free',
        'free_change','u_change','free_cross','recovered_N_cross','recovered_R_cross','growth_parent_diff','dev_score_diff','physics_diff')
    maxerr={k:mx(Z,k) for k in limits}
    assert max(maxerr.values())<=1e-10
    for col,expect in [('growth_parent_diff',2430),('dev_score_diff',1980),('physics_diff',24)]:
        assert sum(r[col]!='' for r in Z)==expect
    kinds=Counter(r['reason'] for r in exceptions)
    bykey=keyed(A0,'tag','key')
    qr={q:max(float(z[q+'_gelsy_diff']) for z in c if int(bykey[z['tag'],z['key']][q+'_reliable'])) for q in 'uNRJ'}
    results=dict(scope='06.1A',weights='B11 S H+ 20000',counts=groups,planned=2790,common=cnt(Z,'common'),
        loads=930,failed=0,near=sum(cnt(A0,q+'_near') for q in Q),exceptions=kinds,checks=maxerr,
        independent_max_reliable=qr,raw_cross_max=max(r['max_cross'] for r in counts),
        min_actual_minus_bound=min(r['min_gap_all'] for r in counts),
        diagnostic_D=js('diagnostic_D.json')['D'],implementation_verified=True,eligible_B=True,
        started_B=False,updates=0,new_FE=0)
    dump('audit_A.json',results)
    print(results)
if __name__=='__main__':audit()
