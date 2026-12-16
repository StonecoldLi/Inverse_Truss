"""Per-parent summaries and FD diagnostics only. No archived vectors or FE solves."""
from itertools import product
from responses import TANGENTS, arm, method
from sources import group, mean, records, require, same, table, unique


def fd_checks(lock):
    rows = []
    for tag in lock['E']:
        v = records(f'04/bars/{tag}/fd.csv')
        expected = set(product([tag], lock['fd'][tag], 'MG', ('0.0','0.1'), TANGENTS, 'uNR'))
        require(unique(v,'tag','member','mode','d','model','q').keys() == expected, ('FD roster', tag))
        for r in v:
            coarse, fine = (float(r[k]) for k in ('coarse','fine'))
            ok = (fine <= 1e-5 and fine <= max(.8*coarse,1e-7) and float(r['primal']) <= 1e-8
                  and float(r['ad_vs_jvp'] or 0) <= 1e-8)
            require(ok == int(r['valid']), 'FD threshold')
            r.update(scale=tag.split('_')[2],method=method(r['model']))
        rows.extend(v)
    src = unique(records('04/tables/FD.csv'),'model','q')
    for key,v in group(rows,'model','q').items():
        ref = src.pop(key)
        require(len(v) == int(ref['checks']) and sum(r['valid']=='0' for r in v) == int(ref['failed']), key)
        same(max(float(r['fine']) for r in v),ref['fine'],'FD fine')
    require(not src and len(rows)==14040, 'FD coverage')
    out = []
    for (m,s,mode,d,q),v in sorted(group(rows,'method','scale','mode','d','q').items()):
        out.append(dict(arm=arm(m),method=m,scale=s,mechanism=mode,d=d,q=q,load='C06',
                        parents=len(group(v,'tag')),seeds=len(group(v,'model')),checks=len(v),
                        failed=sum(r['valid']=='0' for r in v),fine_max=max(float(r['fine']) for r in v)))
    table('fd',out)
    return dict(checks=len(rows), failed=sum(r['failed'] for r in out), fine_max=max(r['fine_max'] for r in out))


def main_bars(lock):
    counts = ('total','strong','valid','strong_valid','negative','near','good90','precise','wins')
    roles = ('all','upper_chord','lower_chord','web')
    rows = []
    for tag in lock['E']:
        v = records(f'04/bars/{tag}/parents.csv')
        expected = set(product([tag], TANGENTS,'MG',('0.0','0.1'),'uNR',roles))
        require(unique(v,'tag','model','mode','d','q','role').keys()==expected, ('E roster',tag))
        for r in v:
            r['method'] = method(r['model'])
            require(r['scale'] == tag.split('_')[2], 'E scale')
        for g in group(v,'model','mode','d','q').values():
            all_roles, = [r for r in g if r['role']=='all']
            for k in counts:
                require(2*int(all_roles[k]) == sum(int(r[k]) for r in g), ('role sums',k))
        for g in group(v,'mode','q','role').values():
            require(len(group(g,'total','strong')) == 1, 'different FE populations')
        for g in group(v,'model','mode','q','role').values():
            require(len(group(g,'wins','relative','weak_abs')) == 1, 'duplicated increment disagrees')
        rows.extend(v)
    src = unique(records('04/tables/E_breakdown.csv'),'method','scale','mode','q','role','d')
    main = unique(records('04/tables/3-2.csv'),'method','mode','q','d')
    bar, direction = [], []
    for (m,mode,q,role,d),g in sorted(group(rows,'method','mode','q','role','d').items()):
        for sc,v in [(('all',),g), *sorted(group(g,'scale').items())]:
            key = (m,sc[0],mode,q,role,d)
            ref = src.pop(key)
            seeds = len(group(v,'model'))
            num = {k:sum(int(r[k]) for r in v) for k in counts}
            num['weak'] = num['total']-num['strong']
            stats = {}
            for k in ('relative','weak_abs','cos','ratio'):
                a = [mean(r[k] for r in vals) for vals in group(v,'tag').values()]
                stats[k] = mean(a)
                stats[k+'_n'] = sum(x is not None for x in a)
            validate = dict(seeds=seeds,parents=len(group(v,'tag')),**num,**stats)
            for k,x in validate.items():
                same(x,ref[k],(key,k))
            if sc[0]=='all' and role=='all':
                other = main.pop((m,mode,q,d))
                for k,x in validate.items():
                    if k in other:
                        same(x,other[k],('3-2',key,k))
            common = dict(arm=arm(m),method=m,scale=sc[0],mechanism=mode,load='C06',q=q,role=role,
                          parents=validate['parents'],seeds=seeds,bars_per_seed=num['total']//seeds,
                          strong_per_seed=num['strong']//seeds,total=num['total'],strong=num['strong'],weak=num['weak'])
            if d=='0.1':
                bar.append(dict(**common,interval='0->0.10',wins=num['wins'],relative=stats['relative'],
                                strong_parents=stats['relative_n'],weak_abs=stats['weak_abs'],
                                weak_parents=stats['weak_abs_n'],unit='m' if q=='u' else 'N'))
            sv = num['strong_valid']
            direction.append(dict(**common,d=d,valid=num['valid'],near=num['near'],strong_valid=sv,
                                  strong_invalid=num['strong']-sv,valid_parents=stats['cos_n'],
                                  cos=stats['cos'],ratio=stats['ratio'],negative=num['negative'],
                                  negative_fraction=num['negative']/sv if sv else None,
                                  good90=num['good90'],precise=num['precise']))
    require(not src and not main and len(direction)==2880, 'E breakdown coverage')
    table('bars',bar)
    table('directions',direction)
    # Neither sums of strata nor two copies of the same finite increment enter these totals.
    once = [r for r in direction if r['role']=='all' and r['scale']=='all']
    stats = {k:sum(r[k] for r in once) for k in ('total','strong','strong_valid','strong_invalid','near')}
    require(stats['total']==8211840 and stats['strong_invalid']==18, 'all-bar coverage')
    stats['empty_role_executions'] = sum(r['role']!='all' and int(r['strong_valid'])==0 for r in rows)
    return stats


def supplementary(lock):
    # A is a linked M derivative, without a new FD trial. Pure wind also has just one shared tangent.
    fixed = records('04/tables/E_fixed_A.csv')
    require(len(fixed)==240 and all(float(r['force_diff_N'])==0 and float(r['stiffness_rel'])<1e-12
                                    for r in fixed), 'fixed-A equivalence')
    out = []
    for source in ('E_A_linked','E_secondary'):
        rows = records('04/tables/'+source+'.csv')
        require(len(rows)==7020 and {r['model'] for r in rows}==TANGENTS, 'secondary coverage')
        unique(rows,'tag','member','load','mechanism','d','model','q')
        for r in rows:
            require(r['tag'] in lock['E'], 'supplementary tag')
            r.update(method=method(r['model']),scale=r['tag'].split('_')[2])
            if source == 'E_A_linked':
                require(r['member'] in lock['fd'][r['tag']] and r['equivalent']=='M','A linkage')
                r.update(scope='single',valid=int(r['valid']),strong=int(r['strong']))
            else:
                require((float(r['delta'])>float(r['tau'])) == (r['strong']=='True'), 'extra signal')
                r.update(strong=int(r['strong']=='True'), valid=int(r['near']=='False'))
        for (m,scope,load,mode,d,q),g in sorted(group(rows,'method','scope','load','mechanism','d','q').items()):
            for sc,v in [(('all',),g), *sorted(group(g,'scale').items())]:
                use = [r for r in v if r['strong'] and r['valid']]
                by = group(use,'tag')
                seeds = len(group(v,'model'))
                out.append(dict(arm=arm(m),method=m,source=source,scale=sc[0],scope=scope,load=load,
                                mechanism=mode,d=d,q=q,parents=len(group(v,'tag')),seeds=seeds,
                                probes_per_seed=len(v)//seeds,total=len(v),strong=sum(r['strong'] for r in v),
                                weak=sum(1-r['strong'] for r in v),strong_valid=len(use),valid_parents=len(by),
                                negative=sum(float(r['cos'])<0 for r in use),
                                cos=mean(mean(r['cos'] for r in a) for a in by.values()),
                                ratio=mean(mean(r['ratio'] for r in a) for a in by.values())))
    return dict(rows=table('supplementary',out), empty=sum(r['strong_valid']==0 for r in out))
