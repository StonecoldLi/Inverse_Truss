"""C06 only. N=observed new, O=original feature. All comparisons retain the new support."""
from cross14 import *
from collections import Counter
from itertools import product

METRICS=('u','N','R','E','equil','constitutive','reaction','critical_MAE','support_abs_error_N')
EDGES=(('type_at_new_factor','NN','ON'),('type_at_old_factor','NO','OO'),
       ('factor_at_new_type','NN','NO'),('factor_at_old_type','ON','OO'))
def avg(items,key):
    return float(np.mean([float(r[key]) for r in items]))
def aggregate(items,old=False):
    assert items
    out=dict(n=len(items),parents=len({r['parent'] for r in items}))
    for k in METRICS+('support_FE_Rz_N','support_pred_Rz_N','support_signed_error_N'):
        if k in items[0]:out[k]=avg(items,k)
    for k in ('E','u','N','R'):
        out[k+'_median'],out[k+'_P95']=np.quantile([float(r[k]) for r in items],[.5,.95])
        if k!='E':
            out[k+'_RMSE']=avg(items,k+'_RMSE')
            for j in ('hit2','hit99','joint','near'):out[k+'_'+j]=sum(int(r[k+'_'+j]) for r in items)
            out[k+'_undefined_R2']=sum(r[k+'_R2']=='' for r in items)
    if not old:out['duplicate_rows']=sum(bool(r['duplicate_of']) for r in items)
    return out

def build():
    history()
    a=read(R/'support_cross.csv');o=read(HERE/'original.csv')
    rows=index(a,'tag','seed','cell')
    base=index(o,'tag','seed')
    tests=index(read(HERE/'checks.csv'),'tag','seed')
    inputs=index(read(HERE/'inputs.csv'),'tag')
    ref=index((x for x in read(D/'condition_pairs.csv') if x['condition']=='support' and x['key']=='C06' and x['phase']=='fixed'),'tag','seed')
    assert len(rows)==108 and set(base)==set(tests)==set(ref) and len(base)==27
    assert len(inputs)==9 and len({v['parent'] for v in inputs.values()})==9
    assert all(r['key']=='C06' and r['step']=='20000' and r['common']==r['valid']=='1' and r['new_fail']=='0' for r in a)
    assert sum(bool(x['duplicate_of']) for x in a)==54 and sum(int(r['formal']) for r in a)==27
    assert len({(r['tag'],r['seed'],r['type_code'],r['U_factor']) for r in a})==54
    assert all(abs(float(r['E'])-np.mean([float(r[q]) for q in Q]))<1e-12 for r in a)
    assert all(int(r[q+'_hit2'])==int(float(r[q+'_norm'])>f and float(r[q])<=.02) for r in a for q,f in zip(Q,FLOORS))
    effects=[];interactions=[]
    for (tag,s),old in base.items():
        vals={c:rows[tag,s,c] for c in CELLS}
        family=old['family']; obs=ref[tag,s]
        assert abs(float(old['E'])-float(obs['original_E']))<1e-10
        assert abs(float(vals['NN']['E'])-float(obs['E']))<1e-10
        info=dict(tag=tag,parent=old['parent'],family=family,scale=old['scale'],seed=s,key='C06')
        for c,r in vals.items():
            assert r['duplicate_of']==('NN' if family!='F1' and c!='NN' else '')
            assert abs(float(r['support_abs_error_N'])-abs(float(r['support_pred_Rz_N'])-float(r['support_FE_Rz_N'])))<1e-7
            assert r['type_code']==inputs[tag,]['old_code' if c[0]=='O' else 'new_code']
            assert r['U_factor']==inputs[tag,]['old_factor' if c[1]=='O' else 'new_factor']
        for name,x,y in EDGES:
            u,v=vals[x],vals[y]
            item=dict(**info,contrast=name,reference=x,candidate=y,common=1,duplicate=int(family!='F1'))
            for metric in METRICS:
                p=float(u[metric]);q=float(v[metric])
                item['delta_'+metric]=p-q
                item['gain_'+metric]=(p-q)/p if abs(p)>1e-12 else ''
                if metric in Q+'E':item[metric+'_pp']=100*(p-q)
                if family!='F1' or (name.startswith('factor') and metric in ('N','R','support_abs_error_N')):
                    assert p==q,(tag,name,metric)
            both=(u['global_gate_sha']==v['global_gate_sha'],u['local_gate_sha']==v['local_gate_sha'])
            assert both==((False,False) if family=='F1' and name.startswith('type') else (True,True))
            effects.append(item)
        interactions.append(dict(**info,**{k:float(vals['NN'][k])-float(vals['ON'][k])-
            (float(vals['NO'][k])-float(vals['OO'][k])) for k in METRICS}))
    summary=[];pairs=[];parents=[];parent_pairs=[]
    for family in ('F1','C1','C2'):
        members=[r for r in a if r['family']==family]
        for seed in ('11','29','47','mean'):
            allow=lambda r:r['family']==family and (seed=='mean' or r['seed']==seed)
            for c in ('original',*CELLS):
                subset=[r for r in (o if c=='original' else members) if allow(r) and (c=='original' or r['cell']==c)]
                assert len(subset)==(9 if seed=='mean' else 3)
                stats=aggregate(subset,c=='original')
                if seed=='mean':
                    prior=[z for z in summary if z['family']==family and z['cell']==c]
                    for k in list(stats):
                        if k.endswith(('_median','_P95')):stats[k]=avg(prior,k)
                summary.append(dict(family=family,seed=seed,cell=c,**stats))
            for name,x,y in EDGES:
                sub=[r for r in effects if allow(r) and r['contrast']==name]
                item=dict(family=family,seed=seed,contrast=name,reference=x,candidate=y,n=len(sub),
                          E_improved=sum(r['E_pp']>0 for r in sub),Rz_improved=sum(r['delta_support_abs_error_N']>0 for r in sub))
                for k in METRICS:
                    delta=avg(sub,'delta_'+k)
                    denom=avg([r for r in members if allow(r) and r['cell']==x],k)
                    item['delta_'+k]=delta;item['gain_'+k]=delta/denom if abs(denom)>1e-12 else ''
                    if k in Q+'E':item[k+'_pp']=100*delta
                pairs.append(item)
        for t in sorted({r['tag'] for r in members}):
            entry=inputs[t,]
            info=dict(tag=t,family=family,scale=entry['scale'],node_id=entry['node_id'])
            sub=[r for r in ref.values() if r['tag']==t]
            row=dict(**info,original_E=avg([r for r in o if r['tag']==t],'E'),FE_Rz_N=entry['FE_Rz_N'],
                **{q+'_FE_change_rel':avg(sub,q+'_FE_change_rel') for q in Q})
            for c in CELLS:
                gr=[r for r in members if r['tag']==t and r['cell']==c]
                for k in METRICS:row[c+'_'+k]=avg(gr,k)
            parents.append(row)
            for name,x,y in EDGES:
                sub=[z for z in effects if z['tag']==t and z['contrast']==name]
                parent_pairs.append(dict(**info,contrast=name,reference=x,candidate=y,
                    **{k:avg(sub,k) for k in ('u_pp','N_pp','R_pp','E_pp','delta_equil','delta_support_abs_error_N')}))
    for name,items in [('summary',summary),('effects',effects),('effects_summary',pairs),('interactions',interactions),
                       ('parents',parents),('parent_effects',parent_pairs)]:
        table(HERE/(name+'.csv'),items)
    assert len(effects)==108 and len(interactions)==27
    maxval=lambda data,key:max(float(z[key]) for z in data)
    v=dict(scope='01.4A',load='C06',seeds=SEEDS,dtype='float64',step=20000,index0=199,
        parents=9,original_keys=27,logical_cells=len(a),four_way_common=len(base),new_failures=0,
        effective_cells=54,duplicates=54,control_tuples=18,F1_tuples=9,possible_one_support_cases=9,
        same_force=True,unchanged_controls=True,synchronous_gates=True,direct_NR_factor_invariant=True,
        max_replay_relative=maxval(tests.values(),'replay_relative'),max_score_abs=maxval(tests.values(),'score_max_abs'),
        max_Rz_replay_N=maxval(tests.values(),'Rz_abs_N'),max_offset_diff_N=maxval(a,'Rz_offset_diff_N'),
        max_factored_relative=maxval(a,'manual_rel'),max_free_cross_relative=maxval(a,'free_cross_rel'),
        max_FE_balance=maxval(inputs.values(),'FE_balance'),
        no_ci='one parent per family and scale',FE_solves=0,training_steps=0,section_swap=False,
        completed_A=True,completed_B=False,baseline_replaced=False)
    dump(HERE/'audit.json',v)
    print(v)
if __name__=='__main__':build()
