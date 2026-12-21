"""Recheck 04.1 receipts, freeze training dependencies. No model update."""
from base04 import *
from view04 import View
def check_gate():
    replay=js(R/'s_replay.json')
    assert replay['passed'] and replay['rows']==4860 and not replay['failed'] and replay['training_steps']==0
    assert sha(S/'03/manifest.csv')==replay['manifest_03_sha256']
    assert [(a['seed'],a['index0'],a['step']) for a in replay['checkpoints']]==[(s,199,20000) for s in (11,29,47)]
    assert all(sha(S/f"03/runs/B11_{a['seed']}.npz")==a['weights_sha'] for a in replay['checkpoints'])
    pre=js(R/'six_pass.json');plan=js(R/'design.json')
    assert pre['pass'] and pre['pilot']==samples and pre['keys']==300 and pre['mapdl_sha']==sha(R/'mapdl.csv') and pre['plan']==sha(R/'design.json')
    assert plan['split']==sha(S/'00/split_plan.csv') and plan['slots']==sha(S/'03/healthy_slots.csv')
    grid=read(R/'grid_reserve.csv')
    assert len(grid)==15 and all(a['design_gap']==a['unseen_gap']=='0' for a in grid)
    stab=read(R/'stability.csv')
    large=[r['seat_id'] for r in plan['seats']]
    assert len(stab)==52 and [a['tag'] for a in stab]==large
    assert all(a['full_alias']==a['free_alias']=='D=C01' and float(a['min_pivot'])>0 and float(a['prior_min_eigen'])>0 for a in stab)
    eq=read(R/'equilibrium.csv')
    assert [(a['tag'],a['key']) for a in eq]==[(t,k) for t in large for k in keys]
    worst=max(float(a[k]) for a in eq for k in ['K_free','free_from_N','end_free','constitutive','reaction','K_reaction','reaction_from_N','force_balance','moment_balance','live_direct_u','live_direct_N','live_direct_R'] if a.get(k))
    assert worst<=1e-10
    history=set(a['seat_id'] for a in old.split if a['kind'] in ('parent','excluded') and a['role']!='blocked_condition')
    history.update(a['variant_id'] for a in read(old.OLD/'conditional_closure.csv'))
    assert len(history)==296
    npairs=0
    for t in samples+[t for t in large if t not in samples]:
        obj=js(work(t)/'accepted.json')
        pairs=read(work(t)/('pairs%d.csv'%obj['attempt']))
        assert not obj['errors'] and len(pairs)==len(history) and set(r['left_id'] for r in pairs)==history
        assert all(r['decision']=='distinct' and r['right_id']==t and r['hard_source']=='False' for r in pairs)
        history.add(t);npairs+=len(pairs)
    assert len(history)==348
    denials=read(R/'denials.csv')
    assert len(denials)==72 and all(a['blocked']==a['code_blocked']==a['mixed_blocked']=='1' for a in denials)
    assert len(set((a['tag'],a['code']) for a in denials))==36
    v=View('train');raw=read(R/'cache_checks.csv');split=read(R/'scale_split.csv')
    assert list(v.tags)==[r['tag'] for r in raw]==[r['M_tag'] for r in split] and len(raw)==130
    stat=['pred_u','pred_N','pred_R','err_u','err_N','err_R','objective_abs','stat_rel']
    for a in raw:
        assert sha(R/'stats'/(a['tag']+'.npz'))==a['cache_sha']
        assert all(a[k]=='1' for k in ('raw_equal','shuffle_pass','swap_force_caught','swap_label_caught','swap_cache_caught','wrong_cache_caught'))
        assert max(float(a[k]) for k in stat)<=1e-10
    order=js(R/'order_pass.json')
    assert order['passed'] and order['checked']==960000 and order['verified_slot_receipts']==6500
    assert all(sha(R/file)==digest for file,digest in order['sha'].items())
    for a in order['seeds']:
        seed=a['seed'];f=f'orders/{seed}.npz'
        assert a['checked']==320000 and a['unique_slots']==6500 and a['held_X_exposures']==0
        assert a['order_sha']==sha(R/f) and a['source_sha']==sha(S/'03'/f)
        assert np.array_equal(load(f)['Hplus_index'],old.unpack(S/'03'/f)['Hplus_index'])
    exp=read(R/'exposure.csv');assert len(exp)==390
    index_exp=index(exp,'position','seed')
    table('slot_checks.csv',[dict(a,**{f'n_{s}':index_exp[a['position'],str(s)]['count'] for s in (11,29,47)},
        X_parent=r['X_parent'],S_tag=r['S_tag'],M_parent=r['M_parent'],S_parent=r['S_parent'],state='H',passed=1) for a,r in zip(raw,split)])
    files=['scale_split.csv','grid_reserve.csv','six_pass.json','mapdl.csv','stability.csv','equilibrium.csv','denials.csv','order_pass.json',
           'slot_checks.csv','cache_checks.csv','s_replay.json','s_replay.csv','../03/model03.py','../03/fit03.py','../03/decision.md',
           '../03/coeff_control/decision.md','../03/capacity_control/decision.md','../03/long_control/decision.md']
    stats={name:{k:max(float(a[k]) for a in raw if int(a['shared'])==val) for k in stat} for name,val in [('shared',1),('new',0)]}
    result=dict(passed=True,steps_trained=0,shared=78,incremental=52,n_train=6500,new_keys=len(eq),spatial=52*12,
                excluded_pairs=npairs,positions=order['checked'],X_denied=len(denials),max_physics=worst,cache=stats,
                files={p:sha(R/p) for p in files})
    dump('gate04.json',result)
    print(stats,npairs,'PASS')
if __name__=='__main__':check_gate()
