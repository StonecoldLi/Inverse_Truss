"""00.2. Metadata only. Do not instantiate new geometries, loads or labels."""
from baseline import *

F=('F1','C1','C2')
bands=[(150,500),(501,1000),(1001,2000),(2001,3000),(3001,5000)]

def check_components(hist,res,variants):
    before=js('02/closure.json.gz')
    after=js('02/conditional_closure.json.gz')
    assert not before['quarantined'] and not after['quarantine']
    core=set(hist)|set(res)|set(parents)
    ids=core|set(variants)
    assert len(core)==275 and len(ids)==296
    assert set(before['components'])==core and set(after['components'])==ids
    rep={k:k for k in ids}
    def find(x):
        while x!=rep[x]: x=rep[x]
        return x
    seen=set()
    for pairs,scope,original,n_edges in [(before['pairs'],core,before,6),(after['added_pairs'],ids,after,39)]:
        assert sum(r['decision']=='merge' for r in pairs)==n_edges
        for r in pairs:
            a,b=r['left_id'],r['right_id']
            pair=frozenset((a,b))
            assert pair not in seen and r['decision'] in ('distinct','merge')
            seen.add(pair)
            if r['decision']=='merge' or r['hard_source']: rep[find(a)]=find(b)
        assert seen=={frozenset(p) for p in combinations(scope,2)}
        mapping={(find(t),original['components'][t]) for t in scope}
        assert len(mapping)==len(set(a for a,b in mapping))==len(set(b for a,b in mapping))==270
    groups=before['components'].copy()
    for key,v in variants.items():
        assert find(key)==find(v['tag'])
        groups[key]=groups[v['tag']]
        assert groups[key]==v['frozen_parent']
    assert all(groups[t]==r['parent'] for t,r in parents.items())
    assert all(groups[t]==r['closure'] for t,r in res.items())
    assert len({groups[t] for t in set(parents)|set(res)})==230
    assert not {groups[t] for t in hist}&{groups[t] for t in set(parents)|set(res)}
    return groups

def split():
    hist=index(read('02/sources.csv'),'id')
    res=js('02/phase3_lock.json')
    variants=index(read('02/conditional_closure.csv'),'variant_id')
    groups=check_components(hist,res,variants)
    ledger=index(read('02/rejection_ledger.csv'),'seat_id')
    grids=js('02/rules.json')['grid_choices']
    assert set(ledger)==set(parents)|set(res)
    for t,r in ledger.items():
        k=int(r['scale'][1])-1
        m,n=int(r['m']),int(r['n'])
        assert [m,n] in grids[k] and bands[k][0]<=8*m*n==int(r['bars'])<=bands[k][1]
        assert r['accepted']=='True' and r['spectral_status']=='pass'
        if t in parents:
            assert all(parents[t][q]==r[q] for q in ('family','scale','m','n','bars','geometry_id','project_id','parent_design_id','role'))
    roster=js('02/roster.json')
    pilot=roster['nested']['25']
    tabC={t for t in train if parents[t]['table_C']=='True'}
    assert set(roster['conditional'])==tabC=={r['tag'] for r in variants.values()} and len(tabC)==9
    assert set(pilot)==set(js('02/learning/train/n25.json')) and tabC<=set(pilot) and len(set(pilot))==25
    assert {t for t,r in parents.items() if r['table_D']=='True'}==test
    assert sorted(train,key=lambda t:int(parents[t]['rank']))==roster['train_order']
    for role,tags in [('train',train),('dev',dev)]:
        cat=js('02/learning/'+role+'/catalog.json')
        assert set(cat)==tags
        for t,v in cat.items():
            assert v['parent']==groups[t] and v['geometry_id']==parents[t]['geometry_id']
            assert {k for k in v['slots'] if k.startswith('H__')}==(
                {'H__reconstructed_combo__C%02d'%i for i in range(1,31)}|{'H__direct_combo__C06'}|
                {'H__basis__'+q for q in ['D','Lr','W+X','W-X','W+Y','W-Y','S_half','S_full']})
    rng=np.random.Generator(np.random.PCG64(3105))
    shared={}
    x=[]
    for i in range(3):
        for f in F:
            pool=sorted(subset(subset(train,'S'+str(i+1)),f))
            draw=rng.choice(pool,size=8 if f==F[i] else 9,replace=False).tolist()
            for j,t in enumerate(draw,1): shared[t]=(len(shared)+1,j)
            x.append(next(t for t in draw if t not in tabC and t not in pilot))
    assert len(shared)==78 and len(set(x))==9 and set(x)<=set(shared)<=train
    assert not set(x)&(set(pilot)|tabC|test|dev)
    print('X',x)
    rows=[]
    def meta(t):
        r=ledger[t]
        return dict(seat_id=t,parent=groups[t],**{q:r[q] for q in ('project_id','parent_design_id','geometry_id','family','scale','m','n','bars')})
    for t,r in sorted(parents.items()):
        role='train' if t in train else 'blocked_test_AD' if t in test else 'select18' if r['scale']<='S3' else 'diagnose12'
        a,b=shared.get(t,('',''))
        rows.append(dict(kind='parent',source='02/parents.csv',role=role,**meta(t),variant='H',rank=r['rank'],
                         pilot25=int(t in pilot),old_C=int(t in tabC),SM_order=a,cell_order=b,X_parent=int(t in x),
                         policy='original_only_no_C_labels' if t in tabC else 'no_use' if t in test else 'no_X'))
    for t,r in sorted(hist.items()):
        rows.append(dict(kind='excluded',source=r['source'],role='blocked_'+('pilot' if t.startswith('pilot') else 'reference' if t.startswith('card') else 'legacy'),
                    seat_id=t,parent=groups[t],project_id=r['project'],parent_design_id=r['parent'],geometry_id=r['geometry_id'],policy='no_use'))
    for t in sorted(res):
        rows.append(dict(kind='excluded',source='02/phase3_lock.json',role='blocked_Phase3',**meta(t),policy='no_use'))
    for t,r in sorted(variants.items()):
        rows.append(dict(kind='excluded',source='02/conditional_closure.csv',role='blocked_condition',seat_id=r['tag'],
                         parent=groups[t],variant=r['variant'],geometry_id=r['geometry_id'],policy='no_use'))
    for t,load,pos in product(x,('X_snow_two_end_bands_X','X_wind_+X_four_corners'),('1/8','1/5')):
        rows.append(dict(kind='X_key',source='stage3_00.2',role='hold_load_only',**meta(t),variant='H',load=load,
                         position='ratio='+pos,policy='07.2_only_no_cache_fit_validation'))
    assert len(index([r for r in rows if r['kind']=='X_key'],'parent','variant','load','position'))==36
    # Only quota placeholders. No parent ID is assigned or counted as admissible.
    for k,grid in enumerate(grids):
        low,high=bands[k]
        assert len(grid)==5 and all(low<=8*m*n<=high for m,n in grid)
        for f in F:
            observed={tuple(map(int,(v['m'],v['n']))) for t,v in parents.items() if v['family']==f and v['scale']=='S'+str(k+1)}
            for domain in ['design','outside_design_unseen_train']:
                for j in (1,2):
                    rows.append(dict(kind='quota_only',source='stage3_00.2',role='blocked_future60',family=f,scale='S'+str(k+1),
                        grid_class=domain,slot=j,bar_band=f'{low}-{high}',old_stable_grid_count=len(observed) if domain=='design' else '',
                        policy='unassigned_no_inputs_require_new_group_stability_templates'))
    assert len(rows)==392
    save('split_plan.csv',rows)

if __name__=='__main__': split()
