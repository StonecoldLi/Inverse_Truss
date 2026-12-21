"""Reconcile the independent primary check, selection and auxiliary development keys. No fitting."""
from base04 import *
sys.path.insert(0,str(S/'03'))
import engine03 as e
from scale_eval import checkpoints
def compare():
    chk=js(R/'m_check.json')
    d=js(R/'D.json')
    assert chk['verified'] and chk['fixed']==20000 and chk['planned']==chk['common']==3060 and not chk['new_failures']
    cp=read(R/'selection_replay.csv')
    assert len(index(cp,'arm','seed','step'))==1200 and max(float(a['max_abs_diff']) for a in cp)<1e-12
    pairs=read(R/'scale_pairs.csv')
    ix=index(pairs,'mode','scope','group','seed')
    assert all(r['S_valid']==r['M_valid']==r['planned']==r['common'] and r['new_fail']=='0' for r in pairs)
    assert len(pairs)==5712 and all(a['common']==a['planned_per_arm'] for a in js(R/'score_coverage.json')['coverage'])
    assert not js(R/'score_coverage.json')['failures']
    worst=0.
    for scope in ['ID','large']:
        for g in ['inner','template']:
            ref=chk['results'][scope][g]
            for z in ref['seeds']+[dict(ref['mean'],seed='mean')]:
                r=ix['fixed',scope,g,str(z['seed'])]
                for a in ('S','M'):
                    for k,v in z[a].items():
                        worst=max(worst,abs(v-float(r[a+'_'+k])))
    assert worst<1e-10
    assert np.allclose(d['gain'],chk['D_core']['g'],atol=1e-12,rtol=0)
    assert d['D']==chk['D_core']['passes_before_CI'] and d['failed']==['ID_template_E'] and d['preferred_06']=='S'
    paired=read(R/'same_key.csv')
    assert len(index(paired,'mode','tag','key','seed'))==9720
    parent=[]
    for scope,g in [('large','inner'),('large','template'),('ID','inner'),('ID','template')]:
        rec=[x for x in paired if x['mode']=='fixed' and x['group']==g and (x['tag'] in e.sel)==(scope=='ID')]
        ts=sorted(set(a['tag'] for a in rec));arr=[]
        for t in ts:
            v=[a for a in rec if a['tag']==t]
            assert len(v)==(12 if g=='inner' else 90) and all(r['common']=='1' for r in v)
            r=dict(scope=scope,group=g,tag=t,n=len(v),parent=old.records[t]['parent'])
            for k in ['E','N','equil']:
                for a in ['S','M']:r[a+'_'+k]=np.mean([float(x[a+'_'+k]) for x in v])
                r['delta_'+k]=r['S_'+k]-r['M_'+k]
            arr.append(r['delta_E']);parent.append(r)
        cells=defaultdict(list)
        for j,t in enumerate(ts):cells[tuple(t.split('_')[1:3])].append(j)
        rng=np.random.default_rng(3104)
        assert all(len(v)==2 for v in cells.values())
        draw=np.hstack([rng.choice(v,(2000,2)) for v in cells.values()])
        ci=np.quantile(np.array(arr)[draw].mean(1),[.025,.975])
        full=ix['fixed',scope,g,'mean']
        assert np.allclose(ci,[float(full['lo_E']),float(full['hi_E'])],atol=1e-12,rtol=0)
    table('parent_audit.csv',parent)
    loc=read(R/'locations.csv')
    assert len(loc)==208 and len(index(loc,'tag','key'))==208
    pts={(a['x'],a['y']) for a in loc}
    assert not pts&{(a['x'],a['y']) for a in read(S/'02/positions.csv') if a['position_group']=='dev'}
    # All weight paths are relative to 04. Freeze the S and M direct heads, no export or training for later stages.
    out=[]
    for r in read(R/'runs.csv'):
        a=r['distribution'];seed=r['seed']
        weights=('../03/runs/B11_' if a=='S' else 'runs/M_')+seed+'.npz'
        assert r['weights_sha']==sha(R/weights)
        with np.load(R/weights,allow_pickle=False) as z:
            assert int(z['step'])==20000 and all(len(z[f'w{i}'])==200 for i in range(9))
        out.append(dict(distribution=a,seed=seed,preferred=int(a==d['preferred_06']),model='B11',state='H',slots='H+',
                  roster='scale_split.csv',tag_field=a+'_tag',position='position',step=20000,index0=199,weights=weights,
                  weights_sha=r['weights_sha'],view=('../02/views/train' if a=='S' else 'views/train'),
                  orders=('../03/' if a=='S' else '')+'orders/'+seed+'.npz',order_key='Hplus_index',
                  scores=('../03/scores' if a=='S' else 'scores'),score_arm=r['arm'],mode='fixed'))
    table('direct_heads.csv',out)
    return worst
def aux_check():
    snapshots,_,_=checkpoints()
    rows=[dict(distribution='S',**r) for r in e.rows('coefficient.csv') if r['arm']=='B11' and r['mode'] in ('fixed','best')]
    ks=['C01']+e.evalkeys[30:34]+e.evalkeys[50:]
    assert ks==['C01']+['CP_'+k for k in old.winds]+old.winds
    for t in e.dv:
        x=e.dev.inputs(t,ks);y=e.dev.targets(t,ks)
        F=x['F'];Y=[y[q] for q in 'uNR'];G=e.graph(x)
        ref=index(read(R/'scores'/(t+'.csv')),'seed','mode','key')
        for info,W in snapshots:
            P=e.prediction(x,G,F,W,explicit=True)
            for j,k in enumerate(ks[1:5],1):
                assert check(F[0]+.52*F[j+4],F[j],(t,k))<1e-12
                direct=np.mean([rel(a[j],b[j],f) for a,b,f in zip(P,Y,e.o.FLOOR)])
                assert abs(direct-float(ref[str(info['seed']),info['mode'],k]['E']))<1e-12
                rec=dict(distribution='M',**e.meta(t),**info,key=k,direct_FE=direct)
                for name,A in [('self',P),('sum_FE',Y)]:
                    errs=[rel(a[0]+.52*a[j+4],b[j],f) for a,b,f in zip(P,A,e.o.FLOOR)]
                    rec.update({name+'_'+q:v for q,v in zip('uNR',errs)})
                    rec[name+'_E']=np.mean(errs)
                rows.append(rec)
    assert len(index(rows,'distribution','mode','tag','seed','key'))==1440
    table('aux_checks.csv',rows)
    return max(float(a['self_'+q]) for a in rows for q in 'uNR')
if __name__=='__main__':
    print('independent primary max diff',compare())
    print('max auxiliary relative discrepancy',aux_check())
