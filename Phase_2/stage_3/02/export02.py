"""Emit separate pure input, routing, and supervised target archives. Check reindexing."""
from setup02 import *
from held_checks import probe, check_denials
from view02 import View,fields,FEATURES,IDS,TARGETS,GEOM
def export():
    for mode,ts in [('train',train),('select',[t for t in dev if records[t]['role']=='select18']),('dev',dev)]:
        cat={}
        for t in ts:
            d=Path('views')/mode/t;src=Path('work')/t
            z=unpack(src/'forces.npz');y=unpack(src/'targets.npz');x=geometry(t)
            keys=list(tr) if mode=='train' else C+primary if mode=='select' else list(dv)+winds
            idx=[list(z['keys']).index(k) for k in keys]
            store(d/'inputs.npz',**{k:x[k] for k in GEOM},F=z['F'][idx])
            store(d/'ids.npz',**{k:x[k] for k in IDS})
            store(d/'targets.npz',**{k:y[k][idx] for k in TARGETS})
            cat[t]=dict(keys=keys,**{k:sha(OUT/d/(k+'.npz')) for k in ('inputs','targets','ids')})
        dump(Path('views')/mode/'catalog.json',cat)

def shuffled(view,t,rng):
    src=Path('work')/t
    original=geometry(t);z=unpack(src/'forces.npz');truth=unpack(src/'targets.npz')
    keys=list(view.keys(t));rng.shuffle(keys)
    x=view.inputs(t,keys);y=view.targets(t,keys);ids=view.ids(t)
    a=rng.permutation(len(ids['node_ids']));b=rng.permutation(len(ids['member_ids']))
    reverse=np.argsort(a)
    # Permute nodes, bars and the 3-DOF blocks. Join back by immutable IDs.
    def restore(key,perm):
        look={s:i for i,s in enumerate(ids[key][perm])}
        assert len(look)==len(perm)
        return np.array([look[v] for v in original[key]])
    na=restore('node_ids',a);ba=restore('member_ids',b)
    cols=(a[:,None]*3+np.arange(3)).ravel()
    uncols=(na[:,None]*3+np.arange(3)).ravel()
    conn=reverse[x['connectivity'][b]]
    assert np.array_equal(np.argsort(na)[conn[ba]],original['connectivity'])
    for k in ('member_role','length_m','E_Pa','area_m2'):assert np.array_equal(x[k][b][ba],original[k])
    assert np.array_equal(x['xyz_m'][a][na],original['xyz_m'])
    idx=[list(z['keys']).index(k) for k in keys]
    assert np.array_equal(x['F'][:,cols][:,uncols],z['F'][idx])
    assert np.array_equal(y['N'][:,b][:,ba],truth['N'][idx])
    views={}
    for q,d in [('u','free'),('R','fixed')]:
        mask=np.zeros(len(cols),bool);mask[x[d]]=True
        new=np.flatnonzero(mask[cols])
        assert np.array_equal(np.flatnonzero(mask[cols][uncols]),original[d])
        full=np.zeros_like(x['F']);full[:,x[d]]=y[q]
        changed=full[:,cols][:,new];back=np.zeros_like(full);back[:,new]=changed
        assert np.array_equal(back[:,uncols][:,original[d]],truth[q][idx])
        views[q]=back
    # Run signed bar and support checks with shuffled connectivity and reversed endpoints.
    p=x['xyz_m'][a];i,j=conn[:,::-1].T;d=p[j]-p[i]
    U=views['u'].reshape(len(keys),-1,3)
    N=np.sum((U[:,j]-U[:,i])*d,axis=2)*(x['E_Pa'][b]*x['area_m2'][b]/np.sum(d*d,axis=1))
    force=N[:,:,None]*(d/norm(d,axis=1)[:,None])
    ends=np.zeros((len(a),len(keys),3))
    np.add.at(ends,i,-force.transpose(1,0,2));np.add.at(ends,j,force.transpose(1,0,2))
    R=(ends.transpose(1,0,2).reshape(x['F'].shape)-x['F'][:,cols])[:,uncols][:,x['fixed']]
    return dict(mode=view.mode,tag=t,n=len(keys),load_reorder='pass',node_reorder='pass',bar_reorder='pass',
        N=max(check(v,w,(t,'N'),floor=1e-6) for v,w in zip(N[:,ba],y['N'])),
        R=max(check(v,w,(t,'R'),floor=1.) for v,w in zip(R,y['R'])))
def verify():
    a,s,d=map(View,['train','select','dev'])
    rng=np.random.default_rng(3102);checks=[];rejected=[]
    assert list(a.tags)==train and list(d.tags)==dev
    assert list(s.tags)==[t for t in dev if records[t]['role']=='select18']
    for v in (a,s,d):
        for t in rng.permutation(v.tags):checks.append(shuffled(v,str(t),rng))
    def deny(test,f):
        try:f()
        except PermissionError:rejected.append(dict(test=test,result='denied'));return
        raise AssertionError(test)
    for test,f in [('test_role',lambda:View('test')),('train_reads_dev',lambda:a.targets(dev[0])),
          ('dev_reads_train',lambda:d.inputs(train[0])),('select_S5',lambda:s.inputs(cross[2])),
          ('select_Y',lambda:s.targets(s.tags[0],['Y_S_6'])),('select_aux',lambda:s.targets(s.tags[0],['W+X'])),
          ('select_outer',lambda:s.targets(s.tags[0],['W125'])),('C_extra',lambda:a.targets(train[0],['old_C'])),
          ('path',lambda:d._file(d.tags[0],'../work')),('extra_label',lambda:fields(TARGETS+('u_X',),TARGETS))]:
        deny(test,f)
    for field in ('parent','family','scale','keys','group','split','H__mass','y','u','N','R','Kff','K_inv','LU','eta','E_ref','X_mean','C_extra','MAPDL'):
        deny('feature_'+field,lambda:fields(FEATURES+(field,),FEATURES))
    rejected.extend(probe(a))
    check_denials(rejected)
    table('view_checks.csv',checks);table('denied.csv',rejected)
    print('verified',len(checks),len(rejected))
if __name__=='__main__':
    if '--verify' not in sys.argv:export()
    verify()

