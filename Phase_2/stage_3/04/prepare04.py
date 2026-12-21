"""Build 04-only H+ view, compare raw geometry, forces and labels with training inputs and sufficient statistics."""
from base04 import *
from view04 import View,HPLUS,GEOM,IDS,TARGETS
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
sys.path.insert(0,str(S/'03'))
import engine03 as e
assert tags==e.tr and keys==e.keys==list(HPLUS)
roster=read(R/'scale_split.csv')
m_tags=[a['M_tag'] for a in roster]
assert [(int(a['position']),a['S_tag'],a['M_tag']) for a in roster]==[(a['position'],a['S_tag'],a['M_tag']) for a in js(R/'design.json')['mapping']]
assert len(m_tags)==len(set(m_tags))==130 and set(tags)&set(m_tags)==set(shared)
def raw(t):
    assert t in m_tags
    if t in shared:
        x=old.geometry(t);folder=S/'02/work'/t
    else:
        folder=work(t);x=old.unpack(folder/'inputs.npz')
    z=old.unpack(folder/'forces.npz');y=old.unpack(folder/'targets.npz')
    assert list(z['keys'])==keys
    return dict({k:x[k] for k in GEOM},F=z['F']),{k:x[k] for k in IDS},y
def export(i):
    row=roster[i];t=row['M_tag'];root=R/'views/train'/t
    if t in shared:
        cat=e.train._cat[t]
        for item in ['inputs','ids','targets']:
            file=e.train.root/t/(item+'.npz')
            assert cat[item]==sha(file)
            write(root/file.name,file.read_bytes())
    else:
        x,ids,y=raw(t)
        for item,d in [('inputs',x),('ids',ids),('targets',y)]:pack(root/(item+'.npz'),**d)
    return dict(keys=keys,**{k:sha(root/(k+'.npz')) for k in ('inputs','ids','targets')})
def must_reject(fn,*args):
    try:fn(*args)
    except PermissionError:return 1
    raise AssertionError('unapproved read')
def held(view):
    rows=read(S/'02/held_design.csv')
    assert rows==old.xhold and len(rows)==36
    out=[]
    for a in rows:
        t=a['seat_id'];key=a['load'];z=a['position']
        assert t in shared and old.records[t]['X_parent']=='1'
        code='X_'+('S' if 'snow' in key else 'W')+'_'+z.split('/')[-1]
        for access in ('inputs','targets'):
            fn=getattr(view,access)
            out.append(dict(tag=t,parent=a['parent'],load=key,position=z,code=code,access=access,
                blocked=must_reject(fn,t,[key+'|'+z]),code_blocked=must_reject(fn,t,[code]),mixed_blocked=must_reject(fn,t,['D',key])))
    for t in (set(tags)-set(shared))|set(e.dv):
        for fn in (view.inputs,view.targets):must_reject(fn,t)
    table('denials.csv',out)

@lru_cache(maxsize=1)
def weights():
    return [a for a in checkpoint()]
def checkpoint():
    p=S/'03/runs/B11_11.npz'
    assert sha(p)==js(S/'03/runs/B11_11.json')['weights_sha']
    with np.load(p,allow_pickle=False) as z:
        assert int(z['step'])==20000
        for i in range(9):yield z['w'+str(i)][199].copy()
def compare_stats(ref,z):
    assert z.keys()==ref.keys()
    assert all(ref[k].shape==z[k].shape for k in z)
    return max(check(z[k],ref[k],k,limit=1e-12) for k in ref)
def counter(fn,*args):
    try:fn(*args)
    except AssertionError:return 1
    raise AssertionError('corruption not detected')
def same(a,b):
    assert set(a)==set(b)
    for k in a:assert np.array_equal(a[k],b[k]),k
def audit(i):
    v=View('train')
    row=roster[i];t=row['M_tag'];is_old=t in shared
    assert list(v.tags)==m_tags and list(v.keys(t))==keys
    x,ids,y=raw(t);F=x['F']
    assert x['xyz_m'].shape==(len(ids['node_ids']),3) and len(ids['member_ids'])==int(row['M_bars'])
    assert np.array_equal(np.sort(np.r_[x['free'],x['fixed']]),np.arange(x['xyz_m'].size))
    edges=x['connectivity'];length=norm(np.diff(x['xyz_m'][edges],axis=1)[:,0],axis=1)
    check(length,x['length_m'],t,limit=1e-12)
    xi,yi=v.inputs(t),v.targets(t)
    same(x,xi);same(y,yi);same(ids,v.ids(t))
    nd=np.random.default_rng([3104,i]).permutation(50)
    shuffled=[keys[h] for h in nd]
    assert np.array_equal(v.inputs(t,shuffled)['F'],F[nd])
    same({q:a[nd] for q,a in y.items()},v.targets(t,shuffled))
    stiff=hasharr(x['E_Pa']*x['area_m2']/x['length_m'])
    receipts=[]
    for j,k in enumerate(keys):
        a=healthy[50*i+j]
        force=hasharr(F[j])
        if is_old:assert (a['force_sha'],a['stiffness_sha'])==(force,stiff)
        else:assert stiff!=a['stiffness_sha'] and force!=a['force_sha']
        receipts.append(dict(position=i,tag=t,parent=row['M_parent'],family=row['M_family'],scale=row['M_scale'],cohort='train',
            slot=j,key=k,state='H',view='train',force_sha=force,stiffness_sha=stiff,n_free=len(x['free']),bars=len(edges),
            u_sha=hasharr(y['u'][j]),N_sha=hasharr(y['N'][j]),R_sha=hasharr(y['R'][j]),S_tag=a['tag'],S_parent=a['parent'],
            S_key=a['key'],allowed='H+ train only'))
    out=R/'stats'/(t+'.npz')
    if is_old:write(out,(S/'03/stats'/out.name).read_bytes())
    elif not out.exists():pack(out,**e.stats(xi,xi['F'],yi))
    z=load(out)
    expected=e.stats(x,F,y)
    err=compare_stats(expected,z)
    # Explicit per-hop B11 from physical input vs g,z cache + factored local branch.
    W=weights();G=e.graph(x)
    pred=e.prediction(x,G,F,W,explicit=True)
    h=e.o.encode(W,z['z'],z['g'])[0]
    L=e.features(x,F);gates=e.gate(W,z['g'])[0][0].prod(0)
    dist=[];actual=[]
    for j,(q,key) in enumerate(zip('uNR','UNT')):
        cached=(h@W[j+2])@G[key].T + L[j]@(W[j+6]*gates)
        if j==2:cached-=F[:,x['fixed']]
        dist.append(max(norm(cached-pred[j],axis=1)/np.maximum(norm(pred[j],axis=1),e.o.FLOOR[j])))
        actual.append(norm(pred[j]-y[q],axis=1)/np.maximum(norm(y[q],axis=1),e.o.FLOOR[j]))
    actual=np.array(actual).T
    cmp=e.loss(W,z,np.arange(50),False)
    diff=np.max(abs(actual-cmp),axis=0)
    objective=abs((actual**2).mean()-(cmp**2).mean())
    assert max(dist)<1e-10 and max(diff)<1e-10 and objective<1e-10,(t,dist,diff,objective)
    # Adversarial controls in memory only, on every graph.
    swap=np.arange(50);swap[[38,39]]=[39,38]
    mixed={k:(v[swap] if len(v)==50 else v) for k,v in z.items()}
    assert counter(compare_stats,expected,mixed)
    assert counter(same,x,dict(xi,F=xi['F'][swap]))
    assert counter(same,y,{k:v[swap] for k,v in yi.items()})
    wrong_tag=tags[(i+1)%130] if is_old else tags[i]
    wrong=old.unpack(S/'03/stats'/(wrong_tag+'.npz'))
    assert counter(compare_stats,expected,wrong)
    return receipts,dict(position=i,tag=t,shared=int(is_old),count=50,raw_equal=1,shuffle_pass=1,stat_rel=err,
        pred_u=dist[0],pred_N=dist[1],pred_R=dist[2],err_u=diff[0],err_N=diff[1],err_R=diff[2],objective_abs=objective,
        swap_force_caught=1,swap_label_caught=1,swap_cache_caught=1,wrong_tag=wrong_tag,wrong_cache_caught=1,cache_sha=sha(out))
def main():
    assert len(read(R/'equilibrium.csv'))==2600 and js(R/'six_pass.json')['pass']
    with ProcessPoolExecutor(max_workers=3) as pool:
        cat=dict(zip(m_tags,pool.map(export,range(130))))
        dump('views/train/catalog.json',cat)
        held(View('train'))
        checks=[];slots=[]
        for batch,row in pool.map(audit,range(130)):
            checks.append(row);slots.extend(batch)
            if len(checks)%10==0:print(len(checks),row['tag'],flush=True)
    table('m_slots.csv',slots);table('cache_checks.csv',checks)
if __name__=='__main__':main()

