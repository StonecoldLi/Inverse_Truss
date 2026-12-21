from run import *
from mechanics import *
import io
def main():
    reg=obj('config.json')
    need(all(stamp(p)==h for p,h in reg['files'].items()),'registration drift')
    x=obj('visible/model.json')
    need(physical(x)==reg['approved'],'model')
    s=Structure(x);ids=s.ids.tolist()
    need(np.array_equal(s.sigma,x['sigma_mm']),'sigma')
    pick=[r['member'] for r in read('selection.csv')]
    ref=dict(members=np.array(pick),rates=reg['rates'],loads=loads)
    for k,v in zip('UNR',s.expand(s.u)):
        ref[k+'0']=v
        ref[k]=np.empty((9,2,*v.shape))
    reference=[]
    for j,name in enumerate(pick):
        i=ids.index(name)
        for l,d in enumerate(reg['rates']):
            u,used=s.update(i,d)
            for k,v in zip('UNR',s.expand(u,i,d)):ref[k][j,l]=v
            reference.append(dict(member=name,rate=d,fallback=int(used)))
    np.savez_compressed(D/'verification/reference.npz',**ref)
    table('verification/reference_method.csv',reference)
    rng=np.random.default_rng(reg['seed'])
    cases=[('healthy',-1,0.)]+[('main',i,d) for d in reg['rates'] for i in range(336)]+[
            ('interpolation',i,d) for i,d in enumerate(rng.uniform(.1,.25,336))]
    rng=np.random.default_rng(reg['shuffle'])
    ledger=[];keyrows=[];obs=[];cost=[];failed=[]
    for pos,n in enumerate(rng.permutation(len(cases))):
        group,i,d=cases[n];pos+=1
        t=time.perf_counter()
        u=s.direct(i,d) if i>=0 else s.u.copy()
        ms=(time.perf_counter()-t)*1e3
        k=s.k.copy()
        if i>=0:k[i]*=1-d
        check_force=s.b.T@(k[:,None]*(s.b@u))
        equilibrium=np.linalg.norm(check_force-s.F[s.free],axis=0)/np.linalg.norm(s.F[s.free],axis=0)
        change=u-s.u
        if i>=0:
            alt,fb=s.update(i,d)
            err=np.linalg.norm(alt-u,axis=0)
        else:err=np.zeros(2);fb=False
        member=ids[i] if i>=0 else ''
        role=x['member_role'][i] if i>=0 else 'healthy'
        ledger.append(dict(row=pos,scope=group,member=member,role=role,d=d))
        cost.append(dict(row=pos,solve_ms=ms,fallback=int(fb)))
        for l,L in enumerate(loads):
            norm=np.linalg.norm(change[:,l]);tol=1e-6*norm+1e-11
            ok=err[l]<=tol and equilibrium[l]<1e-9
            row=dict(row=pos,scope=group,member=member,d=d,load=L,delta_m=norm,rank1_error_m=err[l],
                limit_m=tol,equilibrium=equilibrium[l],peak_Z_mm=max(abs(change[s.pick,l]))*1e3,passed=int(ok))
            keyrows.append(row)
            if not ok:failed.append(row)
        obs.append((u[s.pick]*1e3).tolist())
    table('labels/truth.csv',ledger);table('verification/load_keys.csv',keyrows)
    table('verification/direct_times.csv',cost)
    dump('visible/observations.json',dict(model=token(x),loads=loads,nodes=x['sensors'],axis='Z',unit='mm',
        sigma_mm=x['sigma_mm'],baseline=s.base,baseline_valid=np.ones((72,2),bool),current=obs,
        current_valid=np.ones((len(obs),72,2),bool)))
    files=['config.json','visible/model.json','visible/observations.json','labels/truth.csv','verification/reference.npz','verification/load_keys.csv','generate.py']
    dump('verification/generated.json',dict(at=now(),files={k:stamp(k) for k in files}))
    need(not failed,'direct failure')
    return dict(states=len(obs),load_pairs=len(keyrows),reference=stamp('verification/reference.npz'),max_err_m=max(r['rank1_error_m'] for r in keyrows))

