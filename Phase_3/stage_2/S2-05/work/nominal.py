def main():
    code('nodekern.py');code('local.py')
    g=unpack(hist('graph.npz'));a=unpack(hist('profiles.npz'))
    boxes=unpack(hist('intervals.npz'),'G V Y pad_G pad_V pad_Y supported coef')
    members=parse(hist('members.csv'));layout=parse(hist('layout.csv'))
    assert [int(q['member']) for q in members]==list(range(1,337))
    assert g['fc'].shape==(260,2) and g['T'].shape==(260,336)
    assert a['dx_mm'].shape==(336,3,6,2,3) and np.all(a['valid']) and boxes['supported'].all()
    f=g['free'];b=g['B'];k=g['k'];N=g['N'];sigma=g['sigma']
    assert np.array_equal(np.bincount(f%3),[94,94,72])
    assert len(set(f))==260 and max(f)<294 and min(f)>=0
    zz=g['zz']
    assert np.array_equal(f[zz],[int(v['dof']) for v in layout])
    assert np.array_equal(f[zz]//3+1,[int(v['node']) for v in layout])
    nodes=np.array(sorted(f[zz]//3+1))
    pos={int(d):j for j,d in enumerate(f)}
    pool=np.array([[pos[(i-1)*3+d] for d in range(3)] for i in nodes])
    assert len(pool)==72 and np.all(f[pool]%3==[0,1,2])
    K=(b.T*k)@b
    np.linalg.cholesky(K)
    u=np.linalg.solve(K,g['fc']);h=np.linalg.solve(K,b.T)
    diag=np.sum(b*h.T,axis=1)
    err=dict(u=np.max(abs(u-g['u'])),force=np.max(abs(k[:,None]*(b@u)-N)),
        T=np.max(abs(h/diag-g['T'])),J=np.max(abs(b@g['T']-g['J'])),
        balance=np.max(abs(a['reaction_N'][...,1]-N[:,None,None,:]+
            (a['dx_mm'][...,1]-g['x'][:,None,None,:])*g['rest'][:,None,None,None]/1000)))
    assert max(err.values())<1e-5 and err['T']<1e-9 and err['u']<1e-10
    assert np.allclose(sigma,np.maximum(.01,5*np.sqrt(np.mean(u[zz]**2,axis=0))),atol=1e-12,rtol=0)
    assert np.max(abs(boxes['coef']-1000*g['rest']/g['ea']))<1e-9
    D=a['dx_mm'][...,1].reshape(336,18,2)[:,1:]-g['x'][:,None,:]
    # Geometry selection uses the undamaged tangent only.
    Wt=np.sum((h[pool]*1000.)**2,axis=1)*np.sum(N**2/(2*sigma**2),axis=1)
    total=np.zeros(336);chosen=[];tracking=[]
    for step in range(24):
        gain=np.log1p(Wt/(1+total)).sum(1);gain[chosen]=-np.inf
        j=np.flatnonzero(gain>=gain.max()-1e-12)[0]
        chosen.append(j);total+=Wt[j]
        tracking.append(dict(rank=step+1,node=nodes[j],gain=gain[j],cumulative=np.log1p(total).sum()))
    designs={'Z72':pool[:,2],'D24':pool[chosen].ravel()}
    for t in [1,2,3]:
        designs['R'+str(t)]=pool[rng(1,t).permutation(72)[:24]].ravel()
    designs['X72']=pool.ravel()
    model=dict(D=D,T=g['T'],sigma=sigma,**designs)
    if phase=='pilot':
        test=selftest(boxes)
        checks=[]
        for key in ('Z72','X72'):
            M=make(model,key)
            m=len(designs[key])
            frames=np.random.default_rng(0).standard_normal((64,2,2,m))*sigma[None,None,:,None]
            st=time.perf_counter();l=values(frames[:,1]-frames[:,0],M)
            result=[decide_scores(row,0.) for row in l];secs=time.perf_counter()-st
            st=time.perf_counter();r=[record(t,np.ones_like(t,dtype=bool),M,0.) for t in frames]
            cost=(time.perf_counter()-st)/64
            assert all(x['top']==y['top'] and abs(x['best']-y['best'])<1e-9 for x,y in zip(result,r))
            assert not record(frames[0],np.zeros_like(frames[0],bool),M,0.)['valid']
            assert not decide_scores(l[0],float(l[0].max()))['alarm']
            checks.append(dict(layout=key,cases=64,sim_seconds=secs,record_ms=cost*1000,projected_s_20k=secs*20000/64))
        assert order3(np.array([10.,9.,8.,8.,1.]))==([1,2],[3,4])
        assert order3(np.ones(336))[0]==[]
        dump('pilot.json',dict(checks=checks,selftest=test,error=err,free=np.bincount(f%3),sigma=sigma,valid=int(a['valid'].sum())))
        print(err,checks)
        return
    assert obj('pilot.json')['valid']==int(a['valid'].sum())
    order=(rng(2).permutation(336)+1).tolist()
    used={k:set(f[ii].tolist()) for k,ii in designs.items()}
    details=[]
    for i in range(1,99):
        for axis in range(3):
            q=3*(i-1)+axis
            details.append(dict(node=i,axis='XYZ'[axis],dof=q,free_row=pos.get(q,''),free=int(q in pos),
                common_xyz=int(i in nodes),accessible_on_site='unknown',
                **{v:int(q in chosen) for v,chosen in used.items()}))
    table('visibility.csv',details);table('gain.csv',tracking)
    table('optical_mask.csv',[dict(rank=j+1,member=i,visible_1=int(j<4),visible_10=int(j<34),visible_full=1,
        field_visibility='unknown') for j,i in enumerate(order)])
    pack('nominal.npz',**model);pack('boxes.npz',**boxes)
    config=dict(version='S2-05/1.0.0',graph=35,layouts=list(designs),order=order,sigma_mm=sigma,
        f=np.bincount(f%3),errors=err,units='mm',loads=['C06','W+X'],cal=9999,rank=9500,verify=10000,
        budget=488,max_allowed=456,oversized=['X72'],tie=1e-9,seed_root=2026122505,assignment=51023,
        kernels={k:sha(get(k)) for k in ['nodekern.py','local.py']})
    dump('config.json',config)
