def main():
    for p in registry:
        if 'Review' in p.as_posix():take(p)
    src=rows(S/'T05a/source/members.csv')
    assert [int(v['member'])for v in src]==list(range(1,337))
    layout=rows(S/'T02-A/layout.csv')
    dof=np.array([int(r['dof']) for r in layout])
    assert list(dof[:8])==[int(r['dof']) for r in rows(S/'T03-A/layout.csv') if r['g']=='35']
    with np.load(take(X),allow_pickle=False)as a:
        xyz,ii,free=[a[k]for k in ['xyz_m','node_ids','free']]
        fc=np.stack([a[k].ravel()[free] for k in ['H__direct_combo__C06_F','H__basis__W+X_F']],axis=1)
    idx={str(v):k for k,v in enumerate(ii)}
    b=np.zeros((336,294))
    def col(k):return np.array([float(q[k]) for q in src])
    length=col('L');ea=col('E')*col('A');k=ea/length
    mid=[]
    for j,v in enumerate(src):
        p,q=[idx[v['node'+a]] for a in '12'];diff=xyz[q]-xyz[p]
        assert abs(np.linalg.norm(diff)-length[j])<1e-9
        b[j,p*3:p*3+3]=-diff/length[j];b[j,q*3:q*3+3]=diff/length[j]
        mid.append(tuple((xyz[p]+xyz[q])/2))
    b=b[:,free];K=(b.T*k)@b;np.linalg.cholesky(K)
    u=np.linalg.solve(K,fc);N=k[:,None]*(b@u);x=N/k[:,None]*1000
    gap=abs(N-np.array([col('N_C06'),col('N_WX')]).T).max()
    assert gap<1e-6
    h=np.linalg.solve(K,b.T);diag=np.sum(b*h.T,axis=1)
    rest=1/diag-k;T=h/diag;J=b@T
    assert rest.min()>0 and np.max(abs(np.diag(J)-1))<1e-10
    zz=np.array([list(free).index(z) for z in dof])
    assert set(free[zz])==set(a for a in free if a%3==2) and len(zz)==72
    sigma=np.maximum(.01,5*np.sqrt((u[zz]**2).mean(axis=0)))
    kinds=np.array([v['kind']for v in src])
    fix=[]
    for kk in ['upper_chord','lower_chord','web']:
        fix.append(min(np.where(kinds==kk)[0],key=lambda i:(-abs(N[i,1]-N[i,0])/ea[i],mid[i],i))+1)
    fixed=np.array(fix)
    summary=[dict(member=i+1,kind=v['kind'],node_A=v['node1'],node_B=v['node2'],length_m=length[i],gauge0=length[i]/2-.05,gauge1=length[i]/2+.05,
            E0A=ea[i],Krest=rest[i],coefficient=1000*rest[i]/ea[i],nominalC=N[i,0],nominalW=N[i,1],fixed=int(i+1 in fixed))
            for i,v in enumerate(src)]
    table('members.csv',summary);table('layout.csv',layout)
    pack('graph.npz',B=b,k=k,T=T,J=J,free=free,zz=zz,sigma=sigma,ea=ea,length=length,rest=rest,fixed=fixed,N=N,x=x,fc=fc,u=u)
    print('nominal',gap,rest.min(),sigma,fixed,flush=True)
    a=compute(src,N,rest,cfg['scales'])
    pack('profiles.npz',**a)
    print('beam',Counter(a['status'].ravel()),flush=True)
    control=[321,232,46,126]
    pcs=pathcheck([src[i]for i in control],N[control],rest[control])
    table('pathcheck.csv',pcs)
    diffs=[];keys=['reaction_N','dx_mm','mid_mm','plus_ue','minus_ue']
    for v in rows(S/'T05a/local_check/states.csv'):
        if v['scheme']=='coupled' and v['shear']=='section' and float(v['alpha'])==1 and float(v['factor']) in cfg['scales'] and v['load'] in ('C06','WX'):
            z=(int(v['member'])-1,cfg['d'].index(float(v['d'])),cfg['r'].index(float(v['abs_bow'])),int(v['load']=='WX'),cfg['scales'].index(float(v['factor'])))
            diffs.append(dict(key=ids(z),**{t:abs(a[t][z]-float(v[t]))for t in keys}))
    assert len(diffs)==432
    table('reference.csv',diffs)
    # Each degree of freedom changes by T_i times the local difference in extension.
    delta=a['dx_mm'][:,:,:, :,1]-x[:,None,None,:]
    shape=(336,18,2,72)
    templates=delta.reshape(336,18,2,1)*T[zz].T[:,None,None,:]
    vv=np.all(a['valid'][...,1],axis=-1).reshape(336,18)
    balance=np.max(abs(a['reaction_N'][...,1]-N[:,None,None,:]+delta*rest[:,None,None,None]/1000),axis=-1)
    err=[]
    for j in range(336):
        ext=J[:,j,None,None]*delta[j].reshape(1,18,2)/1000
        flow=N[:,None,:]+ext*k[:,None,None]
        flow[j]=a['reaction_N'][j,:,:,:,1].reshape(18,2)
        err.append(abs(b.T@flow.reshape(336,-1)-np.tile(fc,(1,18))).max())
    print('balance',max(err))
    # A rotating schedule balances structural kinds, sign reversals and stiffness levels.
    rng=np.random.default_rng(cfg['seeds'][0]);rev=N[:,0]*N[:,1]<0
    groups=[];truth=[];clean=[];unavailable=[]
    for z in np.argwhere(a['status']!=0):
        unavailable.append(fail('','beam','invalid_key',ids(z)+' status '+str(a['status'][tuple(z)])))
    for code in sorted(set(zip(kinds,rev))):
        ix=rng.permutation(np.where((kinds==code[0])&(rev==code[1]))[0]);shift=rng.integers(20)
        for i,j in enumerate(ix):
            s=(i+shift)%20
            di=1+s%2;ri=1+(s//2)%5;sgn=1 if (s//10+(s%10)//2+s%2)%2 else -1
            theta=rng.uniform(0,np.pi)+(sgn<0)*np.pi
            known=int(di==2 and ri==3)
            groups.append(dict(graph=cfg['graph'],parent=src[j]['parent'],group=j+1,kind=kinds[j],nominal_reversal=int(rev[j]),d=ds[di],r=sgn*rs[ri],theta=theta,known=known))
            for d,r in [(0,0),(di,0),(0,ri),(di,ri)]:
                ab=d*6+r;mech=mechanism(d,r)
                nr=a['reaction_N'][j,d,r,:,1]
                signal=templates[j,ab].copy() if ab else np.zeros((2,72))
                ok=int(vv[j,ab]);truth.append(dict(group=j+1,member=(j+1 if ab else 0),kind=kinds[j]if ab else 'none',mech=mech,d=ds[d],r=sgn*rs[r],di=d,ri=r,theta=theta,
                    reverse=int(nr[0]*nr[1]<0) if ab else 0,weak=int(min(abs(nr))<1e3) if ab else 0,C06=nr[0] if ab else '',WX=nr[1] if ab else '',valid=ok,
                    amp=np.linalg.norm(signal[:,:8]),known=known))
                clean.append(signal)
    table('split.csv',sorted(groups,key=lambda r:r['group']))
    perm=rng.permutation(len(truth));cases=[dict(id=i,**truth[p])for i,p in enumerate(perm)]
    table('truth.csv',cases)
    nrng=np.random.default_rng(cfg['seeds'][1]);noise=nrng.standard_normal((len(cases),2,2,72))*sigma[None,None,:,None]
    obs=np.array(clean)[perm]+noise[:,1]-noise[:,0]
    valid=np.array([t['valid']for t in cases],bool)
    obs[~valid]=np.nan
    pack('node_obs.npz',obs=obs)
    pack('node_noise.npz',noise=noise)
    for t in cases:
        if not t['valid']:unavailable.append(fail(t['id'],'truth','invalid_target'))
    table('prepare_errors.csv',unavailable,failkeys)
    s=dict(cases=len(cases),known=sum(t['known']for t in cases),healthy=336,nominal_force_error=float(gap),network_max_N=float(max(err)),sigma=sigma.tolist(),
        fixed=[int(q)for q in fixed],invalid=len(unavailable),paths_ok=sum(int(q['ok'])for q in pcs),paths=len(pcs),fields=len(diffs),reference={k:float(max(q[k]for q in diffs))for k in keys},
        solves=int(a['valid'].size),valid=int(a['valid'].sum()),peak=float(a['peak'].max()),min_stability=float(a['stability'].min()),mesh_rel=float(a['err_rel'].max()),mesh_sd=float(a['err_sd'].max()))
    dump('prepare.json',s);print(s)
