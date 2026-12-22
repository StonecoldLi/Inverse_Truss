"""Simulator and observation design. Separate build and inference jobs."""
def geometry(x,g):
    free=x['free'];nodes=free[free%3==2]//3
    xyz=x['xyz_m'][nodes];n=len(nodes);dist=np.full(n,np.inf);order=[]
    for _ in nodes:
        i=int(np.argmax(dist));order.append(i)
        dist=np.minimum(dist,((xyz-xyz[i])**2).sum(1));dist[i]=-1
    ix=nodes[order];p=len(x['pick'])
    assert np.array_equal(ix[:p],x['pick'])
    rand=np.argsort(order)[np.random.default_rng([40401,int(g)]).permutation(n)]
    assert np.array_equal(np.sort(rand),np.arange(n))
    # Carry both orders through an independent renumbering by Cartesian location.
    assert len(set(map(tuple,xyz)))==n
    perm=np.random.default_rng([40409,int(g)]).permutation(n)
    lookup={tuple(xyz[j]):k for k,j in enumerate(perm)}
    for pos in (ix,ix[rand]):
        moved=nodes[perm][[lookup[tuple(x['xyz_m'][j])] for j in pos]]
        assert np.array_equal(moved,pos)
    return ix,np.array(order),rand
def build_graph(g,rr):
    t=tic();x=load(A/f'registry/{g}.npz');old=load(A/f'replay/{g}.npz')
    ix,order,rand=geometry(x,g)
    n=len(ix);p=len(x['pick']);ids=x['member_ids'];m=len(ids);nodes=x['node_ids'][ix]
    assert len(set(nodes))==n and len(set(ids))==m
    for r in rr:
        assert r['loads']=='C06|W+X'
        for a,k in [('member','i'),('member2','j')]:
            if r[a]:assert r[a]==ids[int(r[k])]
    save_layout=[dict(g=g,rank=j+1,geo=nodes[j],random=nodes[rand[j]],slot=ix[j],random_slot=ix[rand[j]],
        dof=3*ix[j]+2,x=x['xyz_m'][ix[j],0],y=x['xyz_m'][ix[j],1],z=x['xyz_m'][ix[j],2]) for j in range(n)]
    free=x['free'];ends=x['connectivity'];L=x['length_m'];xyz=x['xyz_m']
    vec=(xyz[ends[:,1]]-xyz[ends[:,0]])/L[:,None]
    b=sparse.csr_matrix((np.c_[-vec,vec].ravel(),(3*ends[:,:,None]+np.arange(3)).ravel(),np.arange(0,6*m+1,6)),shape=(m,xyz.size))[:,free]
    k=x['area_m2']*x['E_Pa']/L;force=x['force'].reshape(2,-1).T[free]
    sl=np.searchsorted(free,ix*3+2)
    assert np.array_equal(free[sl],ix*3+2)
    def solve(kk,support=False):
        K=(b.T@sparse.diags(kk)@b).tocsc()
        keep=keep_x if support else slice(None)
        if support:K=K[keep,:][:,keep].tocsc()
        lu=splu(K);u=np.zeros_like(force);u[keep]=lu.solve(force[keep])
        assert np.max(np.linalg.norm(K@u[keep]-force[keep],axis=0)/np.linalg.norm(force[keep],axis=0))<1e-8
        return u,lu
    sup=np.where(free%3==0)[0][-1]
    keep_x=np.arange(len(free))!=sup
    u,lu=solve(k);N=k[:,None]*(b@u);base=u[sl]*1000
    rms=np.sqrt(np.mean((u[free%3==2]*1000)**2,axis=0));s=np.maximum(.01,.005*rms)
    assert np.allclose(s,x['sigma'],rtol=1e-12) and np.max(abs(base[:p]-x['base']))<1e-9
    s=x['sigma']
    gauges=[]
    for node in ix[:p]:
        choices=[i for i in np.flatnonzero((ends==node).any(1)) if i not in gauges]
        assert choices
        gauges.append(choices[0])
    gauge_info=[dict(g=g,rank=i+1,member=ids[j],start=x['node_ids'][ends[j,0]],end=x['node_ids'][ends[j,1]],length_m=L[j],
                     dx=vec[j,0],dy=vec[j,1],dz=vec[j,2],sd_microstrain=5.) for i,j in enumerate(gauges)]
    def strain(v):return 1e6*(b[gauges]@v)/L[gauges,None]
    first_ms=elapsed(t);t=tic()
    T=np.empty((m,n,2));E=np.empty((m,p,2));rho=np.empty(m)
    for beg in range(0,m,64):
        j=slice(beg,beg+64);q=b[j].toarray();v=lu.solve(q.T)
        T[j]=1000*v[sl].T[:,:,None]*N[j,None,:]
        E[j]=strain(v).T[:,:,None]*N[j,None,:]
        rho[j]=k[j]*np.sum(q*v.T,axis=1)
    err=np.max(abs(T[:,:p]-x['T']))
    assert err<1e-8 and np.max(abs(rho-x['rho']))<1e-9
    T[:,:p]=x['T'];rho=x['rho'];template_ms=elapsed(t)
    t=tic()
    section=k*(1+np.random.default_rng([40404,int(g)]).choice([-1,1],size=m)*.05)
    def damaged(kk,indices,rates,support=False):
        a=kk.copy()
        for i,d in zip(indices,rates):a[i]*=1-d
        return solve(a,support)[0]
    y=[];strain_signal=[];sec=[];sup_obs=[];eq=[];baseline=strain(u)
    zh,zs=damaged(k,[],[],True),damaged(section,[],[])
    # Noiseless direct FE map, including both loads on all Z sites, before generating noise.
    for r in rr:
        js=[int(r[a]) for a in ('i','j') if int(r[a])>=0]
        ds=[float(r[a]) for a in ('d','d2')][:len(js)]
        cur=damaged(k,js,ds) if js else u
        signal=cur[sl]*1000-base;ey=strain(cur)-baseline
        if len(js)==1:
            i=js[0];d=ds[0];c=d/(1-d*rho[i])
            eq.append((np.max(abs(signal-T[i]*c)),np.max(abs(ey-E[i]*c))))
        y.append(signal);strain_signal.append(ey)
        sec.append((damaged(section,js,ds) if js else zs)[sl[:p]]*1000-base[:p])
        sup_obs.append((damaged(k,js,ds,True) if js else zh)[sl[:p]]*1000-base[:p])
    ez,ee=np.max(eq,axis=0)
    assert len(eq)==24 and ez<1e-7 and ee<1e-5,(g,ez,ee)
    y=np.array(y);strain_signal=np.array(strain_signal);sec=np.array(sec);sup_obs=np.array(sup_obs)
    direct_ms=elapsed(t);t=tic()
    noises=[];proof=[];eps=[]
    for r in rr:
        stream=int(r['stream'])
        z=np.random.default_rng([11,int(g),stream]).standard_normal((2,p,2))
        assert hashlib.sha256(z.tobytes()).hexdigest()==r['innovation_id']
        # Four independent fields over the fixed original physical free-Z slots. Pre-existing pair overrides prefix.
        v=np.random.default_rng([40402,int(g),stream]).standard_normal((4,n,2))[:,order,:]
        v[:2,:p]=z
        assert np.array_equal(v[:,rand][:,np.argsort(rand)],v)
        noises.append(v)
        e=np.random.default_rng([40403,int(g),stream]).standard_normal((2,p,2));eps.append(e)
        proof.append(dict(g=g,row=r['row'],stream=stream,group=r['group'],old=r['innovation_id'],
                     field=hashlib.sha256(v.tobytes()).hexdigest(),strain=hashlib.sha256(e.tobytes()).hexdigest()))
    Z=np.array(noises);eps=np.array(eps)
    delta=(base+y+Z[:,1]*s)-(base+Z[:,0]*s)
    row=np.array([int(r['row']) for r in rr]);fixed={int(a['row']):int(a['fixed_row']) for a in rows('noise_keys.csv') if a['g']==g}
    fx=[fixed[j] for j in row]
    o=old['delta_mm'][row]
    err0=float(np.max(abs(delta[:,:p]-o)))
    assert err0<1e-8 and old['valid'][row].all() and old['valid'][fx].all()
    delta[:,:p]=o
    repeat=(base[None,:p,0]+y[:,:p,0]+Z[:,3,:p,0]*s[0])-(base[None,:p,0]+Z[:,0,:p,0]*s[0])
    repeat_ind=repeat+(Z[:,0,:p,0]-Z[:,2,:p,0])*s[0]
    assert np.max(abs((repeat-o[:,:,0])-(Z[:,3,:p,0]-Z[:,1,:p,0])*s[0]))<1e-8
    values={}
    for lab,sd in [('fix01',np.full(2,.01)),('fix05',np.full(2,.05)),('fix20',np.full(2,.2)),
                   ('prop01',.001*rms),('prop05',.005*rms),('prop20',.02*rms)]:
        yy=(base[:p]+y[:,:p]+Z[:,1,:p]*sd)-(base[:p]+Z[:,0,:p]*sd)
        if lab=='fix01':
            assert np.max(abs(yy-old['delta_mm'][fx]))<1e-8
            yy=old['delta_mm'][fx]
            if np.all(s==.01):assert np.array_equal(o,yy)
        if lab=='prop05' and (s>.01).all():yy=o
        values[lab]=yy;values[lab+'_sd']=sd
    noise=(Z[:,1,:p]-Z[:,0,:p])*s
    values.update(section=sec+noise,support=sup_obs+noise,drift=o+np.array([2,-2])*s,
        nominal=y[:,:p]+Z[:,1,:p]*s,strain=strain_signal+(eps[:,1]-eps[:,0])*5)
    for lab,offset in [('loadplus',.05),('loadminus',-.05),('unknown',np.array([.05,-.05]))]:
        values[lab]=o+(base[:p]+y[:,:p])*offset
    if g=='45':
        blind=[]
        for r in rows(A/'private/cases.csv'):
            if r['g']==g and r['kind']=='blind':
                i=int(r['i']);d=float(r['d']);c=d/(1-d*rho[i])
                for label,v in [('Z10',T[i,:p]/s),('Z100',T[i]/s),('strain',E[i]/5)]:
                    blind.append(dict(g=g,row=r['row'],member=ids[i],d=d,condition=label,norm=np.linalg.norm(c*v)/np.sqrt(2)))
        assert len(blind)==108;table('blind.csv',blind)
    sim_ms=elapsed(t)
    path=f'cache/{g}.npz'
    save(path,ids=ids,nodes=nodes,T=T,rho=rho,sigma=s,p=np.array(p),row=row,delta=delta,repeat=repeat,repeat_ind=repeat_ind,
        rand=rand,E=E,base=base[:p],**values)
    return dict(g=g,n=n,p=p,m=m,first_ms=first_ms,template_ms=template_ms,direct_ms=direct_ms,sim_ms=sim_ms,
         support_dof=int(free[sup]),RMS_C06=rms[0],RMS_WX=rms[1],map_n=len(eq),max_T_mm=err,max_mm=ez,max_microstrain=ee,max_replay_mm=err0,sha=sha(path)),save_layout,gauge_info,proof
def build():
    batch=rows(A/'private/cases.csv')
    for g in graphs:
        rr=sorted([r for r in batch if r['g']==g and r['noise']=='main'],key=lambda r:int(r['row']))
        assert len(rr)==40
        path=Path(f'cache/{g}.json')
        if path.exists():
            assert obj(path)['sha']==sha(path.with_suffix('.npz'));continue
        meta,layout,gauges,proof=build_graph(g,rr)
        for k,records in [('layout',layout),('gauges',gauges),('streams',proof)]:table(f'cache/{g}_{k}.csv',records)
        dump(path,meta);print(g,round(meta['template_ms']),round(meta['direct_ms']),flush=True)
    return dict(graphs=graphs)
