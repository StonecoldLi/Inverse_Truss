"""Selection uses the nominal mechanical system and the carried physical Z locations."""
def assemble(xyz,ends,length,free):
    direction=(xyz[ends[:,1]]-xyz[ends[:,0]])/length[:,None]
    assert np.max(abs(np.linalg.norm(direction,axis=1)-1))<1e-9
    return sparse.csr_matrix((np.c_[-direction,direction].ravel(),(3*ends[:,:,None]+np.arange(3)).ravel(),
                              np.arange(0,6*len(ends)+1,6)),shape=(len(ends),xyz.size))[:,free]
def solve(b,k,F):
    K=(b.T@sparse.diags(k)@b).tocsc();lu=splu(K)
    u=lu.solve(F)
    assert np.max(np.linalg.norm(K@u-F,axis=0)/np.linalg.norm(F,axis=0))<1e-8
    return u,lu
def choose(ends,pick,priority):
    taken=set();out=[]
    for node in pick:
        adjacent=np.flatnonzero((ends==node).any(1))
        remaining=[i for i in adjacent if i not in taken]
        if not remaining:raise ValueError('no unused adjacent member')
        j=min(remaining,key=priority)
        taken.add(j);out.append(j)
    return np.array(out)
def canonical(xyz,ends,length,k,allowed,force,pick):
    # All linear solves for the selection run in the same physical basis.
    i=np.lexsort(xyz.T[::-1]);inverse=np.argsort(i)
    assert len(np.unique(xyz,axis=0))==len(xyz)
    undirected=np.sort(inverse[ends],axis=1)
    assert len(np.unique(undirected,axis=0))==len(ends)
    j=np.lexsort(undirected.T[::-1])
    c=undirected[j];free=np.flatnonzero(allowed[i].ravel())
    b=assemble(xyz[i],c,length[j],free)
    u,_=solve(b,k[j],force[:,i,:].reshape(2,-1).T[free])
    e=.5*k[j,None]*(b@u)**2
    assert np.min(e.sum(0))>0
    share=(e/e.sum(0)).mean(1)
    quant=np.round(share,12)
    selected=choose(c,inverse[pick],lambda q:(-quant[q],q))
    return j[selected],share[np.argsort(j)],np.argsort(j)
def graph(g,trows,streams,gauges):
    t=tic()
    with np.load(A/f'registry/{g}.npz',allow_pickle=False) as x:
        xyz,edges,L,F,pick,free,ids=[x[z] for z in ('xyz_m','connectivity','length_m','force','pick','free','member_ids')]
        k=x['area_m2']*x['E_Pa']/L
        T,h,s=x['T'],x['rho'],x['sigma']
    n,m,p=len(xyz),len(ids),len(pick)
    allowed=np.zeros(xyz.size,dtype=bool);allowed[free]=True;allowed=allowed.reshape(n,3)
    old=choose(edges,pick,lambda q:q)
    reverse=choose(edges,pick,lambda q:-q)
    assert [r['member'] for r in gauges]==ids[old].tolist()
    start=tic()
    new,e,physical=canonical(xyz,edges,L,k,allowed,F,pick)
    select_ms=ms(start)
    rng=np.random.default_rng([404312,g])
    ni=np.arange(n);mj=np.arange(m)
    nodeorder=rng.permutation(n);barorder=rng.permutation(m)
    probes=[('node',nodeorder,mj,False),('reverse',ni,mj[::-1],False),('bar',ni,barorder,False),
            ('end',ni,mj,True),('combined',nodeorder,barorder,True)]
    checks=[]
    for label,i,j,flip in probes:
        inv=np.argsort(i);ends=inv[edges[j]]
        if flip:ends=ends[:,::-1]
        alt,weights,rank=canonical(xyz[i],ends,L[j],k[j],allowed[i],F[:,i,:],inv[pick])
        assert np.array_equal(j[alt],new) and np.array_equal(physical[j],rank)
        assert np.array_equal(weights,e[j])
        checks.append(dict(g=g,test=label,points=p,identical=int(np.sum(j[alt]==new)),score_diff=float(np.max(abs(weights-e[j])))))
    def loc(j):
        a,b=sorted(tuple(xyz[i].tolist()) for i in edges[j])
        return '|'.join(','.join(map(str,z)) for z in (a,b))
    overlap=set(old)&set(new)
    records=[dict(g=g,rank=q+1,x=xyz[node,0],y=xyz[node,1],z=xyz[node,2],
                  legacy=ids[a],reverse=ids[r],energy=ids[b],legacy_endpoints=loc(a),energy_endpoints=loc(b),
                  legacy_share=e[a],energy_share=e[b],energy_length_m=L[b],energy_physical_rank=physical[b]+1,
                  shared_noise=int(b in overlap),legacy_slot=(list(old).index(b)+1 if b in overlap else ''))
             for q,(node,a,r,b) in enumerate(zip(pick,old,reverse,new))]
    # Original assembly order below, independent of the canonical selection calculation.
    b=assemble(xyz,edges,L,free)
    u,lu=solve(b,k,F.reshape(2,-1).T[free])
    N=k[:,None]*(b@u)
    energy=.5*N**2/k[:,None]
    diff=np.max(abs(e-(energy/energy.sum(0)).mean(1)))
    assert diff<1e-10
    ix=np.r_[old,new]
    def strain(v):return 1e6*(b[ix]@v)/L[ix,None]
    baseline=strain(u)
    # Independent adjoint solve generates templates for both placements.
    response=b@lu.solve(b[ix].toarray().T)
    U=response[:,:,None]*N[:,None,:]*1e6/L[ix][None,:,None]
    with np.load(P/f'cache/{g}.npz',allow_pickle=False) as original:
        errtemplate=np.max(abs(U[:,:p]-original['E']))
        assert errtemplate<1e-6
        U[:,:p]=original['E']
        old_y=original['strain'];z=original['delta'][:,:p];route=original['row']
        assert np.array_equal(ids,original['ids'])
    assert len(route)==40
    check=[];noises=[];ys=[]
    idmap={v:i for i,v in enumerate(ids)}
    for row in route:
        r=trows[g,row];meta=streams[g,row]
        js=[idmap[r[key]] for key in ('member','member2') if r[key]]
        ds=[float(r[key]) for key in ('d','d2')][:len(js)]
        k2=k.copy()
        for j,d in zip(js,ds):k2[j]*=1-d
        delta=strain(solve(b,k2,F.reshape(2,-1).T[free])[0])-baseline if js else np.zeros_like(baseline)
        if len(js)==1:
            j=js[0];d=ds[0]
            check.append(np.max(abs(delta-U[j]*d/(1-h[j]*d))))
        stream=int(meta['stream'])
        eps=np.random.default_rng([40403,g,stream]).standard_normal((2,p,2))
        assert sha(eps.tobytes())==meta['strain']
        field=np.random.default_rng([404311,g,stream]).standard_normal((2,m,2))
        field[:,physical[old]]=eps
        draw=field[:,physical[ix]]
        assert np.array_equal(draw[:,:p],eps)
        for b1 in overlap:
            assert np.array_equal(draw[:,p+list(new).index(b1)],eps[:,list(old).index(b1)])
        noises.append(dict(g=g,row=row,stream=stream,shared=len(overlap),old=meta['strain'],new=sha(draw[:,p:].tobytes())))
        ys.append(delta+(draw[1]-draw[0])*5.)
    y=np.array(ys)
    replay=np.max(abs(y[:,:p]-old_y))
    assert len(check)==24 and max(check)<1e-5 and replay<1e-8,(g,max(check),replay)
    assert all(np.array_equal(y[:,list(old).index(j)],y[:,p+list(new).index(j)]) for j in overlap)
    f=io.BytesIO()
    np.savez(f,T=T,h=h,s=s,ids=ids,U=U,z=z,y=y,row=route)
    save(f'packet{g}.npz',f.getvalue())
    stats=dict(g=g,p=p,m=m,reverse_changed=int(np.sum(reverse!=old)),reverse_only=len(set(reverse)-set(old)),
               reverse_shared=len(set(old)&set(reverse)),energy_changed=int(np.sum(new!=old)),energy_shared=len(overlap),
               legacy_share=sum(e[old]),energy_share=sum(e[new]),selection_ms=select_ms,total_ms=ms(t),mapping=len(check),
               max_template_diff=errtemplate,max_map_error=max(check),max_obs_diff=replay,max_share_diff=diff)
    return stats,checks,records,noises
def main():
    def bycase(name):return {(int(r['g']),int(r['row'])):r for r in rows(P/name)}
    truth=bycase('truth.csv');streams=bycase('streams.csv');gauges=list(rows(P/'gauges.csv'))
    stats=[];probes=[];layout=[];fields=[]
    for g in gs:
        st,c,r,z=graph(g,truth,streams,[i for i in gauges if int(i['g'])==g])
        stats.append(st);probes.extend(c);layout.extend(r);fields.extend(z)
        print(g,round(st['total_ms']),flush=True)
    table('graphs.csv',stats);table('invariance.csv',probes);table('layout.csv',layout);table('noise.csv',fields)
    return dict(graphs=len(stats),probes=len(probes),sensors=len(layout),cases=len(fields))
