"""A2. Reuse A1 on the same nine graphs for each of three separate load families."""
from a1 import *
selected=[min(t for t in dev if t.split('_')[1:3]==[f,g]) for f,g in product(('F1','C1','C2'),('S1','S3','S5'))]
assert len(set(selected))==9
def dispersed(x):
    top=np.unique(x['connectivity'][x['member_role']=='upper_chord'])
    top=top[np.isin(3*top+2,x['free'])]
    assert len(top)>=24
    xy=x['xyz_m'][top,:2]
    xy=(xy-xy.min(0))/np.ptp(xy,axis=0)
    chosen=[]
    dist=-norm(xy-.5,axis=1)
    for i in range(24):
        tied=np.flatnonzero(dist>=dist.max()-1e-12)
        j=min(tied,key=lambda a:int(x['node_ids'][top[a]]))
        chosen.append(j)
        d=norm(xy-xy[j],axis=1)
        dist=d if not i else np.minimum(d,dist)
    assert len(set(chosen))==24
    return top[chosen],len(top)

def points(t,x,k):
    nodes,n=dispersed(x)
    F=np.zeros((24,x['xyz_m'].size))
    dof=3*nodes+2
    F[np.arange(24),dof]=-1000.
    names=[f'P{j:02d}' for j in range(1,25)]
    free=x['free']
    ff=F[:,free]
    close(ff@ff.T,1e6*np.eye(24))
    assert not F[:,x['fixed']].any()
    path=f'points/{t}.npz'
    if not (OUT/path).exists():
        Y,r,_,_=o.direct(x,k,F)
        assert norm(r)/norm(ff)<1e-8
        verify_truth(x,k,F,Y)
        store(path,tag=t,parent=roster[t]['parent'],geometry_id=roster[t]['geometry_id'],
              load=names,node_id=x['node_ids'][nodes],axis='Z',value_N=-1000.,free_dof=free,
              member_id=x['member_ids'],Ffree_N=ff,u_m=Y[0],N_N=Y[1],R_N=Y[2])
    with np.load(OUT/path) as z:
        for key,expected in [('tag',t),('parent',roster[t]['parent']),('geometry_id',roster[t]['geometry_id']),
                             ('node_id',x['node_ids'][nodes]),('load',names),('free_dof',free),('Ffree_N',ff),
                             ('member_id',x['member_ids'])]:
            assert np.array_equal(z[key],expected)
        Y=[z[q] for q in ('u_m','N_N','R_N')]
    eq=verify_truth(x,k,F,Y)
    records=[dict(**info(t),load=c,row0=i,eligible_nodes=n,node_id=x['node_ids'][j],
                  node0=j,dof0=dof[i],free_col0=np.flatnonzero(free==dof[i]).item(),axis='Z',value_N=-1000,
                  x_m=x['xyz_m'][j,0],y_m=x['xyz_m'][j,1],z_m=x['xyz_m'][j,2],FE_equil=eq[i],
                  file=path,sha256=sha(OUT/path)) for i,(c,j) in enumerate(zip(names,nodes))]
    return F,Y,names,records

def spectrum(M):
    s=np.linalg.svd(M,compute_uv=False)
    return s,[int((s>c*s[0]).sum()) for c in cuts]
def fmt(s):
    return '|'.join(map(str,s.tolist()))
def a2():
    old=index([r for r in rows(OUT/'projection.csv') if r['arm']=='0a'],lambda r:(r['tag'],r['group'],r['load']))
    assert len(old)==1140
    ranks=[];pairs=[];fits=[];env=[];nodes=[];residual=[];spec=[]
    for t in dev:
        x,k,G,F,Y=data(t)
        # Check the domain of the old 30-combination rank statement.
        for g,sl in [('combo',slice(8,38)),('basis',slice(0,8))]:
            ff=F[sl][:,x['free']]
            z=o.code(G,F[sl])
            sf,rf=spectrum(ff);sz,rz=spectrum(z)
            spec.append(dict(**info(t),group=g,raw_F=fmt(sf),raw_PF=fmt(sz),
                             **{f'{key}_{cut:.0e}':v[i] for key,v in [('F',rf),('PF',rz)] for i,cut in enumerate(cuts)}))
        if t not in selected:continue
        pF,pY,ploads,nrec=points(t,x,k)
        nodes.extend(nrec)
        for g,ff,yy,loads in [('combo',F[8:],[v[8:] for v in Y],o.C),('basis',F[:8],[v[:8] for v in Y],o.B),('point',pF,pY,ploads)]:
            ctx=dict(**info(t),group=g,arm='0a')
            free=ff[:,x['free']]
            z=o.code(G,ff)
            sF,rF=spectrum(free)
            sz,rz=spectrum(z)
            obs=[]
            for s in seeds:
                step,w=W['0a',s]
                v=o.predict(G,w,ff,x,k)
                actual=add_rows(fits,env,dict(**ctx,method='0aH',seed=s,step=step),loads,x,k,ff,yy,v)
                obs.append(actual)
                if g=='point':
                    _,r=o.recover(x,k,ff,v[0])
                    ratio=(norm(r)/norm(free))**2
                    _,rr=spectrum(r+free)
                    assert rF[0]==24 and rz[0]<=11 and ratio+1e-9>=1-rz[0]/24
                    residual.append(dict(**info(t),seed=s,step=step,rankF=rF[0],rankPF=rz[0],
                        rank_Ku=rr[0],bound=1-rz[0]/24,measured_squared_ratio=ratio,
                        norm_ratio=np.sqrt(ratio),universal_bound=13/24))
            obs=np.array(obs)
            a1p=[];a2p=[]
            for j,(T,p,r,s,d,off) in enumerate(direct_head(x,G,ff,yy)):
                q=codes[j]
                # Rows of T are loads, so the load-side projection acts on the left.
                Z=z/d[:,None]
                L,ss,V,rQ=sv(Z)
                sd,rd=spectrum(free/d[:,None])
                ms=(obs[:,:,j]**2).mean(axis=1)
                for h,cut in enumerate(cuts):
                    U=L[:,:rQ[h]]
                    both=U@(U.T@p[h])
                    a=T-p[h];b=p[h]-both
                    e1,e2,extra=[norm(v,axis=1)**2 for v in (a,T-both,b)]
                    output,combined,encoding=[v.mean() for v in (e1,e2,extra)]
                    cross=float(np.sum(a*b)/len(loads))
                    close(combined,output+encoding,1e-11)
                    assert abs(cross)<1e-10 and min(ms)>=combined-1e-9
                    if h==0:
                        a1p.append(p[0]*d[:,None]-off)
                        a2p.append(both*d[:,None]-off)
                        assert np.all(obs[:,:,j]**2>=e1-1e-9)
                        if g!='point':
                            close(np.sqrt(e1),[float(old[t,g,c][q]) for c in loads])
                            close(np.mean(obs[:,:,j]**2,axis=0),[float(old[t,g,c]['actual_MS_'+q]) for c in loads])
                    ranks.append(dict(**ctx,channel=q,tol=cut,n=len(loads),rank_F=rF[h],rank_PF=rz[h],
                         rank_FD=rd[h],rank_Z=rQ[h],rank_phi=r[h],F_singular=fmt(sF),PF_singular=fmt(sz),
                         FD_singular=fmt(sd),Z_singular=fmt(ss),phi_singular=fmt(s),
                         A1_MS=output,encoding_MS=encoding,A2_MS=combined,inner=cross,
                         identity_error=abs(combined-output-encoding),actual_MS=ms.mean(),remainder=ms.mean()-combined,
                         **{f'actual_MS_{seed}':m for seed,m in zip(seeds,ms)},
                         **{f'remainder_{seed}':m-combined for seed,m in zip(seeds,ms)}))
            for method,pred in [('A1',a1p),('A2',a2p)]:
                e=add_rows(fits,env,dict(**ctx,method=method),loads,x,k,ff,yy,pred)
                for i,c in enumerate(loads):
                    if method=='A1' and g=='point':
                        pairs.append(dict(**ctx,load=c,**{'impossible2_'+q:int(e[i,j]>.02) for j,q in enumerate(codes)}))
        print(t,flush=True)
    assert len(index(nodes,lambda r:(r['tag'],r['node_id'])))==216
    assert len(index(ranks,lambda r:(r['tag'],r['group'],r['channel'],r['tol'])))==243
    assert len(index(fits,lambda r:(r['tag'],r['group'],r['load'],r['method'],r.get('seed'))))==9*62*5
    table('rank.csv',ranks)
    table('load_spectra.csv',spec)
    table('point_keys.csv',nodes)
    table('point_floor.csv',pairs)
    table('balance.csv',residual)
    table('a2_fields.csv',fits)
    table('envelope_a2.csv',env)
if __name__=='__main__':a2()
