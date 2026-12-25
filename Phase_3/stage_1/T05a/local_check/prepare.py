def main():
    r=rows(take(P/'source/members.csv'))
    with np.load(take(X),allow_pickle=False) as a:
        xyz,ids,free,fixed=[a[k] for k in ['xyz_m','node_ids','free','fixed']]
        assert len(free)==260 and len(fixed)==34 and len(ids)==98
        basis=np.stack([a['H__basis__'+l+'_F'].ravel() for l in ['D','Lr','W+X','W-X']],axis=1)
        F=basis@np.array([[1,.75,.45,0],[1,.75,0,.45],[0,0,1,0],[0,0,0,1]]).T
        assert np.max(abs(F[:,0]-a['H__direct_combo__C06_F'].ravel()))<1e-8
    idx={str(t):k for k,t in enumerate(ids)}
    B=np.zeros((336,294));k=np.zeros(336)
    for i,v in enumerate(r):
        assert v['tag']==cfg['graph'] and int(v['member'])==i+1
        a,b=[idx[v['node'+n]] for n in ['1','2']]
        D,t,E,L,I,A=[float(v[n]) for n in 'D t E L I A'.split()]
        h=xyz[b]-xyz[a]
        assert abs(np.linalg.norm(h)-L)<1e-10 and abs(math.pi*(D-t)*t/A-1)<1e-12
        assert abs(math.pi*(D**4-(D-2*t)**4)/64/I-1)<1e-12
        B[i,3*a:3*a+3]=-h/L;B[i,3*b:3*b+3]=h/L
        k[i]=E*A/L
    w=B[:,free];K=(w.T*k)@w
    u=np.zeros_like(F);u[free]=np.linalg.solve(K,F[free])
    N=k[:,None]*(B@u);res=B.T@N-F
    target=np.array([[float(v['N_'+s]) for s in loads] for v in r])
    assert np.max(abs(N-target))<1e-7 and np.max(abs(res[free]))<1e-7
    total=F.copy();total[fixed]+=res[fixed]
    for force in total.T:
        assert np.linalg.norm(force.reshape(-1,3).sum(0))<1e-6
        assert np.linalg.norm(np.cross(xyz,force.reshape(-1,3)).sum(0))<1e-6
    result=[];check=[]
    for m,v in specs.items():
        i=m-1;assert r[i]==v
        lam=k[i]*w[i]@np.linalg.solve(K,w[i])
        env=k[i]*(1/lam-1)
        remove=K-k[i]*np.outer(w[i],w[i])
        np.linalg.cholesky(remove)
        direct=1/(w[i]@np.linalg.solve(remove,w[i]))
        assert abs(env-direct)<1e-5
        pull=direct*w[i]@np.linalg.solve(remove,F[free])
        assert np.max(abs(pull-N[i]/lam))<1e-7
        result.append(dict(graph=cfg['graph'],parent=v['parent'],member=m,kind=v['kind'],node1=v['node1'],node2=v['node2'],
            length_m=v['L'],gauge_start_m=float(v['L'])/2-.05,gauge_end_m=float(v['L'])/2+.05,k0=k[i],leverage=lam,env=env,
            EI_L=float(v['E'])*float(v['I'])/float(v['L']),**{'N_'+s:N[i,j] for j,s in enumerate(loads)}))
        for d in cfg['d']:
            um=np.linalg.solve(K-d*k[i]*np.outer(w[i],w[i]),F[free])
            dx=w[i]@um;new=(1-d)*k[i]*dx
            assert np.max(abs(new-N[i]*(1-d)/(1-d*lam)))<1e-7
            assert np.max(abs(new+env*dx-pull))<1e-7
            for j,label in enumerate(loads):
                check.append(dict(member=m,load=label,d=d,N0=N[i,j],N=new[j],dx_mm=dx[j]*1000,source_gap_N=N[i,j]-target[i,j],
                  full_condensed_gap_N=new[j]+env*dx[j]-pull[j],equivalent_drive_N=pull[j],rest_gap=env-direct))
    table('split.csv',result);table('straight.csv',check)
    dump('source.json',dict(n=1344,max_N_gap=float(np.max(abs(N-target))),residual=float(np.max(abs(res[free]))),
          matrix_condition=np.linalg.cond(K),straight=len(check)))
    print([(v['member'],v['leverage'],v['env']) for v in result])
