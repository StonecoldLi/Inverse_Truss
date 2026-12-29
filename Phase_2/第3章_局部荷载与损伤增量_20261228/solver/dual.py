"""Two numerically equivalent reference routes used for pressure-rank sensitivity.
Route 1 preserves the original base forces, summation order and assembly.
Route 2 uses the direct combination force and the free stiffness.
"""
from core import *
def archival(x,base,C):
    p=x['xyz_m'];e=x['connectivity'];i,j=e.T
    vec=p[j]-p[i];l=norm(vec,axis=1)
    k=x['E_Pa']*x['area_m2']/l
    dofs=(e[:,:,None]*3+np.arange(3)).reshape(-1,6)
    a=vec/l[:,None]
    B=sp.coo_matrix((np.c_[-a,a].ravel(),(np.repeat(np.arange(len(i)),6),dofs.ravel())),shape=(len(i),p.size)).tocsr()
    f=x['free'];c=x['fixed']
    K=(B.T@B.multiply(k[:,None])).tocsc()
    lu=factor(K[f][:,f].tocsc())
    def sol(F):
        U=np.zeros_like(F);U[:,f]=lu.solve(np.asfortranarray(F[:,f].T)).T
        N=(B@U.T).T*k
        return [U[:,f],N,(B[:,c].T@N.T).T-F[:,c]]
    Y=sol(x['F'])
    W=np.vstack([C,np.eye(8)[[0]*4]+.52*np.eye(8)[2:6]])
    assert relative(W@base,x['F'][:34])<1.e-12
    for r,b in zip(Y,sol(base)):r[:34]=W@b
    return Y
def cutoff(y):
    j=np.flatnonzero(y<0)
    assert len(j)
    k=int(np.ceil(.1*len(j)))
    take=j[np.argsort(y[j],kind='stable')[:k]]
    bound=y[take[-1]]
    extra=np.flatnonzero((y<0)&(y<=bound+max(1.e-6,1.e-8*abs(bound))))
    return np.sort(take),extra,-bound
def switch(t,ids,cases,A,B,logs):
    mid=ids['member_ids'].astype(int)
    def describe(arr):return ' '.join(map(str,mid[arr]))
    for name,y,z in zip(cases,A,B):
        u,p,cut=cutoff(y);v,q,cut2=cutoff(z)
        assert np.array_equal(p,q) and len(u)==len(v)
        a=np.setdiff1d(u,v);b=np.setdiff1d(v,u)
        logs.append(dict(tag=t,key=name,n_compressed=sum(y<0),strict=len(u),inclusive=len(p),added=len(p)-len(u),
                  changed=len(a),source_only=describe(a),direct_only=describe(b),added_at_boundary=describe(np.setdiff1d(p,u)),
                  force_gap_N=np.ptp(y[np.r_[a,b]]) if len(a) else 0.,limit_N=cut,limit_direct_N=cut2,
                  max_force_change_N=max(abs(y-z))))
def scorecut(t,model,seed,keys,P,A,B,metrics):
    for name,y,z,h in zip(keys[:30],A[:30],B[:30],P[:30]):
        s,i,c=cutoff(y);d,b,cd=cutoff(z)
        def score(v,choose):return float(np.maximum(-v[choose]-np.maximum(-h[choose],0.),0).mean()/1e3)
        old=score(y,s);new=score(z,d);inc=score(y,i);incd=score(z,b)
        metrics.append(dict(tag=t,key=name,model=model,seed=seed,base_kN=old,direct_kN=new,
                            inclusive_kN=inc,inclusive_direct_kN=incd,change_kN=inc-old,route_kN=new-old))
