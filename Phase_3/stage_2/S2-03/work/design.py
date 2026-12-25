"""Prior-only two-load displacement operators and nested measurement layouts."""
from collections import Counter
from heapq import heappush, heappop, heapify
from time import perf_counter
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu

def _operator(x):
    """All axes use the same global physical node coordinates and positive DOF signs."""
    xyz,ends,free=x["xyz_m"],x["connectivity"],x["free"]
    m,n=len(ends),len(free)
    assert xyz.shape==(len(x["node_ids"]),3) and len(set(x["node_ids"]))==len(xyz)
    assert m==len(x["member_ids"])==len(set(x["member_ids"])) and ends.shape==(m,2)
    assert x["force"].shape==(2,len(xyz),3)
    assert 0<=free[0]<free[-1]<xyz.size and np.all(free[1:]>free[:-1])
    assert ends.min()>=0 and ends.max()<len(xyz)
    delta=xyz[ends[:,1]]-xyz[ends[:,0]]
    length=np.linalg.norm(delta,axis=1)
    assert np.all(length>0) and np.allclose(length,x["length_m"],rtol=1e-10,atol=1e-11)
    h=delta/x["length_m"][:,None]
    k=x["E_Pa"]*x["area_m2"]/x["length_m"]
    assert k.shape==(m,) and np.all(k>0)
    b=csr_matrix((np.c_[-h,h].ravel(),(3*ends[:,:,None]+np.arange(3)).ravel(),
                  np.arange(0,6*m+1,6)),shape=(m,xyz.size))[:,free]
    K=(b.T@diags(k)@b).tocsc()
    lu=splu(K)
    F=x["force"].reshape(2,-1).T[free]
    u=lu.solve(F)
    assert np.all(np.linalg.norm(F,axis=0)>0)
    residual=float(np.max(np.linalg.norm(K@u-F,axis=0)/np.linalg.norm(F,axis=0)))
    assert residual<1e-8
    N=k[:,None]*(b@u)
    G=np.empty((m,n))
    rho=np.empty(m)
    equilibrium=0.
    for first in range(0,m,64):
        ix=slice(first,first+64)
        rhs=b[ix].T.toarray(order='F')
        V=lu.solve(rhs)
        equilibrium=max(equilibrium,float(np.max(np.abs(K@V-rhs))))
        rho[ix]=k[ix]*np.diag(b[ix]@V)
        G[ix]=1000*V.T
    rho_err=float(np.max(np.abs(rho-x["rho"])))
    assert rho_err<1e-8 and equilibrium<1e-6 and np.isfinite(G).all()
    z=3*x["pick"]+2
    sel=np.searchsorted(free,z)
    assert np.array_equal(free[sel],z)
    base_err=float(np.max(np.abs(1000*u[sel]-x["base"])))
    rank_err=float(np.max(np.abs(G[:,sel,None]*N[:,None,:]-x["T"])))
    assert base_err<1e-8 and rank_err<1e-6
    rms=np.array([np.sqrt(np.mean(np.square(1000*u[free%3==a]),axis=0)) for a in range(3)])
    sd=np.maximum(.005*rms,.01)
    assert np.allclose(sd[2],x["sigma"],rtol=1e-10,atol=1e-11)
    sd[2]=x["sigma"]
    return G,N,1000*u,sd,dict(health_balance=residual,impulse_error=equilibrium,rho_error=rho_err,
           geo_base_error_mm=base_err,geo_template_error_mm=rank_err)

def _prior(x,G,N,sd):
    role=x["member_role"]
    counts=Counter(role)
    assert set(counts)=={"upper_chord","lower_chord","web"}
    w=np.array([1/(3*counts[r]) for r in role])
    assert len(w)==len(N) and abs(w.sum()-1)<1e-11
    powers=.5/(sd**2) @ (N*N).T
    powers*=np.square(.25/(1.-.25*x["rho"]))
    V=np.square(np.ascontiguousarray(G.T))
    for i,a in enumerate(x["free"]%3):
        V[i]*=powers[a]
    assert np.isfinite(V).all()
    return V,w

def _greedy(V,w,candidates,k,station=None):
    """Lazy upper bounds for J, individual selection ties by original DOF."""
    cand=np.asarray(candidates,dtype=int)
    if k==0:return np.empty(0,dtype=int)
    assert k<=len(cand) and len(np.unique(cand))==len(cand)
    q=[]
    for first in range(0,len(cand),64):
        ids=cand[first:first+64]
        gains=np.log1p(V[ids])@w
        q.extend((-float(v),int(i),-1) for v,i in zip(gains,ids))
    heapify(q)
    s=np.ones(len(w))
    chosen=set()
    taken=[]
    total=0.
    for step in range(k):
        while q:
            neg,i,at=heappop(q)
            if station is not None and station[i] in chosen:continue
            if at==step:break
            v=float(np.log1p(V[i]/s)@w)
            assert 0<=v<=-neg+1e-10
            heappush(q,(-v,i,step))
        else:raise AssertionError("exhausted feasible channels")
        s+=V[i]
        taken.append(i)
        if station is not None:chosen.add(station[i])
        total-=neg
    assert abs(float(np.log(s)@w)-total)<1e-9
    return np.asarray(taken,dtype=int)

def build(g,x):
    """Return an m x nfree flexibility operator, two member forces and nominal layouts.

    G[i,a] * N[i,l] = template of rod i on free slot a, load l, in mm.
    Ties in the design calculation follow free slot order. The observation model
    separately handles tied candidate rods by complete groups.
    """
    g=int(g)
    assert 25<=g<=54
    t0=perf_counter()
    G,N,mu,sd,stats=_operator(x)
    t1=perf_counter()
    free=x['free']
    station=free//3
    axis=free%3
    sigma=sd[axis]
    all_slots=np.arange(len(free),dtype=np.int64)
    z=all_slots[axis==2]
    geo=np.searchsorted(free,3*x['pick']+2)
    n=len(z)
    p=(n+9)//10
    assert len(geo)==p and np.array_equal(station[geo],x['pick'])
    # Explicit lookup uses -1 for constrained components; only complete triplets enter site.
    grid=np.full((len(x["node_ids"]),3),-1,dtype=np.int64)
    grid[station,axis]=all_slots
    triples=np.flatnonzero((grid>=0).all(axis=1))
    assert len(triples)>0
    ztri=grid[triples,2]
    V,w=_prior(x,G,N,sd)
    t2=perf_counter()
    # Entire paths are nested except that the directional optimum on a fixed
    # subset must be recomputed when the eligible stations change.
    full_z=_greedy(V,w,z,n)
    site=full_z if len(ztri)==n else _greedy(V,w,ztri,len(ztri))
    pool=_greedy(V,w,all_slots,n)
    one=_greedy(V,w,all_slots,p,station)
    selaxis=np.random.Generator(np.random.PCG64([2026122501,g,0])).integers(0,3,size=len(site))
    random=np.random.Generator(np.random.PCG64([2026122501,g,1])).permutation(all_slots)[:p]
    layouts={(10,'geo'):geo,(10,'one'):one,(10,'random'):random}
    for rate in (1,10,25,100):
        count=(rate*n+99)//100
        size=min(count,len(site))
        fixed_z=site[:size]
        nodes=station[fixed_z]
        xyz=grid[nodes].ravel()
        assert np.all(xyz>=0) and np.array_equal(xyz[2::3],fixed_z)
        chosen=_greedy(V,w,np.sort(xyz),size,station)
        rand=grid[nodes,selaxis[:size]]
        assert set(station[chosen])==set(nodes)==set(station[rand])
        layouts[rate,'z']=full_z[:count]
        layouts[rate,'site']=fixed_z
        layouts[rate,'axis']=chosen
        layouts[rate,'rand']=rand
        layouts[rate,'xyz']=xyz
        layouts[rate,'pool']=pool[:count]
        if 3*count<=n:
            layouts[rate,'z3']=full_z[:3*count]
    t3=perf_counter()
    for key,index in layouts.items():
        i=index.astype(np.int64,copy=False)
        assert i.ndim==1 and len(np.unique(i))==len(i)>0
        assert i.min()>=0 and i.max()<len(free)
        assert np.array_equal(grid[station[i],axis[i]],i)
        layouts[key]=i
        # Short variable names with a fixed set of keys across all development graphs.
        stats['J%d_%s'%key]=float(np.log1p(V[i].sum(axis=0))@w)
    stats.update(operator_s=t1-t0,design_matrix_s=t2-t1,greedy_s=t3-t2,
                 layout_check_s=perf_counter()-t3,tri_nodes=len(triples),
                 axis_free_x=int((axis==0).sum()),axis_free_y=int((axis==1).sum()),axis_free_z=n)
    return G,N,mu,sigma,layouts,stats
