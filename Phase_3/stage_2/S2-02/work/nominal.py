"""Nominal-only layout adapter. Reconstruct required Z rows from two-load equilibrium."""
import numpy as np
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import splu
import sources

def prepare(x,s,r,ax):
    N,diag=sources.validate(x,r)
    p=len(s)
    ids=x["member_ids"]
    assert p==int(r["p"])==int(ax["p"])
    assert [int(v["rank"]) for v in s]==list(range(1,p+1))
    assert all(np.array_equal(ax[k],x[l]) for k,l in [("ids","member_ids"),("rho","rho"),("sigma","sigma"),("role","member_role")])
    assert np.allclose(ax["N"],N,atol=1e-6,rtol=1e-9)
    paired=sources.spec(x,r["family"],"main")
    q=2*p
    Sigma=paired["cov"]/2
    P=np.kron(np.ones((p,p))/p,np.eye(2))
    nominal=dict(paired,profile="declared",reference="nominal",cov=Sigma)
    joint=dict(paired,profile="declared",reference="shared",cov=Sigma+P*Sigma.diagonal())
    xyz,ends,free=x["xyz_m"],x["connectivity"],x["free"]
    L=x["length_m"]
    d=(xyz[ends[:,1]]-xyz[ends[:,0]])/L[:,None]
    b=csr_matrix((np.c_[-d,d].ravel(),(3*ends[:,:,None]+np.arange(3)).ravel(),np.arange(0,6*len(ids)+1,6)),
                 shape=(len(ids),xyz.size))[:,free]
    lu=splu((b.T@diags(x["E_Pa"]*x["area_m2"]/L)@b).tocsc())
    node_id={a:i for i,a in enumerate(x["node_ids"])}
    healthy=lu.solve(x["force"].reshape(2,-1).T[free])
    H=np.zeros((p,len(free)))
    sites=[]
    scales=[]
    nZ=0
    for j,v in enumerate(s):
        a=int(v["slot"])
        if v["kind"]=="Z":
            assert ax["nodes"][a]==v["id"]
            slot=3*node_id[v["id"]]+2
            col=int(np.searchsorted(free,slot))
            assert free[col]==slot
            H[j,col]=1000.
            sites.append("Z/"+v["id"])
            scales.extend(x["sigma"])
            nZ+=1
        else:
            assert v["kind"]=="axial" and ids[a]==v["id"]
            assert list(x["node_ids"][ends[a]])==[v["end1"],v["end2"]]
            H[j]=1e6*b[a].toarray().ravel()/L[a]
            sites.append("/".join(["axial",v["id"],v["end1"],v["end2"]]))
            scales.extend([5.,5.])
    assert len(set(sites))==p
    zT=(b@lu.solve(H.T))[:,:,None]*N[:,None,:]
    err=0.
    for j,v in enumerate(s):
        a=int(v["slot"])
        if v["kind"]=="axial":
            t=ax["Q"][list(ax["U"]).index(a),:,None]*ax["N"]
            err=max(err,float(np.max(np.abs(t-zT[:,j]))))
            zT[:,j]=t
        elif a<p:
            assert np.max(abs(x["T"][:,a]-zT[:,j]))<1e-7
            zT[:,j]=x["T"][:,a]
    assert err<1e-4
    D=np.zeros((q,2))
    D[::2,0],D[1::2,1]=(H@healthy).T
    mix=dict(paired,profile="declared",T=zT.reshape(len(ids),q),directions=D,
             channels=tuple(site+"/"+load for site in sites for load in paired["loads"]),
             cov=np.diag(2*np.square(scales)))
    meta=dict(p=p,Z=nZ,axial=p-nZ,axial_check=err,**diag)
    return dict(mix=mix,paired=paired,nominal=nominal,joint=joint),meta
