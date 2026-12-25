"""Trusted nominal adapter. Reads no observations or scoring data."""
import hashlib
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

KEYS = ("member_ids","T","rho","sigma","pick","base","free","node_ids","force",
        "length_m","E_Pa","area_m2","connectivity","xyz_m","member_role")


def read_registry(path):
    with np.load(path, allow_pickle=False) as f:
        return {k:f[k] for k in KEYS}


def validate(x, row):
    free, pick = x["free"], x["pick"]
    n = (free % 3 == 2).sum()
    p, m = len(pick), len(x["member_ids"])
    assert (p,m,n) == tuple(int(row[k]) for k in ("p","members","free_z"))
    assert (n+9)//10 == p and len(set(pick)) == p
    assert x["T"].shape == (m,p,2) and x["base"].shape == (p,2)
    assert np.array_equal(x["sigma"], [float(row["sigma_C06"]),float(row["sigma_WX"])])
    assert x["force"].shape == (2,len(x["node_ids"]),3)
    xyz = x["xyz_m"]
    nodes = free[free%3==2]//3
    dist = np.full(n, np.inf)
    for j in pick:
        i = int(np.argmax(dist))
        assert nodes[i] == j
        dist = np.minimum(dist, ((xyz[nodes]-xyz[j])**2).sum(axis=1))
        dist[i] = -1
    ends, length = x["connectivity"], x["length_m"]
    vec = (xyz[ends[:,1]]-xyz[ends[:,0]]) / length[:,None]
    b = sparse.csr_matrix((np.c_[-vec,vec].ravel(), (3*ends[:,:,None]+np.arange(3)).ravel(),
                           np.arange(0,6*m+1,6)),shape=(m,xyz.size))[:,free]
    k = x["area_m2"]*x["E_Pa"]/length
    force = x["force"].reshape(2,-1).T[free]
    K = (b.T@sparse.diags(k)@b).tocsc()
    u = splu(K).solve(force)
    rel = np.max(np.linalg.norm(K@u-force,axis=0)/np.linalg.norm(force,axis=0))
    assert rel < 1e-8
    rms = np.sqrt(np.mean((1000*u[free%3==2])**2,axis=0))
    assert np.allclose(np.maximum(.01,.005*rms),x["sigma"],rtol=1e-10,atol=1e-11)
    err = np.max(np.abs(1000*u[np.searchsorted(free,3*pick+2)]-x["base"]))
    assert err < 1e-8
    N = k[:,None]*(b@u)
    return N, dict(rms_C06=rms[0],rms_WX=rms[1],base_err_mm=err,relative_balance=rel,
                   support_X_dof0=int(free[free%3==0][-1]))


def spec(x, family, noise):
    p, m = len(x["pick"]), len(x["member_ids"])
    base = x["base"]
    D = np.zeros((2*p,2))
    D[::2,0], D[1::2,1] = base[:,0],base[:,1]
    sd = x["sigma"] if noise == "main" else np.full(2,.01)
    support = hashlib.sha256(x["free"].astype("<i8").tobytes()).hexdigest()
    return dict(ids=tuple(map(str,x["member_ids"])), family=family, profile="geo10",
                channels=tuple(str(node)+"/Z/"+load for node in x["node_ids"][x["pick"]]
                               for load in ("C06","W+X")),
                loads=("C06","W+X"), T=x["T"].reshape(m,2*p), rho=x["rho"],
                directions=D,cov=np.diag(np.tile(2*sd**2,p)),reference="paired",
                support=support,linear_axial=True,validated=True)


def one(model, delta):
    return dict(channels=model["channels"],loads=model["loads"],support=model["support"],
                reference=model["reference"],model_id=model["model_id"],delta=delta,
                valid=np.ones(model["q"],dtype=bool))
