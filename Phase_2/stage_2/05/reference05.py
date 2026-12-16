"""Scoring only. Independent 6x6 element assembly and direct solves on the development set."""
from records05 import *
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from numpy.linalg import norm
def direct(a,mode,d,spec):
    x=a.x;i,j=x["connectivity"].T
    z=x["xyz_m"][j]-x["xyz_m"][i];l=norm(z,axis=1);e=z/l[:,None]
    v=a.vector(d);area=x["area_m2"]*(1-v) if mode in ("A","G") else x["area_m2"]
    E=x["E_Pa"]*(1-v) if mode=="M" else x["E_Pa"]
    k=area*E/l;rows=np.c_[3*i,3*i+1,3*i+2,3*j,3*j+1,3*j+2]
    axes=np.c_[-e,e];block=np.einsum("i,ij,ik->ijk",k,axes,axes)
    K=sp.coo_matrix((block.ravel(),(np.repeat(rows,6,1).ravel(),np.tile(rows,(1,6)).ravel())),shape=(a.n*3,)*2).tocsr()
    if spec=="C06":
        F=x["H__direct_combo__C06_F"].copy()
        if mode=="G":
            loss=(x["area_m2"]-area)*l*x["density_kg_m3"]
            for ends in (i,j):np.add.at(F,ends,-.5*loss[:,None]*x["gravity_m_s2"])
    elif spec=="W+X":F=x["H__basis__W+X_F"].copy()
    else:
        need(spec[0]=="point","reference load")
        F=np.zeros((a.n,3));F[a.nodes[str(spec[1])],"XYZ".index(spec[2])]=spec[3]
    f=F.ravel();u=np.zeros_like(f);u[a.f]=spsolve(K[a.f][:,a.f].tocsc(),f[a.f])
    forces=k*np.sum((u.reshape(-1,3)[j]-u.reshape(-1,3)[i])*e,axis=1)
    return u[a.f],forces,(K@u-f)[a.c]
def anchors(a,member):
    from gate import forward
    p=ROOT.parent/"02/learning/dev";tag=a.tag
    item=json.loads((p/"catalog.json").read_bytes())[tag]
    status=item["states"]["G3"]
    need(status["members"]==[member] and status["d"]==item["states"]["M3"]["d"],"preselected rod")
    src=p/tag/"main_y.npz";need(sha(src)==item["labels_sha"],"development reference")
    results=[]
    with np.load(src,allow_pickle=False) as ar:
        for mode in "HMAG":
            for spec in ("C06","W+X"):
                m="H" if mode=="H" else "G3" if mode=="G" else "M3"
                key=m+("__direct_combo__C06" if spec=="C06" else "__basis__W+X")
                d={} if mode=="H" else {member:status["d"]}
                out=forward(a,mode,d,spec)
                for j,q in enumerate("uNR"):
                    ref=ar[key+"_"+q].ravel();err=norm(out.y[j]-ref)/max(norm(ref),CONFIG["relative_floor"][j])
                    results.append(dict(tag=tag,member=member,mode=mode,d=d.get(member,0.),load=spec,q=q,
                        source=key,relative=err,passed=err<=1.e-12))
    return results
def balance(a,y,F,k):
    u,N,R=y;U=np.zeros_like(F);U[a.f]=u
    x=a.x["xyz_m"];e=(x[a.j]-x[a.i])/a.x["length_m"][:,None]
    strain=((U.reshape(-1,3)[a.j]-U.reshape(-1,3)[a.i])*e).sum(1)
    n=k*strain
    internal=np.zeros_like(x)
    for nodes,sign in ((a.i,-1),(a.j,1)):np.add.at(internal,nodes,sign*e*n[:,None])
    r=internal.ravel()-F
    p=F.copy();p[a.c]+=R;p=p.reshape(-1,3)
    s=norm(F.reshape(-1,3),axis=1).sum()
    return dict(fixed=norm(U[a.c]),equilibrium=norm(r[a.f])/max(norm(F[a.f]),1e-12),
       constitutive=norm(N-n)/max(norm(n),1e-6),reaction=norm(R-r[a.c])/max(norm(r[a.c]),1.),
       force=norm(p.sum(0))/max(s,1.),moment=norm(np.cross(x,p).sum(0))/max(np.ptp(x,axis=0)[:2].max()*s,1.))
