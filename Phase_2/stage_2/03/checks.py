from metrics import *
def permute(x,F,seed):
    rng=np.random.default_rng(seed)
    p,i,j,l,e,f,c=geom(x);ip=rng.permutation(len(p));ie=rng.permutation(len(i))
    coords=np.arange(p.size).reshape(-1,3)[ip].ravel()
    y={q:x[q][ip] for q in ("xyz_m","node_ids")}
    for q in ("member_ids","member_role","length_m","H__E","H__A","E_Pa","area_m2","G1__E","G1__A"):
        y[q]=x[q][ie]
    y["connectivity"]=np.argsort(ip)[x["connectivity"][ie]]
    y["connectivity"][::2]=y["connectivity"][::2,::-1]
    y["free"]=np.sort(np.argsort(coords)[f]);y["fixed"]=np.sort(np.argsort(coords)[c])
    inv=[np.argsort(coords[y["free"]]),np.argsort(ie),np.argsort(coords[y["fixed"]])]
    for perm,ix in zip([coords[y["free"]],ie,coords[y["fixed"]]],inv):
        need(np.array_equal(perm[ix],np.sort(perm)),"sentinel")
    return y,F[:,coords],inv
def run():
    lib=Library("dev");checks=[];tests=[]
    nets={r["id"]:weights(r["id"]) for r in rows("training.csv")}
    for t in lib.tags[::2]:
        x=lib.inputs(t);c=x["fixed"];F=loads(x,["G1__direct_combo__C06","G1__basis__W+X"])
        a,b=F;z=np.zeros_like(a);constraint=z.copy();constraint[c]=np.linspace(1,2000,len(c))
        ids=["zero","double","negative","superpose","cancel","constant","constrained","mixed","renumber"]
        dead=x["H__basis__D_F"].ravel().copy()
        dead+=a-x[HD+"_F"].ravel()
        trial=np.stack([a,b,z,2*a,-a,a+b,a-a,dead,dead+b,constraint,b+constraint])
        xp,fp,idx=permute(x,F,2403)
        k=state(x,"G1");kp=state(xp,"G1")
        G=graph(x,k);G2=graph(xp,kp)
        for rid,w in nets.items():
            Y=predict(G,w,trial,x,k);V=predict(G2,w,fp,xp,kp)
            for j,q in enumerate(Q):
                h=Y[j];offset=-constraint[c] if q=="R" else h[0]*0
                pairs=[(h[2],0*h[0]),(h[3],2*h[0]),(h[4],-h[0]),(h[5],h[0]+h[1]),
                    (h[0]+h[4]-h[6],0*h[0]),(h[8]-h[7],h[1]),(h[9],offset),(h[10],h[1]+offset),
                    (V[j][0][idx[j]],h[0])]
                for name,(u,v) in zip(ids,pairs):
                    e=norm(u-v);d=norm(v);abs_only=d<=FLOOR[j]
                    limit=(1e-12 if q=="u" else 1e-9) if abs_only else (1e-10 if name in ("renumber","constant") else 1e-12)*d
                    checks.append(dict(tag=t,id=rid,channel=q,test=name,absolute=e,ref=d,
                            relative=e/d if not abs_only else None,abs_limit=limit,passed=e<=limit))
            if rid=="0aP_130_11":
                tests.append(dict(tag=t,bias_rejected=norm(Y[0][2]+.001)>1e-12,
                     wrong_order_rejected=norm(V[1][0]-Y[1][0])>1e-10*norm(Y[1][0]),
                     pure_constraint_R_max=np.max(abs(Y[2][9]+constraint[c]))))
    table("linearity.csv",checks);table("injections.csv",tests)
    need(all(r["bias_rejected"] and r["wrong_order_rejected"] for r in tests),"injections")
    bad=[r for r in checks if not r["passed"]]
    print("checks",len(checks),"failed",len(bad),bad[:1],flush=True)
    need(not any(i["test"]=="renumber" for i in bad),"permutation")
if __name__=="__main__":
    t0=now();run();dump("logs/controls.json",dict(wall_s=now()-t0,peak_MiB=memory()))
