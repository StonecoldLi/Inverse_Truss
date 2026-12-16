"""Build exact sufficient statistics, checked against the original free-DOF fields."""
from ops import *
from collections import defaultdict

def stats(lib,t):
    x=lib.inputs(t);y=lib.targets(t);meta=lib.items[t]
    need(set(meta["slots"])==set(KEYS) and set(y)=={s+"_"+q for s in KEYS for q in Q},t)
    need(len(set(a["state_id"] for a in meta["states"].values()))==7,t)
    acc=defaultdict(list)
    f,c=x["free"],x["fixed"]
    for s in ST:
        keys=[r for r in S if r.split("__")[0]==s]
        k=state(x,s);G=graph(x,k);F=loads(x,keys);Y=target(y,keys)
        if s=="H":
            need(norm(combos()@F[:8]-F[8:])/norm(F[8:])<1e-12,t)
            need(np.allclose(x[HD+"_F"],x[H[13]+"_F"],atol=1e-9,rtol=1e-12),t)
        else:
            a=meta["states"][s];j,=np.flatnonzero(x["member_ids"]==a["members"][0])
            kd=state(x,"H").copy();kd[j]*=1-a["d"]
            need(np.allclose(k,kd,rtol=1e-14),t+s)
            F0=loads(x,[HD,H[2]])
            if s.startswith("G"):
                F0[0,3*x["connectivity"][j]+2]+=a["d"]*x["H__mass"][j]*9.81/2
            need(np.max(abs(F0-F))<1e-8,t+s+" load")
        for key in keys:
            r=meta["slots"][key]
            need(r["state_id"]==meta["states"][s]["state_id"] and key=="__".join((s,r["case_type"],r["case"])),key)
        b,A,K=matrix(x,k=k)
        U=G["U"]; V=(b[:,f]@U)*k[:,None]; T=A[c][:,f]@U
        div=K@U;ff=F[:,f]
        acc["z"].append(code(G,F));acc["g"].append(G["g"][None])
        # X'X depends only on state. X'y and denominator depend on the actual load.
        scale=np.ptp(x["xyz_m"],0)[:2].max()/np.mean(x["E_Pa"]*x["area_m2"])
        for name,X,tgt,den in [("U",U,Y[0],np.maximum(1e-24,(Y[0]**2).sum(1))),
               ("N",G["N"],Y[1],np.maximum(1e-12,(Y[1]**2).sum(1))),
               ("T",G["T"],Y[2]+F[:,c],np.maximum(1,(Y[2]**2).sum(1))),
               ("V",V,Y[1],np.maximum(1e-12,(Y[1]**2).sum(1))),
               ("R",T,Y[2]+F[:,c],np.maximum(1,(Y[2]**2).sum(1))),
               ("A",div,ff,np.maximum(1e-24,(ff**2).sum(1))),
               ("E",U,ff,np.maximum(1e-24,(ff**2).sum(1))*scale)]:
            gram=(U.T@div)*.5 if name=="E" else X.T@X
            acc[name+"m"].append(gram[None])
            acc[name+"b"].append((tgt@X)*(.5 if name=="E" else 1))
            acc[name+"d"].append(1/den);acc[name+"c"].append((tgt**2).sum(1)*(0 if name=="E" else 1))
    return {key:np.concatenate(arr) for key,arr in acc.items()}

def prep():
    start=now();tags=[];parents=[];acc=defaultdict(list)
    for role in ("train","dev"):
        lib=Library(role)
        for t in lib.tags:
            a=stats(lib,t)
            for k,v in a.items():
                need(np.isfinite(v).all(),k);acc[k].append(v)
            tags.append(t);parents.append(lib.items[t]["parent"])
        print(role,len(tags),now()-start,flush=True)
    need(len(set(parents))==160,"split")
    dump("cache/tags.json",tags)
    for key,v in acc.items():np.save(make("cache/"+key+".npy"),np.concatenate(v))
    dump("cache/preparation.json",dict(wall=now()-start,rss_MiB=memory(),parents=len(tags),slots=len(S),precision="FP64"))
if __name__=="__main__":prep()
