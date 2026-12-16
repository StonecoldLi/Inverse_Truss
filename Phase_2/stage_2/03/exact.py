"""Sparse LU, full-precision independent endpoint check against all declared development slots."""
from ops import *
def run():
    lib=Library("dev");times=[];cases=[];start=now()
    for tag in lib.tags:
        x=lib.inputs(tag);y=lib.targets(tag)
        for s in ST:
            keys=[r for r in KEYS if r.split("__")[0]==s]
            F=loads(x,keys);k=state(x,s)
            Y,r,_,cost=direct(x,k,F)
            times.append(dict(tag=tag,state=s,rhs=len(keys),**cost))
            T=target(y,keys)
            E=np.array([rel(a,b,j) for j,(a,b) in enumerate(zip(Y,T))]).T
            for i,key in enumerate(keys):
                cases.append(dict(tag=tag,key=key,u=E[i,0],N=E[i,1],R=E[i,2],equil=norm(r[i])/norm(F[i,x["free"]])))
            need(np.max(E)<1.e-10 and all(a["equil"]<=1e-10 for a in cases[-len(keys):]),(tag,s))
    need(len(cases)==1530 and len(times)==210,"coverage")
    table("exact.csv",cases);table("exact_cost.csv",times)
    dump("exact.json",dict(wall_s=now()-start,peak_MiB=memory(),maxima={q:max(i[q] for i in cases) for q in ["u","N","R","equil"]}))
    print(read("exact.json"))
if __name__=="__main__":run()
