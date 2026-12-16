"""Save independent FD fields, neural AD and secondary direction probes before any target join."""
from derivative_checks import *
import directions as chain
def packed(result):
    return np.stack([np.concatenate(result[k]) for k in ARMS])
def extra(x,idx,wind,gravity):
    k=state(x,"H");f=x["free"];F=x[H[2]+"_F" if wind else HD+"_F"].ravel()
    kp=k*0;kp[idx]=-k[idx];fp=F*0
    if gravity:
        for j in idx:fp[3*x["connectivity"][j]+2]+=9.81*x["H__mass"][j]/2
    K=matrix(x,k=k)[2];Kp=matrix(x,k=kp)[2]
    lu=splu(K.tocsc());u=lu.solve(F[f]);du=lu.solve(fp[f]-Kp@u)
    z={"LU":chain.unpack(x,k,kp,fp,u,du)};warm={0:(u*0,u*0)}
    g=graph(x,k);g1=graph(x,k+kp)
    for m in MAIN:
        ui,di,z[m],hh=chain.neural(g,g1,x,k,kp,F,fp,wbest(m))
        if m.startswith("0aP"):z[hard(m[-2:])]=hh
        if m.startswith("0bP"):warm[int(m[-2:])]=(ui,di)
    for seed,(v,dp) in warm.items():
        w,r=chain.expand(K,Kp,F[f],fp[f],v,dp)[20]
        z[pc("T20",seed)]=chain.unpack(x,k,kp,fp,w,r)
    y0=direct(x,k,F[None])[0];y1=direct(x,k+.1*kp,(F+.1*fp)[None])[0]
    return packed(z),np.concatenate([v[0] for v in y0]),np.concatenate([v[0] for v in y1])
def probes(tag):
    start=now();root=f"probe/{tag}/";meta=root+"manifest.json"
    if (O/meta).exists():return tag
    x=unpack("inputs/"+tag+".npz");r={}
    for member in L["fd"][tag]:
        j,=np.flatnonzero(x["member_ids"]==member)
        for mech in "MG":
            data={}
            for z,ds in [(0.,[0,.0005,.001,.002]),(.1,[.1,.099,.101,.0995,.1005])]:
                a=slug(mech,z)
                for i,d in enumerate(ds):data[a+"_"+str(i)]=packed(primal(x,j,mech,d))
                ad=ad_network(x,j,z,mech)[1]
                data[a+"_AD"]=np.stack([np.concatenate(ad[m]) for m in ARMS if m in ad])
            p=root+member+mech+".npz";putz(p,data);r[p]=digest(p)
    reg=np.flatnonzero(x["region_G__A"]<x["H__A"])
    need(len(reg)==3,"region")
    ext={}
    for name,idx,wind,gravity in [(member+"_wind",np.flatnonzero(x["member_ids"]==member),True,False) for member in L["fd"][tag]]+[
              ("region_M",reg,False,False),("region_G",reg,False,True),("region_wind",reg,True,False)]:
        z,u,v=extra(x,idx,wind,gravity)
        ext[name]=z;ext[name+"_ref"]=np.stack([u,v])
    p=root+"other.npz";putz(p,ext);r[p]=digest(p)
    save(meta,dict(tag=tag,lock=digest("lock.json"),input=digest("inputs/"+tag+".npz"),model_order=ARMS,files=r,seconds=now()-start,peak=memory()))
    return tag
if __name__=="__main__":
    for tag in L["E"]:print(probes(tag),flush=True)
