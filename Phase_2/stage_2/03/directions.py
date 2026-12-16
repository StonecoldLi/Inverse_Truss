"""Exact chain rule through the network and through each PCG update, including Jacobi changes."""
from pcg import *
def unpack(x,k,kp,Fp,u,du):
    # d(Dk Bu) and d(B.T N - F); the second term uses the actual predicted displacement.
    b=incidence(x);f=x["free"];c=x["fixed"]
    N=k*(b[:,f]@du)+kp*(b[:,f]@u)
    return [du,N,(b.T@N-Fp)[c]]
def neural(G,G1,x,k,kp,F,Fp,W):
    # pool, gate inputs, U and N are affine in this one bar damage. Include both F' and pool'.
    z=code(G,F[None]);zp=code(G,Fp[None])+code(G1,F[None])-z
    h,y,t=encode(W,z,G["g"])
    dh=(zp@W[0])*(1+t)+y*(1-t*t)*((G1["g"]-G["g"])@W[1])
    def head(i,name):
        v=h@W[i]
        return (G[name]@v[0],G[name]@(dh@W[i])[0]+(G1[name]-G[name])@v[0])
    u,up=head(2,"U");hard=unpack(x,k,kp,Fp,u,up)
    if len(W)==3:return u,up,hard,hard
    return u,up,[up,head(3,"N")[1],head(4,"T")[1]-Fp[x["fixed"]]],hard

def expand(K,Kp,b,bp,u,up):
    d=1/K.diagonal();dp=-d*d*Kp.diagonal()
    r=b-K@u;rp=bp-Kp@u-K@up
    z=d*r;zp=d*rp+dp*r
    p=z.copy();pp=zp.copy()
    rz=r@z;rzp=rp@z+r@zp
    out={0:(u,up)}
    for it in range(1,21):
        a=K@p;ap=K@pp+Kp@p
        h=p@a;hp=pp@a+p@ap
        need(h>0 and rz>0,"direction curvature")
        alpha=rz/h;alphap=(rzp-alpha*hp)/h
        u,up=u+alpha*p,up+alphap*p+alpha*pp
        r,rp=r-alpha*a,rp-alphap*a-alpha*ap
        if it in STEPS:out[it]=(u,up)
        if norm(K@u-b)<=1.e-12*max(norm(b),1.e-12):
            need(it==20,"differentiation at early branch")
            break
        z=d*r;zp=d*rp+dp*r
        q=r@z;qp=rp@z+r@zp
        beta=q/rz;betap=(qp-beta*rzp)/rz
        p,pp=z+beta*p,zp+betap*p+beta*pp
        rz,rzp=q,qp
    return out

def roster():
    return {r["id"]:weights(r["id"]) for r in rows("training.csv") if r["size"] in ("25","130")}
def single(x,k,F,models):
    # Only the primal path, for an independent numerical derivative.
    ans={};G=graph(x,k);K=matrix(x,k=k)[2];f=x["free"]
    ans["LU"]=[a[0] for a in direct(x,k,F[None])[0]]
    for rid,W in models.items():
        ans[rid]=[a[0] for a in predict(G,W,F[None],x,k)]
        if len(W)>3:ans[rid+"_hard"]=[a[0] for a in recover(x,k,F[None],ans[rid][0][None])[0]]
    for s in (0,*SEEDS):
        u0=np.zeros(len(f)) if not s else ans[f"0bP_130_{s}"][0]
        for j in STEPS:
            u=pcg(K,1/K.diagonal(),F[f],u0,1e-12,j)[0]
            ans[f"PCG_{s}_{j}"]=[a[0] for a in recover(x,k,F[None],u[None])[0]]
    return ans

def main():
    lib=Library("dev");models=roster();data=[];checks=[];cost=[]
    for tag in lib.tags:
        start=now();x=lib.inputs(tag);a=lib.items[tag]["states"]["M1"]
        j,=np.flatnonzero(x["member_ids"]==a["members"][0]);need(x["member_role"][j]=="upper_chord",tag)
        k=state(x,"H");kp=k*0;kp[j]=-k[j]
        F=x[HD+"_F"].ravel();f=x["free"]
        K=matrix(x,k=k)[2];Kp=matrix(x,k=kp)[2]
        lu=splu(K.tocsc());u=lu.solve(F[f])
        G=graph(x,k);G1=graph(x,k+kp)
        for mech in "MG":
            Fp=np.zeros_like(F)
            if mech=="G":Fp[3*x["connectivity"][j]+2]=x["H__mass"][j]*9.81/2
            up=lu.solve(Fp[f]-Kp@u)
            truth=unpack(x,k,kp,Fp,u,up)
            y0=direct(x,k,F[None])[0];y1=direct(x,k+.1*kp,(F+.1*Fp)[None])[0]
            thresholds=np.maximum(TAU,.001*np.array([norm(q) for q in y0]))
            deltas=np.array([norm(b-a) for a,b in zip(y0,y1)])
            records={"LU":truth};warm={0:(u*0,u*0)}
            for rid,W in models.items():
                v,vp,out,hard=neural(G,G1,x,k,kp,F,Fp,W)
                records[rid]=out
                if len(W)>3:records[rid+"_hard"]=hard
                if rid.startswith("0bP_130_"):warm[int(rid.split("_")[-1])]=(v,vp)
            for seed,(v,vp) in warm.items():
                st=now()
                for step,(w,wp) in expand(K,Kp,F[f],Fp[f],v,vp).items():
                    records[f"PCG_{seed}_{step}"]=unpack(x,k,kp,Fp,w,wp)
                cost.append(dict(tag=tag,mechanism=mech,seed=seed,expand_s=now()-st))
            # Second-order right difference at both step sizes for every sampled graph.
            ds=(0.,.0005,.001,.002)
            primal=[single(x,k+d*kp,F+d*Fp,models) for d in ds]
            for name,Y in records.items():
                for i,q in enumerate(Q):
                    yp,ref=Y[i],truth[i];mag=norm(yp);den=norm(ref)
                    base=dict(tag=tag,member=a["members"][0],mechanism=mech,method=name,q=q)
                    h=thresholds[i]/.1
                    vals=[v[name][i] for v in primal]
                    errors=[norm((-3*vals[0]+4*vals[j]-vals[j+1])/(2*ds[j])-yp)/max(mag,h) for j in (2,1)]
                    good=errors[1]<=1.e-5 and errors[1]<=max(.8*errors[0],1e-7)
                    near=mag<=1.e-10*max(den,h) or den<=1.e-10*h
                    cosine=float((yp@ref)/(mag*den)) if not near else np.nan
                    data.append(dict(**base,true_norm=den,pred_norm=mag,delta10=deltas[i],tau=thresholds[i],
                        strong=deltas[i]>thresholds[i],near_zero=near,cosine=cosine,ratio=mag/den if den else np.nan,
                        scaled_error=norm(yp-ref)/max(den,h),fd_coarse=errors[0],fd_fine=errors[1],fd_pass=good))
                    if not good:checks.append(data[-1])
        print(tag,round(now()-start,2),len(checks),flush=True)
    table("directions.csv",data);table("direction_cost.csv",cost)
    dump("direction_checks.json",dict(total=len(data),fd_failed=len(checks),
        fe_failures=sum(r["method"]=="LU" for r in checks),scope="upper chord, H point, M and G, C06, all dev"))
if __name__=="__main__":
    st=now();main();dump("logs/directions.json",dict(wall_s=now()-st,peak_MiB=memory()))
