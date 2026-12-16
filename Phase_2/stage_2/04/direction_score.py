"""Read saved predictions, reconstruct original DOF vectors and aggregate by member IDs."""
from allbars import *
from score import neighbors
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import defaultdict
CH=128
def output(g,tag,m,mech,d):
    return np.load(O/f"directions/{tag}/{slug(mech,d)}/{latent(m)}.npy",mmap_mode="r")
def ratios(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)
def cosine(a,b,eps):
    t=norm(b,axis=0);p=norm(a,axis=0);e=norm(a-b,axis=0)
    near=(t<=1.e-10*eps)|(p<=1.e-10*np.maximum(t,eps))
    return dict(mag=t,pred=p,abs_diff=e,scaled=e/np.maximum(t,eps),near=near,
                cos=ratios(inner(a,b),p*t),ratio=ratios(p,t))
def norm3(v,ix):return np.array([norm(a) for a in np.split(v,ix)])
def additional(tag,g):
    p=unpack("probe/"+tag+"/other.npz");ix=np.cumsum([len(g.f),g.m])
    out=[]
    for key,v in p.items():
        if key.endswith("_ref"):continue
        h,y=p[key+"_ref"];tau=np.maximum(TAU,.001*norm3(h,ix));signal=norm3(y-h,ix)
        for i,m in enumerate(ARMS):
            for j,(a,b) in enumerate(zip(np.split(v[i],ix),np.split(v[-1],ix))):
                z=cosine(a[:,None],b[:,None],tau[j]/.1)
                out.append(dict(tag=tag,probe=key,model=m,q=Q[j],tau=tau[j],delta=signal[j],strong=signal[j]>tau[j],
                                **{k:r[0] for k,r in z.items()}))
    return out
def check_jvp(g,tag,mech,fd):
    result=[];ids=[list(g.x["member_ids"]).index(j) for j in L["fd"][tag]]
    slices=np.cumsum([len(g.f),g.m]);members=g.x["member_ids"];valid={}
    neural=[m for m in ARMS if m!="LU" and not cold(m)]
    for j in ids:
        mem=members[j];y=unpack("probe/"+tag+"/"+mem+mech+".npz")
        tau=np.maximum(TAU,.001*norm3(y[slug(mech,0)+"_0"][-1],slices))
        blk=g.block(j,j+1,mech)
        for d in (0.,.10):
            s=slug(mech,d);v=[y[s+"_"+str(k)] for k in range(4 if not d else 5)]
            D1,D2=([(-3*v[0]+4*v[2]-v[3])/.002,(-3*v[0]+4*v[1]-v[2])/.001] if not d
                   else [(v[2]-v[1])/.002,(v[4]-v[3])/.001])
            for i,m in enumerate(ARMS):
                A,V=g.decode(m,output(g,tag,m,mech,d),blk,d)
                u=np.concatenate([a[:,0] for a in A]);w=np.concatenate([a[:,0] for a in V])
                ad=y[s+"_AD"][neural.index(m)] if m in neural else w
                den=np.maximum(norm3(ad,slices),tau/.1)
                e1=norm3(D1[i]-ad,slices)/den;e2=norm3(D2[i]-ad,slices)/den
                ref=norm3(w-ad,slices)/den
                p=norm3(u-v[0][i],slices)/np.maximum(norm3(v[0][i],slices),FLOOR)
                for z,q in enumerate(Q):
                    good=bool(e2[z]<=1.e-5 and e2[z]<=max(.8*e1[z],1.e-7) and ref[z]<=1e-8 and p[z]<=1e-8)
                    valid[m,d,z,j]=good
                    fd.append(dict(tag=tag,member=mem,mode=mech,d=d,model=m,q=q,primal=p[z],
                       derivative="torch_AD" if m in neural else ("FE" if m=="LU" else "20_unrolled"),
                       ad_vs_jvp=ref[z] if m in neural else None,coarse=e1[z],fine=e2[z],valid=int(good)))
    return valid,ids
def row_score(g,tag,mech,m,blk,d,Y,FD,ref,tau,S,ok):
    h=blk[1];sl=blk[0];a,da=Y;truth=ref[1]
    for j,q in enumerate(Q):
        r=cosine(da[j],truth[j],tau[j]/.1)
        for key,val in r.items():S[key][j,sl]=val
        S["valid"][j,sl]=(~r["near"])&np.isfinite(r["cos"])&np.isfinite(r["ratio"])
        for bar in FD:
            if sl.start<=bar<sl.stop and not (ok[m,d,j,bar] and ok["LU",d,j,bar]):S["valid"][j,bar]=False
def summary(tag,g,m,mech,d,S,roles,out):
    for role,ix in roles.items():
        for j,q in enumerate(Q):
            v={k:r[j,ix] for k,r in S.items() if r.ndim==2}
            strong=v["strong"];valid=v["valid"];sel=strong&valid
            def av(z,mask):return float(np.mean(z[mask])) if mask.any() else None
            cos=v["cos"];rat=v["ratio"]
            record=dict(tag=tag,family=tag.split("_")[1],scale=tag.split("_")[2],model=m,mode=mech,d=d,q=q,role=role,
                total=len(ix),strong=strong.sum(),valid=valid.sum(),strong_valid=sel.sum(),near=v["near"].sum(),
                negative=(sel&(cos<0)).sum(),cos=av(cos,sel),ratio=av(rat,sel),scaled=av(v["scaled"],strong),
                good90=(sel&(cos>=.90)&(rat>=.8)&(rat<=1.25)).sum(),
                precise=(sel&(cos>=.999)&(rat>=.99)&(rat<=1.01)).sum(),
                wins=(strong&(v["error"]<v["den"])).sum(),relative=av(ratios(v["error"],v["den"]),strong),
                weak_abs=av(v["error"],~strong))
            if j==0:
                for h in [2,3]:
                    den=S["den"+str(h)][ix];err=S["err"+str(h)][ix]
                    mask=strong&(den>0)
                    record[f"hop{h}_n"]=mask.sum();record[f"hop{h}_rel"]=av(ratios(err,den),mask)
            out.append(record)
def process(tag):
    start=now();root="bars/"+tag+"/";done=root+"done.json"
    if (O/done).exists():return tag
    need((O/"complete.json").exists(),"first verify FE against stored targets")
    g=Fields(unpack("inputs/"+tag+".npz"))
    A=neighbors(g.x);A2=A@A;A3=A2@A
    maps=[(a[g.i]+a[g.j])[:,g.f//3].tocsr() for a in (A2,A3)]
    roles={"all":np.arange(g.m),**{r:np.flatnonzero(g.x["member_role"]==r) for r in ("upper_chord","lower_chord","web")}}
    out=[];fd=[];other=additional(tag,g);files={}
    for mech in "MG":
        ok,ids=check_jvp(g,tag,mech,fd)
        refs=[output(g,tag,"LU",mech,d) for d in (0.,.1)]
        for m in ARMS:
            values=[output(g,tag,m,mech,d) for d in (0.,.1)]
            both=[]
            for _ in (0,1):
                both.append({k:np.empty((3,g.m),bool if k in ("strong","near","valid") else float)
                      for k in ("mag","pred","abs_diff","near","scaled","cos","ratio","valid","strong","den","error")})
            loc={k:np.empty(g.m) for k in ("den2","den3","err2","err3")}
            for i in range(0,g.m,CH):
                sl=slice(i,min(g.m,i+CH));blk=g.block(sl.start,sl.stop,mech)
                P=[g.decode(m,z,blk,d) for z,d in zip(values,(0.,.1))]
                T=[g.decode("LU",z,blk,d) for z,d in zip(refs,(0.,.1))]
                tau=np.maximum(TAU,.001*np.array([norm(t[:,0]) for t in T[0][0]]))
                for j,q in enumerate(Q):
                    delta=T[1][0][j]-T[0][0][j]
                    error=(P[1][0][j]-P[0][0][j])-delta
                    den=norm(delta,axis=0);err=norm(error,axis=0)
                    for s in both:
                        s["den"][j,sl]=den;s["error"][j,sl]=err;s["strong"][j,sl]=den>tau[j]
                    if not j:
                        for h,mat in enumerate(maps,2):
                            mask=(mat[sl].toarray()>0).T
                            loc["den"+str(h)][sl]=norm(delta*mask,axis=0)
                            loc["err"+str(h)][sl]=norm(error*mask,axis=0)
                for ix,d in enumerate((0.,.1)):row_score(g,tag,mech,m,blk,d,P[ix],ids,T[ix],tau,both[ix],ok)
            result=dict(member=g.x["member_ids"],role=g.x["member_role"],tau=tau,**loc)
            for z,(d,s) in enumerate(zip((0.,.1),both)):
                s.update(loc);summary(tag,g,m,mech,d,s,roles,out)
                for k,v in s.items():
                    if k in loc:continue
                    if k in ("den","error","strong"):result[k]=v
                    else:result[k+str(z)]=v
                need(np.isfinite(s["scaled"]).all() and np.isfinite(s["error"]).all(),"nonfinite")
            f=root+mech+"_"+m+".npz";putz(f,result);files[f]=digest(f)
    for k,v in [("parents",out),("fd",fd),("other",other)]:
        f=root+k+".csv";savecsv(f,v);files[f]=digest(f)
    save(done,dict(tag=tag,files=files,total=len(out),fd=len(fd),seconds=now()-start,peak=memory()))
    return tag
if __name__=="__main__":
    st=now()
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(process,t) for t in sorted(L["E"],key=lambda t:t.split("_")[2],reverse=True)]
        for j in as_completed(jobs):print(j.result(),now()-st,flush=True)
