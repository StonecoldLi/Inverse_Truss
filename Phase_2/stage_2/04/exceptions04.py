"""Materialize raw vectors from committed direction files. No new model calls or solves."""
from direction_score import Fields,output,slug
from tables import *
def vectors():
    fd=rows(O/"failures/FD.csv") if (O/"failures/FD.csv").exists() else []
    examples=rows(O/"failures/E_examples.csv")
    # Include a concrete reversed neural direction for each mechanism, channel and point.
    by=group([r for r in examples if r["reason"]=="negative" and r["model"].startswith("0aP_130")],"mode","d","q")
    todo=[dict(r,reason="FD") for r in fd]+[min(v,key=lambda r:float(r["cos"])) for v in by.values()]
    index=[]
    for (tag,),v in group(todo,"tag").items():
        x=unpack(f"inputs/{tag}.npz");g=Fields(x);slices=np.cumsum([len(g.f),g.m])
        for r in v:
            m,mech,d,q,j=r["model"],r["mode"],float(r["d"]),r["q"],r["member"]
            k=list(x["member_ids"]).index(j);blk=g.block(k,k+1,mech);c=Q.index(q)
            def get(a):
                z=g.decode(a,output(g,tag,a,mech,d),blk,d)
                return tuple(i[c][:,0] for i in z)
            y,vp=get(m);y0,ref=get("LU")
            loc=(x["free"],x["member_ids"],x["fixed"])[c]
            a=dict(index=loc,model_response=y,FE_response=y0,model_derivative=vp,FE_derivative=ref)
            if r["reason"]=="FD":
                # Reconstruct the independent h=.0005 stencil from the original probe outputs.
                path=f"probe/{tag}/{j}{mech}.npz"
                arm=load(f"probe/{tag}/manifest.json")["model_order"].index(m)
                z=unpack(path)
                def field(i):return np.split(z[slug(mech,d)+"_"+str(i)][arm],slices)[c]
                a["fine_FD"]=(field(4)-field(3))/.001 if d else (-3*field(0)+4*field(1)-field(2))/.001
            out="failures/vectors/"+str(len(index)+1).zfill(3)+".npz"
            putz(out,a);index.append(dict(tag=tag,member=j,mode=mech,d=d,q=q,model=m,reason=r["reason"],file=out,hash=digest(out)))
    savecsv("failures/vector_index.csv",index)
    print(len(index),"vectors")
def detail():
    parents=[]
    for t in L["E"]:
        x=rows(O/f"bars/{t}/parents.csv")
        for r in x:r["method"]=model(r["model"])
        parents.extend(x)
    report=[]
    for keys in [("method","mode","q","d","role"),("method","mode","q","d","role","scale")]:
        for k,v in group(parents,*keys).items():
            r=dict(scale="all",load="C06");r.update(dict(zip(keys,k)))
            by=group(v,"tag");r["parents"]=len(by);r["seeds"]=len(group(v,"model"))
            for name in ("total","strong","valid","strong_valid","near","negative","good90","precise","wins"):
                r[name]=sum(int(z[name]) for z in v)
            r["weak"]=r["total"]-r["strong"]
            r["negative_fraction"]=r["negative"]/r["strong_valid"] if r["strong_valid"] else None
            for key in ("cos","ratio","relative","weak_abs","hop2_rel","hop3_rel"):
                w={t:avg(b,key) for (t,),b in by.items() if all(z[key] for z in b)}
                z=ci(w,True)
                r[key]=z["value"];r[key+"_n"]=len(w)
                if r["scale"]=="all":r[key+"_lo"]=z["lo"];r[key+"_hi"]=z["hi"]
            report.append(r)
    savecsv("tables/E_breakdown.csv",report)
if __name__=="__main__":vectors();detail()
