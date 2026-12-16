from ops import *
from functools import lru_cache

@lru_cache(None)
def weights(rid,step=None):
    p="runs/"+rid+"/";info=read(p+"done.json")
    step=step or info["beststep"]
    need(step%100==0 and step<=info["step"] and info["plan"]==sha("plan.json"),rid)
    need(sha(p+"weights.npz")==info["weights_sha"],rid)
    with np.load(R/p/"weights.npz") as a:return [a[q][step//100-1] for q in a.files]

def metrics(x,k,F,T,P):
    # Rows by load. All raw values SI except explicit physical display units.
    U=P[0];L,r=recover(x,k,F,U);f=x["free"];c=x["fixed"];ff=F[:,f]
    den=np.maximum(norm(ff,axis=1),1.e-12)
    out={}
    for j,(q,p,t) in enumerate(zip(Q,P,T)):
        err=p-t;size=norm(t,axis=1)
        out[q]=rel(p,t,j);out["truth_"+q]=size;out["abs_"+q]=norm(err,axis=1)
        out["rmse_"+q]=out["abs_"+q]/np.sqrt(p.shape[1])
        cen=norm(t-t.mean(1,keepdims=True),axis=1)
        out["r2_"+q]=1-np.divide(out["abs_"+q]**2,cen**2,out=np.full(len(t),np.nan),where=cen>0)
        idx=np.argmax(abs(err),axis=1)
        out["max_error_"+q]=np.max(abs(err),axis=1)
        out["max_index_"+q]=[f,np.arange(len(k)),c][j][idx]
    out["fixed_m"]=np.zeros(len(U))
    out["equil"]=norm(r,axis=1)/den;out["residual_N"]=norm(r,axis=1)
    out["constitutive"]=rel(P[1],L[1],1)
    out["reaction"]=rel(P[2],L[2],2)
    out["energy_J"]=.5*((r-ff)*U).sum(1)
    out["exact_J"]=-.5*(ff*T[0]).sum(1)
    out["energy_gap"]=(out["energy_J"]-out["exact_J"])/np.maximum(abs(out["exact_J"]),1.e-20)
    out["E"]=(out["u"]+out["N"]+out["R"])/3
    out["peak_mm"]=np.max(abs(U[:,f%3==2]),axis=1)*1000
    out["FE_mm"]=np.max(abs(T[0][:,f%3==2]),axis=1)*1000
    peak=np.argmax(abs(T[1]),axis=1);idx=np.arange(len(U))
    out["critical_id"]=x["member_ids"][peak].astype(int)
    out["critical_kN"]=P[1][idx,peak]/1000;out["FE_kN"]=T[1][idx,peak]/1000
    for name,v in out.items():
        if not name.startswith("r2_"):need(np.isfinite(v).all(),name)
    return out

def increment(PH,PD,TH,TD,*,eligible=None):
    """Eligibility affects wins only. FE strength and finite observed errors remain available."""
    if eligible is not None:
        eligible=np.asarray(eligible)
        need(eligible.dtype==np.bool_ and eligible.shape==(len(TH[0]),),"pair eligibility")
    out={}
    for j,q in enumerate(Q):
        a=PD[j]-PH[j];b=TD[j]-TH[j];e=norm(a-b,axis=1)
        den=norm(b,axis=1);s=np.maximum(TAU[j],.001*norm(TH[j],axis=1))
        strong=den>s
        need(np.isfinite(e).all(),"increment")
        out["delta_"+q]=den;out["tau_"+q]=s;out["strong_"+q]=strong
        out["error_"+q]=e;out["win_"+q]=strong&(e<den)
        if eligible is not None:out["win_"+q]&=eligible
        out["rel_"+q]=np.divide(e,den,out=np.full(len(b),np.nan),where=strong)
    return out

def stack(outputs):
    return {k:np.concatenate([o[k] for o in outputs]) for k in outputs[0]}
def flat(values):
    return [np.concatenate(q,axis=0) for q in zip(*values)]
def take(y,ix):
    return [a[ix] for a in y]
def bundle(tag,x,y,methods,common):
    targets=target(y,KEYS);F=loads(x,KEYS)
    slices=[slice(0,38)]+[slice(i,i+2) for i in range(38,50,2)]+[slice(50,51)]
    states=ST+["H"]
    G={s:graph(x,state(x,s)) for s in ST}
    out=[];dif=[];sens=[];cost=[]
    meta=[]
    # Direct and reconstructed channel evaluation with the same weights and the same development cases.
    for rid,step,W in methods:
        pred=[];same=[];times=[]
        for s,sl in zip(states,slices):
            k=state(x,s)
            if W is None:
                v=direct(x,k,F[sl])[0]
            else:
                t=now()
                if len(W)==3:
                    h=encode(W,code(G[s],F[sl]),G[s]["g"])[0]
                    U=(h@W[2])@G[s]["U"].T
                    v=recover(x,k,F[sl],U)[0]
                else:v=predict(G[s],W,F[sl],x,k)
                times.append(now()-t)
            pred.append(v)
            if W is not None and len(W)>3:same.append(recover(x,k,F[sl],v[0])[0])
        for label,P in [("model",flat(pred))]+([("same_u",flat(same))] if same else []):
            meta.append(dict(id=rid,step=step,output=label))
            mm=stack([metrics(x,state(x,s),F[sl],take(targets,sl),take(P,sl)) for s,sl in zip(states,slices)])
            da=np.arange(38,50);hi=np.tile([50,2],6)
            xm=increment(take(P,hi),take(P,da),take(targets,hi),take(targets,da))
            Z=[combos()@q[:8] for q in P];cm=metrics(x,state(x,"H"),F[8:38],take(targets,slice(8,38)),Z)
            for j,q in enumerate(Q):
                cm["vs_direct_"+q]=rel(Z[j],P[j][8:38],j)
            out.append(mm);dif.append(xm);sens.append(cm)
    return {**{"total_"+k:np.stack([r[k] for r in out]) for k in out[0]},
            **{"delta_"+k:np.stack([r[k] for r in dif]) for k in dif[0]},
            **{"basis_"+k:np.stack([r[k] for r in sens]) for k in sens[0]}},meta

def score():
    begin=now();dev=Library("dev")
    tr=rows("training.csv");common=min(int(i["step"]) for i in tr)
    methods=[("LU",0,None)]
    for j in tr:
        for pt in sorted({common,int(j["beststep"])}):
            methods.append((j["id"],pt,weights(j["id"],pt)))
    for i,tag in enumerate(dev.tags):
        result,meta=bundle(tag,dev.inputs(tag),dev.targets(tag),methods,common)
        if i==0:
            dump("index.json",dict(common=common,methods=meta,total=KEYS,basis=H[8:],delta=D))
        np.savez(make(f"cases/{tag}.npz"),**result)
        if i%5==4:print(i+1,now()-begin,flush=True)
    dump("scoring.json",dict(wall_s=now()-begin,peak_MiB=memory(),common=common,views=len(meta)))
if __name__=="__main__":score()
