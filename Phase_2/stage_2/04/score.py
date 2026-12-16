"""One-way held-out join. Loaded only after the input-only predictors have committed all files."""
from exam import *
import subprocess,traceback
from collections import defaultdict
from scipy.sparse import csr_matrix
def selection(tag,s,x,p,T):
    consistent=check(tag,s,x,p,for_scoring=True)
    a,k=candidate(x,s);keys=groups(tag)[s]
    need(set(T)=={key+"_"+q for v in groups(tag).values() for key in v for q in Q} or tag.startswith("dev"),"truth keys")
    targets=target(T,keys)
    need(all(np.isfinite(v).all() for v in targets),"targets")
    F=loads(x,keys);out=[];pred={}
    actual,best=roster(tag,s)
    for ident in best:
        i=actual.index(ident);m=bench_key(ident)
        Y=[p[q][i] for q in Q]
        vals=metrics.metrics(a,k,F,targets,Y)
        if m=="LU":need(max(vals["E"])<1.e-9 and max(vals["equil"])<1.e-9,"independent FE "+tag+" "+s)
        for j,key in enumerate(keys):
            _,family,scale,_=tag.split("_")
            code="C" if tag in L["C"] else ("D" if "point_Z" in key else "A" if key in H[8:] else "anchor" if s=="H" else "E")
            valid=bool(p["ok"][i,j] and consistent[i,j])
            row=dict(tag=tag,family=family,scale=scale,group=code,state=s,key=key,model=m,
                     method=m.rsplit("_",1)[0],seed=m.split("_")[-1] if m!="LU" else 0,valid=int(valid),
                     steps=p["it"][i,j],residual=p["res"][i,j],**{z:v[j] for z,v in vals.items()})
            if not valid:row["failure"]="residual_mismatch" if not consistent[i,j] else "solver_failure"
            for h,q in enumerate(Q):
                den=row["truth_"+q]
                row["rRMSE_"+q]=row["abs_"+q]/den if den else None
                row["near_"+q]=int(den<=FLOOR[h])
                row["pass2_"+q]=int(row["valid"] and den>FLOOR[h] and row["rRMSE_"+q]<=.02)
                row["pass99_"+q]=int(row["valid"] and row["r2_"+q]>=.99)
            out.append(row)
            if key in (HD,H[2]) or code=="E":
                pred[m,key]=([v[j] for v in Y],[v[j] for v in targets],valid)
    return out,pred
def neighbors(x):
    n=len(x["xyz_m"]);i,j=x["connectivity"].T
    A=csr_matrix((np.ones(len(i)),(i,j)),shape=(n,n))
    return (A+A.T+sp.eye(n)).tocsr()
def local(x,ids):
    A=neighbors(x);nodes=np.unique(x["connectivity"][ids]);v=np.zeros(A.shape[0]);v[nodes]=1
    v=A@v;v=A@v;ix=x["free"]//3
    return [np.flatnonzero(v[ix]>0),np.flatnonzero((A@v)[ix]>0)]
def pairs(tag,x,pred):
    delta=[];cache={}
    for (m,key),(pd,td,okd) in pred.items():
        s,tail=key.split("__",1)
        if s=="H":continue
        ph,th,okh=pred[m,"H__"+tail]
        if s not in cache:
            ids=np.flatnonzero(state(x,s)<state(x,"H")*(1-1e-12))
            need(len(ids)==(3 if s.startswith("region") else 1),"candidate edge")
            cache[s]=ids,local(x,ids)
        ids,hop=cache[s];mode=s.split("_")[-1][0]
        for i,q in enumerate(Q):
            truth=td[i]-th[i];estimated=pd[i]-ph[i];den=norm(truth);err=norm(estimated-truth)
            tau=max(TAU[i],.001*norm(th[i]));strong=den>tau
            item=dict(tag=tag,scale=tag.split("_")[2],family=tag.split("_")[1],model=m,key=key,mechanism=mode,
              case=tail.split("__")[-1],members="|".join(x["member_ids"][ids]),role=x["member_role"][ids[0]] if len(ids)==1 else "region",
              d=(1-state(x,s)[ids[0]]/state(x,"H")[ids[0]]),q=q,eligible=int(okh and okd),norm_true=den,tau=tau,
              strong=int(strong),absolute=err,relative=err/den if strong else None,win=int(okh and okd and strong and err<den))
            if q=="u":
                for h,nodes in enumerate(hop,2):
                    b=norm(truth[nodes]);e=norm((estimated-truth)[nodes])
                    item.update({f"count{h}":len(nodes),f"den{h}":b,f"err{h}":e,f"rel{h}":e/b if b>0 else None})
            delta.append(item)
    return delta
def one(tag,x,T,from_dev=None):
    pred={};result=[]
    for s in groups(tag):
        p=unpack(f"predictions/{tag}/{s}.npz") if from_dev is None else from_dev[s]
        scores,tmp=selection(tag,s,x,p,T)
        pred.update(tmp);result.extend(scores)
    return result,pairs(tag,x,pred)
def preflight():
    tag="dev_F1_S1_01";lib=Library("dev");x=lib.inputs(tag)
    saved={s:infer(tag,s,x) for s in groups(tag)}
    for s,a in saved.items():putz("dev/check_"+s+".npz",a)
    data={s:unpack("dev/check_"+s+".npz") for s in saved}
    Y=lib.targets(tag)
    scores,delta=one(tag,x,Y,data)
    need(len(scores)==51*30 and len(delta)==12*30*3,"dev score")
    # One broken shared anchor must disable its six pairs. Fixed-step scores stay valid.
    p=data["H"];i=list(p["models"]).index(pc("eps6",47));j=list(p["keys"]).index(HD)
    p["ok"][i,j]=False;p["res"][i,j]=1.1e-6
    _,test=one(tag,x,Y,data)
    fail=[r for r in test if not r["eligible"]]
    need(len(fail)==18 and not any(r["win"] for r in fail),"failure scoring")
    save("dev/score.json",dict(checked=len(scores),increment=len(delta),failed_anchor_channels=len(fail)))
def certify():
    lockcheck();reg=load("preregistered.json")["registration"]
    need(all(digest(p)==h for p,h in reg["code"].items()),"pre-registered code")
    pred=load("predictions.json");inputs=load("input_hashes.json")
    need(pred["inputs"]==digest("input_hashes.json") and pred["lock"]==digest("lock.json"),"lock")
    for t in L["test"]+L["C"]:
        need(inputs[t]==digest("inputs/"+t+".npz"),"inputs")
        for p,h in pred["tags"][t].items():need(digest(p)==h,"prediction "+p)
        if t in L["E"]:
            for folder in ("probe","directions"):
                cert=load(f"{folder}/{t}/manifest.json")
                need(cert["input"]==inputs[t] and cert["lock"]==pred["lock"],"E input")
                for f,h in cert["files"].items():need(digest(f)==h,"E file "+f)
    return dict(receipt=digest("predictions.json"),probe={t:digest("probe/"+t+"/manifest.json") for t in L["E"]},
                scorer={p:digest(p) for p in ("score.py","direction_score.py","dev/score.json")})
def run():
    if (O/"complete.json").exists():print("reusing final scores");return
    if (O/"scoring.json").exists():
        receipt=load("scoring.json")
        need(receipt["receipt"]==digest("predictions.json") and all(digest(p)==h for p,h in receipt["scorer"].items()),"resume")
    else:
        need(not any("_y.npz" in s for s in (B2/"access.jsonl").read_text().splitlines() if "final_score" in s),"prior formal access")
        save("scoring.json",dict(**certify(),time=datetime.datetime.now().astimezone().isoformat()))
    begin=now()
    for t in L["test"]+L["C"]:
        path="score/"+t+".json"
        if (O/path).exists():continue
        x=unpack("inputs/"+t+".npz")
        raw=subprocess.check_output([sys.executable,"-B",str(O/"bridge.py"),"label",t])
        with np.load(io.BytesIO(raw),allow_pickle=False) as target_file:Y=dict(target_file)
        a,b=one(t,x,Y)
        files={}
        for folder,rs in (("cases",a),("pairs",b)):
            if not rs:continue
            f=folder+"/"+t+".csv";savecsv(f,rs);files[f]=digest(f)
        save(path,dict(files=files,tag=t,n=len(a),delta=len(b),invalid=sum(not r["valid"] for r in a)))
        print(t,round(now()-begin,2),flush=True)
    save("complete.json",dict(seconds=now()-begin,peak=memory(),receipt=digest("scoring.json"),tags={t:digest("score/"+t+".json") for t in L["test"]+L["C"]}))
if __name__=="__main__":
    if sys.argv[1]=="dev":preflight();print(load("dev/score.json"))
    else:run()
