"""Separate development observation preparation and score-only truth join. Never import from a predictor."""
from records05 import *
from gate import *
from loop05 import D,RULE
import sys
def prepare_observations():
    from reference05 import direct
    sys.path.insert(0,str(ROOT.parents[2]))
    from Phase_2.src.p2_schema.load_space import analyze_projection
    t=RULE["tag"];a=nominal_model(t);x=a.x;m=RULE["known_member"]
    mask=Mask(a,layout(a,"sparse"),baseline_visible=True)
    p=ROOT.parent/"02/learning/dev";entry=json.loads((p/"catalog.json").read_bytes())[t]
    need(entry["states"]["G3"]["members"]==[m],"wrong development rod")
    theta=entry["states"]["G3"]["d"]
    Y=p/t/"main_y.npz";need(sha(Y)==entry["labels_sha"],"source")
    truth={"theta":np.asarray(theta),"known":np.asarray(m)}
    with np.load(Y,allow_pickle=False) as y:
        for state,code in (("H","H"),("G3","D")):
            for q in Q:
                truth["A_"+code+"_"+q]=y[state+"__direct_combo__C06_"+q].ravel()
    visible=mask.apply(a,tuple(truth["A_D_"+q]-truth["A_H_"+q] for q in Q))
    B=("point",RULE["B_node"],"Z",RULE["B_N"])
    force,_=a.load(B);free=np.zeros(a.n*3,bool);free[a.f]=True
    proj=analyze_projection(np.column_stack([x[k].ravel() for k in LOADS[:-1]]),free,force,
                            independent_source=True,max_columns=8)
    prior=next(i for i in read(ROOT.parent/"04/review/mapdl/projections.csv") if i["tag"]==t)
    need(proj["decision"]=="novel" and prior["node"]==B[1] and free[np.flatnonzero(force)[0]],"novel load")
    for key in ("eta","eta_raw"):
        need(proj[key]>=.30 and abs(proj[key]-float(prior[key]))<1e-12,"projection")
    write(D/"projection.json",dict(tag=t,node=B[1],newtons=B[3],source="02 independent stream, 04 review/j01",**proj))
    for code,d in [("D",{m:theta}),("H",{})]:
        for q,v in zip(Q,direct(a,"G",d,B)):truth["B_"+code+"_"+q]=v
    # Private injection records are never exported into the observation packet.
    with np.load(p/t/"main_x.npz",allow_pickle=False) as v:
        truth.update(actual_force=v["G3__direct_combo__C06_F"],actual_mass=v["G3__mass"],
            actual_k=v["G3__E"]*v["G3__A"]/v["length_m"],center=x["xyz_m"][x["connectivity"][a.members[m]]].mean(0))
    write(D/"private/truth.npz",truth)
    write(D/"public.npz",dict(model=np.asarray(a.key),mask=np.asarray(mask.key),A_load=np.asarray("C06"),
          A_delta=visible,known=np.asarray(m),phase=np.asarray("increment")))
    write(D/"private/binding.json",dict(truth=sha(D/"private/truth.npz"),packet=sha(D/"public.npz"),time=time.time_ns()))
def sealed_scoring():
    commit=json.loads((D/"commit.json").read_bytes())
    for key,p in (("steps",D/"steps.csv"),("predictions",D/"predictions.npz"),("packet",D/"public.npz"),("design",ROOT/"design.json")):
        need(sha(p)==commit[key],"uncommitted "+key)
    binding=json.loads((D/"private/binding.json").read_bytes())
    need(binding["packet"]==commit["packet"] and binding["time"]<commit["clock"] and
         binding["truth"]==sha(D/"private/truth.npz"),"truth binding")
    t0=time.time_ns();pred=load(D/"predictions.npz");truth=load(D/"private/truth.npz");theta=float(truth["theta"])
    a=nominal_model(RULE["tag"]);mask=Mask(a,layout(a,"sparse"),baseline_visible=True)
    cases=[];summary=[]
    steps=read(D/"steps.csv")
    need([r["method"] for r in steps]==RULE["methods"],"method roster")
    for step in steps:
        m=step["method"];d0=float(step["start"]);d1=float(step["updated"])
        r=dict(**step,true_d=theta,initial_abs=abs(d0-theta),updated_abs=abs(d1-theta),
               right_direction=(d1-d0)*(theta-d0)>0,closer=abs(d1-theta)<abs(d0-theta))
        for label in "AB":
            for k in ("start","updated"):
                rel=[];inc=[];delta=[]
                for j,q in enumerate(Q):
                    y=vec(pred["_".join((m,label,k,q))],len(truth[label+"_D_"+q]))
                    y0=pred["_".join((m,label,"H",q))]
                    t=truth[label+"_D_"+q];h=truth[label+"_H_"+q]
                    err=norm(y-t)/max(norm(t),CONFIG["relative_floor"][j])
                    sig=norm(t-h);tau=max(CONFIG["signal_floor"][j],.001*norm(h))
                    v=y-y0-(t-h);delta.append(v)
                    incerr=norm(v)/sig if sig>tau else None
                    rel.append(err);inc.append(incerr)
                    cases.append(dict(method=m,load=label,stage=k,q=q,den=norm(t),relative=err,signal=sig,tau=tau,
                                      strong=sig>tau,abs_increment_error=norm(v),increment_error=incerr))
                r[label+"_"+k]=np.mean(rel)
                r[label+"_sparse_"+k]=norm(mask.apply(a,delta))
            r[label+"_improved"]=r[label+"_updated"]<r[label+"_start"]
        summary.append(r)
    write(D/"scored/channels.csv",cases);write(D/"scored/summary.csv",summary)
    write(D/"scored/receipt.json",dict(commit=sha(D/"commit.json"),joined_at=t0,rows=len(cases),truth=binding["truth"],
            responses=sha(D/"scored/channels.csv"),outcomes=sha(D/"scored/summary.csv")))
    for r in summary:print(r["method"],*(round(float(r[k]),8) for k in ("updated","true_d","A_start","A_updated","B_start","B_updated")))
if __name__=="__main__":
    {"prepare":prepare_observations,"score":sealed_scoring}[sys.argv[1]]()
