"""Inference worker. Only nominal geometry, public sparse A increments and fixed development checkpoints."""
from records05 import *
from gate import *
import sys
D=OUT/"loop"
RULE=CONFIG["loop"]
def allowed_view(packet):
    # Explicit allowlist. No iteration over the payload of the scoring store.
    return {k:packet[k] for k in ("model","mask","A_delta","A_load","known","phase")}
def step(a,packet,method):
    need(set(packet)=={"model","mask","A_delta","A_load","known","phase"},"unexpected data")
    member=RULE["known_member"];m=a.members[member];A=RULE["A"];mode=RULE["mechanism"]
    mask=Mask(a,layout(a,"sparse"),baseline_visible=True)
    for key,value in (("model",a.key),("mask",mask.key),("A_load",A),("known",member),("phase","increment")):
        need(str(packet[key])==value,"mismatched "+key)
    obs=vec(packet["A_delta"],len(mask.rows))
    d0=RULE["initial"]
    h=forward(a,"H",{},A,method);p=forward(a,mode,{member:d0},A,method)
    y=observe(p,mask,baseline=h);r=y-obs;col=jvp(p,{member:1},mask)
    gradient=vjp(p,r,mask)
    # Known-position scalar update. No held-out load is passed into this function.
    size=norm(col);g=gradient[m]
    change=0. if size<1.e-12 else float(np.clip(-g/size**2,-RULE["max_change"],RULE["max_change"]))
    new=float(np.clip(d0+change,*RULE["bounds"]))
    data=dict(method=method,start=d0,updated=new,change=new-d0,initial_misfit=norm(r),grad=g,
              J_norm=size,dual_gap=abs(g-r@col)/max(1.,abs(g),abs(r@col)),
              decision="weak_reject" if size<1.e-12 else "one_step")
    return data,dict(y=y,gradient=gradient,column=col,mask=np.asarray(mask.key))
def infer():
    # Accidental-read guard, not a security boundary against privileged local users.
    pub=D/"public.npz"
    allowed={pub,ROOT/"design.json",ROOT/"arms.py",ROOT/"nominal/manifest.json",
             ROOT/"nominal"/(RULE["tag"]+".npz"),ROOT.parent/"03/plan.json"}
    for arm in ("0a","0b","1a","1b"):
        allowed.update(ROOT.parent/"03/runs"/(arm+"P_130_11")/name for name in ("done.json","weights.npz"))
    generated={D/name for name in ("steps.csv","predictions.npz","commit.json")}
    allowed.update(p.with_suffix(p.suffix+".tmp") for p in generated)
    project=ROOT.parents[2]
    def guard(event,args):
        if event!="open" or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.path.abspath(os.fsdecode(args[0]))).resolve()
        if p.is_relative_to(project) and p not in allowed:raise PermissionError("outside inference view "+str(p))
    sys.addaudithook(guard)
    denied=[]
    for p in (D/"private/truth.npz",D/"scored/summary.csv",OUT/"static/anchors.csv",OUT/"controls/summary.json",
              D/"steps.csv",D/"predictions.npz",ROOT.parent/"02/access.jsonl",ROOT.parent/"04/lock.json"):
        try:
            with p.open("rb"):raise AssertionError("unexpected access")
        except PermissionError:denied.append(p.relative_to(project).as_posix())
    st=time.perf_counter()
    a=nominal_model(RULE["tag"])
    packet=load(pub);pred={};decisions=[]
    for method in RULE["methods"]:
        record,cache=step(a,packet,method)
        decisions.append(record);pred.update({method+"_"+k:v for k,v in cache.items()})
    write(D/"steps.csv",decisions)
    allowed.add(D/"steps.csv")
    # Issue the B queries only after all updates are irreversible within this worker.
    steps=sha(D/"steps.csv")
    loads={"A":RULE["A"],"B":("point",RULE["B_node"],"Z",RULE["B_N"])}
    for rec in decisions:
        method=rec["method"]
        for label,b in loads.items():
            for k in ("start","updated","H"):
                s=forward(a,"H" if k=="H" else RULE["mechanism"],{} if k=="H" else {RULE["known_member"]:rec[k]},b,method)
                for q,y in zip(Q,s.y):pred["_".join((method,label,k,q))]=y
    write(D/"predictions.npz",pred)
    allowed.add(D/"predictions.npz")
    write(D/"commit.json",dict(design=sha(ROOT/"design.json"),packet=sha(pub),steps=steps,
        predictions=sha(D/"predictions.npz"),clock=time.time_ns(),methods=RULE["methods"],denied=denied,seconds=time.perf_counter()-st))
if __name__=="__main__":infer()
