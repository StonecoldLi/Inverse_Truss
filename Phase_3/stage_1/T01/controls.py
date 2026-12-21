"""Paired interventions on the actual projection path and the frozen visible-only function."""
from copy import deepcopy, copy
import numpy as np
from adapter import project, check_label
from probe import Probe, encode, sha, result, require

def altered(value):
    if isinstance(value,np.ndarray):
        # Also changes constant and all-zero arrays, for which a permutation is a no-op.
        return value[::-1].copy()+1.
    if isinstance(value,list):
        return ["removed-rod"]
    if isinstance(value,str):
        return "changed-"+value
    return value+1

def tests(raw, model, ref, mask, obs, p, base, alias, check, source_model):
    # Negative controls at extraction time, before any new channel labels are attached.
    from gate import Mask
    a = source_model
    wrong = Mask(a,list(reversed(mask.rows)),baseline_visible=True)
    reject(lambda:project(raw,model,ref,wrong),"mask registration","extraction_order",check)
    wrong = Mask(a,mask.rows,baseline_visible=False)
    reject(lambda:project(raw,model,ref,wrong),"mask registration","baseline_permission",check)
    wrong = copy(mask)
    wrong.slots = mask.slots[::-1]
    reject(lambda:project(raw,model,ref,wrong),"mask slot","free_rows",check)
    original = encode(obs)
    score, used = base
    expected = result(score,used)
    def same(trial, name, changed):
        pkt = project(trial,model,ref,mask)
        h = encode(pkt)
        out = result(*p.run(pkt))
        check(name, changed and h==original and out==expected,
              sha(h),out["vector_sha256"])

    for field,v in raw.items():
        part = field in ("u0","u1","baseline_u0","baseline_u1")
        label = ("hidden_"+field if part else field)
        for how in ("delete","change"):
            trial = raw.copy()
            if part:
                keep = np.ones(len(v),dtype=bool)
                keep[mask.slots] = False
                w = trial[field] = v.copy()
                w[keep] = np.nan if how=="delete" else altered(v[keep])
                changed = keep.any() and not np.array_equal(w,v)
            elif how=="delete":
                del trial[field]
                changed = field not in trial
            else:
                trial[field] = altered(v)
                changed = not np.array_equal(v,trial[field])
            same(trial, how+"."+label, changed)

    # Positive controls run separately for both current and baseline under BOTH loads.
    for j, row in enumerate(obs["readings"]):
        for q, k in (("current","u"),("baseline","baseline_u")):
            field = k+str(j)
            trial = raw.copy()
            trial[field] = raw[field].copy()
            trial[field][mask.slots[0]] += row["sigma_mm"]/1000.
            pkt = project(trial,model,ref,mask)
            got = result(*p.run(pkt))
            check("visible."+q+"."+row["load"],encode(pkt)!=original and
                  expected["vector_sha256"]!=got["vector_sha256"],sha(encode(pkt)),got["vector_sha256"])
        zero = deepcopy(obs)
        zero["readings"][j]["current"][0] = 0.
        absent = deepcopy(zero)
        absent["readings"][j]["current"][0] = None
        absent["readings"][j]["is_valid"][0] = False
        check("zero_vs_missing."+row["load"], p.run(zero)[1]==used and p.run(absent)[1]==used-1)

    am, ar, amask, ap, take, restore = alias
    remapped = {k:raw[k][take] for k in ("u0","u1","baseline_u0","baseline_u1")}
    rec = project(remapped,am,ar,amask)
    got, count = ap.run(rec)
    diff = np.max(np.abs(got[restore]-score))
    check("renumber.physical_rods",count==used and diff==0. and all(
          a[k]==b[k] for a,b in zip(obs["readings"],rec["readings"]) for k in ("current","baseline")),
          sha(encode(rec)),result(got[restore],count)["vector_sha256"],float(diff))

def reject(call, reason, name, check):
    try:
        call()
    except ValueError as e:
        check("reject."+name, str(e)==reason, detail=str(e))
    else:
        check("reject."+name, False, detail="accepted")

def packet_errors(obs, p, check):
    def swap(nodes):
        return nodes[1:2]+nodes[:1]+nodes[2:]
    for j,row in enumerate(obs["readings"]):
        for name,k,val,why in (
            ("unit","unit","m","unit"),("axis","axis","X","channel"),("channel","q","R","channel"),
            ("node_order","nodes",swap(row["nodes"]),"channel"),
            ("baseline_mask","baseline_valid",[False]+row["baseline_valid"][1:],"missingness"),
            ("missing_mask","current",[None]+row["current"][1:],"missingness"),
            ("load","load",obs["readings"][1-j]["load"],"load"),
            ("sigma","sigma_mm",row["sigma_mm"]*2,"sigma"),
            ("actual_force","actual_F",[[0.,0.,0.]],"reading fields"),
            ("state","state_name","control","reading fields")):
            bad = deepcopy(obs)
            bad["readings"][j][k] = val
            reject(lambda:p.run(bad),why,name+"."+row["load"],check)
    reject(lambda:p.run(dict(obs,truth=1)),"packet fields","truth",check)
    reject(lambda:p.run(dict(obs,model="another")),"packet fields","model_link",check)

def nominal_errors(m,ref,a,x,meta,check):
    # The control keeps a valid partition, or even the same set of physical edges.
    for field in ("support","endpoints","load_N","units","extra"):
        bad = deepcopy(m)
        why = "nominal registration"
        if field=="support":
            bad["fixed"][0],bad["free"][0]=bad["free"][0],bad["fixed"][0]
            bad["fixed"].sort()
            bad["free"].sort()
        elif field=="endpoints":
            edges=bad["connectivity"]
            i=next(j for j,L in enumerate(m["length_m"]) if j>0 and abs(L-m["length_m"][0])<1e-12)
            edges[0],edges[i]=edges[i],edges[0]
        elif field=="load_N":
            bad["load_N"]["C06"][0][2]+=1.
        elif field=="units":
            bad["units"]="mm,N,kg,Pa"
            why="SI / loads"
        else:
            bad["mass_after"]=[]
            why="nominal fields"
        reject(lambda:Probe(bad,ref),why,field,check)
    for state, item in meta["states"].items():
        if state=="H":
            continue
        idx=a.members[item["members"][0]]
        other=next(str(k) for i,k in enumerate(a.x["member_ids"]) if i!=idx and
                   a.x["member_role"][idx]==a.x["member_role"][i])
        for k,v in (("members",[other]),("d",item["d"]*.5)):
            reject(lambda:check_label(a,x,state,dict(item,**{k:v})),
                   "effective "+("E" if state[0]=="M" else "A"),"wrong_"+k+"."+state,check)

# All 16 independent review cases, replayed for M1 on every training parent.
# A rejection counts only at the intended layer and with the intended reason.
def review_cases(a,x,m,ref,raw,obs,p,check):
    from gate import Mask
    from adapter import nominal
    from probe import envelope, validate_physics
    for cid,reason in (("CE01","unit"),("CE02","channel"),("CE03","channel"),
                       ("CE04","missingness"),("CE05","no pairs"),("CE06","reading fields")):
        bad=deepcopy(obs)
        c,w=bad["readings"]
        if cid=="CE01": c["unit"]="m"
        if cid=="CE02": w["axis"]="X"
        if cid=="CE03": c["nodes"]=c["nodes"][::-1]
        if cid=="CE04": c["current"][0]=True
        if cid=="CE05":
            for row in (c,w):
                row["current"]=[None]*len(row["nodes"])
                row["is_valid"]=[False]*len(row["nodes"])
        if cid=="CE06": c["delta_F"]=[0.]
        reject(lambda:p.run(bad),reason,cid,check)
    for cid,axis,unit in (("CE07","Z","m"),("CE08","X","mm")):
        mask=Mask(a,[("u",k,axis,unit) for k in m["sensors"]],baseline_visible=True)
        reject(lambda:project(raw,m,ref,mask),"mask registration",cid,check)
    fixed=m["node_ids"][next(d for d in m["fixed"] if d%3==2)//3]
    reject(lambda:Mask(a,[("u",fixed,"Z","mm")],baseline_visible=True),"support mismatch","CE09",check)
    reject(lambda:nominal(a.tag,dict(x,xyz_m=x["xyz_m"]*1000.)),"length","CE10",check)
    reject(lambda:nominal(a.tag,dict(x,area_m2=x["area_m2"]*1e6)),"tube area","CE11",check)
    ij=x["connectivity"].copy()
    k=int(np.flatnonzero(abs(x["length_m"]-x["length_m"][0])>1.e-3)[0])
    ij[[0,k]]=ij[[k,0]]
    reject(lambda:nominal(a.tag,dict(x,connectivity=ij)),"length","CE12",check)

    def rebind(bad,cid,why,pin=False):
        # Also change the observation reference so a mismatched link cannot hide a defect.
        h=ref if pin else sha(encode(bad))
        pkt=dict(registered=h,nominal=bad,observations=[dict(obs,model=h)])
        reject(lambda:envelope(pkt),why,cid,check)
    rebind(dict(m,xyz_m=(1000.*x["xyz_m"]).tolist()),"CE13","geometric length")
    rebind(dict(m,E_Pa=[-206e9]+m["E_Pa"][1:]),"CE14","E_Pa")
    bad=deepcopy(m)
    fixed,free=bad["fixed"],bad["free"]
    i=next(i for i in fixed if i%3==0)
    j=next(j for j in free if j%3==0)
    fixed[fixed.index(i)],free[free.index(j)]=j,i
    fixed.sort()
    free.sort()
    validate_physics(bad)  # The alternative support is locally admissible.
    rebind(bad,"CE15","unregistered physical model")
    rebind(bad,"CE16","nominal registration",pin=True)
    for field in ("length_m","area_m2","density_kg_m3"):
        rebind(dict(m,**{field:[0.]+m[field][1:]}),"zero_"+field,field)
    rebind(dict(m,E_Pa=m["E_Pa"][:-1]),"short_E","E_Pa")
    rebind(dict(m,ball_mass_kg=[True]+m["ball_mass_kg"][1:]),"bool_mass","ball_mass_kg")
    bad=deepcopy(m)
    bad["load_N"]["W+X"][0][0]+=1.
    rebind(bad,"rebound_force","unregistered physical model")
    rebind(dict(m,sensors=m["sensors"][::-1]),"rebound_layout","unregistered physical model")
    bad=deepcopy(m)
    bad["load_N"]["C06"][0][0]=np.inf
    reject(lambda:validate_physics(bad),"load rows","nonfinite_load",check)
    bad=deepcopy(m)
    bad["other_mass_kg"][0]=np.nan
    reject(lambda:validate_physics(bad),"other_mass_kg","nonfinite_mass",check)

