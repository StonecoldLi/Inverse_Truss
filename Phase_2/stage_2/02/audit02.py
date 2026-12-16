"""Production QC only. Check identities, contents and laws from the stored SI arrays before sealing."""
from states02 import *
from vault02 import inspect_arrays
from produce02 import state_key, nominal_arrays
from design02 import draws,roster,QUOTA,FAMILIES
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

@lru_cache(maxsize=1)
def load_coefficients():
    """D multiplier from the declared load definitions, independent of the response rows."""
    d = B.index("D")
    definitions = {("basis", name): int(name == "D") for name in B}
    definitions.update({("reconstructed_combo", k): float(c[d]) for k,c in combos().items()})
    definitions["direct_combo","C06"] = definitions["probe","fixed_C06"] = 1
    definitions["ood_direct","point_Z"] = 0
    return definitions

def expected(v):
    # Independent count/key plan, including two representations of C06.
    entries=[("main","H","basis",b) for b in B]+[("main","H","direct_combo","C06")]
    entries.extend(("main","H","reconstructed_combo",f"C{j:02d}") for j in range(1,31))
    areas={("main","H"):("H",[],0.)}
    for j,b in enumerate(v["single"],1):
        for mode in "MAG":
            scope="control" if mode=="A" else "main"
            label=mode+str(j)
            areas[scope,label]=(mode,[b["member_id"]],b["d"])
            entries.extend([(scope,label,"direct_combo","C06"),(scope,label,"basis","W+X")])
    if v["region"]:
        for m in "MG":
            s="region_"+m
            areas["region",s]=(m,v["region"],.25)
            entries.extend([("region",s,"direct_combo","C06"),("region",s,"basis","W+X")])
    if v["conditional"] or v["table_D"]:
        entries.append(("table_C" if v["conditional"] else "table_D","H","ood_direct","point_Z"))
    if v["conditional"]:
        for code in (["support"] if v["seat"]["family"]=="F1" else ["support","rise095","rise105"]):
            areas["table_C",code]=("H",[],0.)
            entries.append(("table_C",code,"direct_combo","C06"))
            if code!="support":entries.append(("table_C",code,"probe","fixed_C06"))
    return areas,entries

def match(v,a):
    areas,plan_rows=expected(v)
    coefficients=load_coefficients()
    states={s["state"]:s for s in a["states"]}
    need(len(states)==len(a["states"])==len(areas) and set(areas)=={(s["scope"],k) for k,s in states.items()},"state_keys")
    for (scope,code),(mode,ids,d) in areas.items():
        s=states[code]
        need((mode,ids,d)==(s["mode"],s["members"],s["d"]) and
             s["state_id"]==state_key(s["mech_config_id"],ids,d,mode),"state_contents")
        if scope!="table_C":
            need(s["geometry_id"]==v["geometry_id"] and s["mech_config_id"]==a["config"],"nominal_key")
    got=[]
    for row in a["responses"]:
        s=states[row["state"]]
        order=tuple(row[k] for k in ("scope","state","case_type","case"))
        got.append(order)
        need(row["slot"]=="__".join(order[1:]) and row["state_id"]==s["state_id"] and row["passed"]
             and row["solver"]=="Python_FP64" and row["source"]==("superposition" if order[2]=="reconstructed_combo" else "direct"),
             "response_binding")
        alpha=row.get("alpha")
        need(type(alpha) in (int,float) and alpha==coefficients.get(order[2:]),
             "response_alpha:"+row["slot"])
    need(len(got)==len(set(got))==len(plan_rows) and set(got)==set(plan_rows),"response_keys")
    return states

def verify_archive(args):
    tag,v,roster=args
    a=read(f"audit/{tag}.json.gz")
    r=geom(tag)
    need(a["tag"]==tag and a["role"]==v["seat"]["role"] and
         a["config"]==plan.nominal(r)["mech_config_id"] and sha(f"geometries/{tag}.json.gz")==v["sha256"],"archive_parent")
    for k,x in draws(v["seat"],r,roster).items():need(v[k]==x,"draw:"+k)
    states=match(v,a)
    files=a["files"]
    need(set(files)=={r["scope"]+k for r in a["responses"] for k in ("_x","_y")},"files")
    arrays={}
    for key,entry in files.items():
        sealed=(a["role"]=="test" or not key.startswith("main_"))
        root=("sealed" if sealed else "learning")+"/"+a["role"]+"/"+tag+"/"
        need(entry["protected"]==sealed and entry["path"]==root+key+".npz"+(".dpapi" if sealed else ""),"label_path")
        arrays[key]=inspect_arrays(entry,"production_QC")
    h=fe.build(r,v["seat"],independent=True)
    base=arrays["main_x"]
    for k,b in nominal_arrays(h).items():need(np.array_equal(base[k],b),"nominal:"+k)
    for b,parts in h["parts"].items():
        for k,f in parts.items():need(rel(base["part__"+b+"__"+k].ravel(),f)<1e-10,"part_mismatch")
    F0=base["H__direct_combo__C06_F"].ravel()
    A_base=np.column_stack([base["H__basis__"+b+"_F"].ravel() for b in B])
    coeff=combos()
    for code,s in states.items():
        x=arrays[s["scope"]+"_x"]
        if code in ("support","rise095","rise105"):
            variant=a["variants"][code]
            need(s["geometry_id"]==variant["geometry_id"] and s["mech_config_id"]==variant["config"]
                 and variant["spectrum"]["passed"],"variant_record")
            if code=="support":
                vr,vm=support_variant(h,r,v["seat"],v["support_node"])
            else:
                from geometry02 import generate
                spec=dict(v["seat"],f_ratio=v["seat"]["f_ratio"]*(.95 if code=="rise095" else 1.05))
                vr=generate(spec)
                vm=fe.build(vr,spec,independent=True)
            need(plan.nominal(vr)["mech_config_id"]==s["mech_config_id"],"variant_config")
            for k,b in nominal_arrays(vm).items():need(np.array_equal(x[code+"__"+k],b),"variant:"+k)
        else:vm=h
        if s["members"]:vm=state_model(h,s["members"],s["d"],s["mode"])
        for key in ("A","E","mass","Aweight"):
            need(np.array_equal(x[code+"__"+key],vm[key]),"section:"+key)
        for row in a["responses"]:
            if row["state"]!=code:continue
            slot=row["slot"]
            f=arrays[row["scope"]+"_x"][slot+"_F"].ravel()
            case=row["case"]
            if row["case_type"]=="reconstructed_combo":ref=A_base@coeff[case]
            elif case=="point_Z":
                ref=np.zeros(len(f));ref[3*int(v["independent_node"])-1]=-1000.
            elif case=="fixed_C06":ref=F0
            elif case=="C06":ref=sum(records.components(vm).values())
            else:ref=vm["forces"][case]
            need(rel(f,ref)<1e-10 and all(row[k]==value for k,value in fp(vm,f).items()),"actual_force:"+slot)
            y=arrays[row["scope"]+"_y"]
            u=np.zeros_like(f); R=np.zeros_like(f)
            u[vm["free"]]=y[slot+"_u"]
            R[vm["fixed"]]=y[slot+"_R"]
            sol=dict(u=u,N=y[slot+"_N"],R=R)
            verify=fe.check(vm,f,sol)
            need(verify["passed"] and verify["maximum"]<=1.e-10,"read_back:"+slot)
            row["independent_replay"]=verify["maximum"]
    for key,y in arrays.items():
        if key.endswith("_y"):
            need(set(y)=={r["slot"]+"_"+q for r in a["responses"] if key==r["scope"]+"_y" for q in Q},
                 "surplus_channels")
    return dict(tag=tag,checks=len(a["responses"]),keys=len(states),sha256=sha(f"audit/{tag}.json.gz"),
                max_replay=max(r["independent_replay"] for r in a["responses"]))

ALPHA_FAULTS = {
    "G_wind_as_dead": ("G3__basis__W+X", 1),
    "G_C06_no_dead": ("G3__direct_combo__C06", 0),
    "fractional_dead": ("H__reconstructed_combo__C19", 1),
    "missing_alpha": ("G3__basis__W+X", None),
    "nonfinite_alpha": ("G3__basis__W+X", float("nan")),
    "boolean_alpha": ("G3__direct_combo__C06", True),
}

def negative():
    tag=read("roster.json")["modal"]
    v=models()[tag]
    base=read(f"audit/{tag}.json.gz")
    match(v,base)
    rows=[]
    for code in ["missing","duplicate","wrong_state","wrong_member","wrong_solver","failed","wrong_scope",*ALPHA_FAULTS]:
        a=deepcopy(base)
        r=a["responses"]
        if code=="missing":r.pop()
        if code=="duplicate":r.append(r[0])
        if code=="wrong_state":r[0]["state_id"]=r[-1]["state_id"]
        if code=="wrong_member":a["states"][1]["members"]=["0"]
        if code=="wrong_solver":r[0]["solver"]="other"
        if code=="failed":r[0]["passed"]=False
        if code=="wrong_scope":r[0]["scope"]="table_D"
        if code in ALPHA_FAULTS:
            slot,value=ALPHA_FAULTS[code]
            target,=[item for item in r if item["slot"]==slot]
            if value is None: del target["alpha"]
            else: target["alpha"]=value
        try:match(v,a)
        except ValueError as e:
            if code in ALPHA_FAULTS:
                need(str(e)=="response_alpha:"+slot,"wrong_rejection:"+code)
            rows.append(dict(test=code,reason=str(e),passed=True))
        else:raise AssertionError(code)
    table("key_rejections.csv",rows)
def main():
    v=models()
    need(len(v)==200 and len({r["parent"] for r in v.values()})==200 and
         not {r["parent"] for r in v.values()}&{r["closure"] for r in read("phase3_lock.json").values()},"closure")
    roster_data=read("roster.json")
    need(roster_data==roster(read("seats.json")),"selection")
    negative()
    t=prof()
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=[]
        for row in pool.map(verify_archive,[(k,i,roster_data) for k,i in v.items()]):
            results.append(row)
            if len(results)%40==0:print("QC",len(results),flush=True)
    table("replay.csv",results)
    save("replay.json",dict(**elapsed(t),parent_count=len(results),checks=sum(r["checks"] for r in results),
                            max_replay=max(r["max_replay"] for r in results)))
if __name__=="__main__":main()
