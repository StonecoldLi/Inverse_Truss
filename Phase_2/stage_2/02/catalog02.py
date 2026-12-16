"""Summaries and exportable catalogs from locked production metadata. Never decrypts labels."""
from batch02 import *
from audit02 import match
from design02 import QUOTA,FAMILIES
from vault02 import pack
import platform, scipy

def grouped(rows,key):
    a=defaultdict(list)
    for r in rows:a[r[key]].append(r)
    return a

def main():
    v=models()
    data=read("roster.json")
    parents=csvrows("parents.csv")
    ledger=csvrows("rejection_ledger.csv")
    admitted=[r for r in ledger if r["accepted"]=="True" and r["role"]!="reserve"]
    need(len(admitted)==len(parents)==200,"roster")
    quota=[]
    for role in ("train","dev","test","reserve"):
        for family,counts in zip(FAMILIES,QUOTA[role]):
            for i,n in enumerate(counts,1):
                s=f"S{i}"
                rows=[r for r in ledger if (r["role"],r["family"],r["scale"])==(role,family,s)]
                filled=[r for r in rows if r["accepted"]=="True"]
                need(len(filled)==n and all(int(r["attempt"])<=20 for r in rows),"quota")
                quota.append(dict(role=role,family=family,scale=s,target=n,accepted=n,attempts=len(rows),
                      rejected=len(rows)-n,min_bars=min((int(r["bars"]) for r in filled),default=None),
                      max_bars=max((int(r["bars"]) for r in filled),default=None)))
    table("quota.csv",quota)
    table("rejections_by_reason.csv",[dict(reason=k,count=n) for k,n in Counter(r["primary_reason"] for r in ledger).items()])
    compact=read("geometry_summary.json")
    need(all(sha(k)==a for k,a in compact["source_sha"].items()),"source_change")
    pass_rows=csvrows("replay.csv")
    need({r["tag"] for r in pass_rows}==set(v) and len(pass_rows)==len(v),"QC_roster")
    need(all(sha("audit/"+r["tag"]+".json.gz")==r["sha256"] for r in pass_rows),"QC_drift")
    labels=[]; states=[]; health=[]; files=[]; novel=[]; controls=[]; components=[]; baseline=[]; wind=[]; costs=[]
    training=defaultdict(dict)
    pairs=[]
    spectral={r["seat_id"]:r for r in admitted}
    for tag,p in v.items():
        rec=read(f"audit/{tag}.json.gz")
        sm=match(p,rec)
        role=p["seat"]["role"]
        base=dict(tag=tag,role=role,family=p["seat"]["family"],scale=p["seat"]["scale"])
        ident=dict(**base,project_id=p["project_id"],parent=p["parent"])
        for state in rec["states"]:
            code=state["state"]
            spec=rec["variants"][code]["spectrum"] if code in rec["variants"] else spectral[tag]
            # Positive member contributions imply (1-d) K_H <= K_eff <= K_H.
            # These are bounds for damaged states, never fitted eigenvalues.
            lo=float(spec["lambda_min_n_per_m"])*state["min_stiffness_fraction"]
            hi=float(spec["lambda_max_n_per_m"])
            need(lo>1.e-10*hi and hi/lo<=1.e8,"condition_bound")
            states.append(dict(ident,**state,stiffness_min_bound=lo,stiffness_max_bound=hi,
                condition_bound=hi/lo,stiffness_basis="healthy_fraction" if state["members"] else "eigenpair"))
        ref={r["case"]:r for r in rec["responses"] if r["state"]=="H" and r["case_type"] in ("basis","direct_combo")}
        for x in rec["responses"]:
            s=sm[x["state"]]
            name=s["group"]
            if x["scope"] in ("table_C","table_D"):name=x["scope"]
            path=x["scope"]
            if s["members"]:
                anchor=ref[x["case"]]
                pairs.append(dict(base,parent=p["parent"],mechanism=s["mode"],damage=s["members"],d=s["d"],
                    cohort=name,case=x["case"],alpha=x["alpha"],healthy=anchor["slot"],damaged=x["slot"],
                    healthy_state=anchor["state_id"],damaged_state=s["state_id"],F_delta_N=x["delta_F_N"] if "delta_F_N" in x else None,
                    scope=x["scope"],healthy_labels=rec["files"]["main_y"]["path"],damaged_labels=rec["files"][path+"_y"]["path"]))
            labels.append(dict(ident,geometry_id=s["geometry_id"],mech_config_id=s["mech_config_id"],group=name,
                  input=rec["files"][path+"_x"]["path"],label=rec["files"][path+"_y"]["path"],**{
                      k:x[k] for k in ("state","state_id","case_type","case","solver","source","alpha","slot","force_sha256",
                      "node_order_sha256","fixed_m","free_balance","reaction","axial","force","moment","maximum","passed",
                      "symmetry_count","symmetry_rel","delta_F_rel") if k in x}))
        for key,info in rec["files"].items():
            files.append(dict(base,kind=key,**info))
        if role in ("train","dev"):
            tags={s["state"]:{k:s[k] for k in ("mode","members","d","state_id")} for s in rec["states"] if s["scope"]=="main"}
            subset=[r for r in rec["responses"] if r["scope"]=="main"]
            allowed={r["slot"]:{k:r[k] for k in ("state_id","case_type","case","source","alpha","force_sha256")} for r in subset}
            need(len(allowed)==51 and len(tags)==7,"learning_scope")
            training[role][tag]=dict(ident,geometry_id=p["geometry_id"],config=rec["config"],states=tags,
                 slots=allowed,rank=data["train_order"].index(tag)+1 if role=="train" else None,
                 inputs_sha=rec["files"]["main_x"]["sha256"],labels_sha=rec["files"]["main_y"]["sha256"])
        if "projection" in rec:
            a=rec["projection"]
            novel.append(dict(base,**{k:a[k] for k in ("source_key","table","node_id","axis","value_N","eta","eta_raw",
                 "independent_source","candidate_norm_free_N","decision")},rank=a["free"]["rank"]))
        controls.extend(base|r for r in rec["mechanism"])
        baseline.extend(base|r for r in rec["controls"])
        components.extend(base|r for r in rec["load_balance"])
        wind.extend(base|r for r in rec["wind"])
        health.append(dict(base,**rec["uniqueness"],rank_full=rec["physical"]["full_rank"]["rank"],
            rank_free=rec["physical"]["free_rank"]["rank"],pure_support=rec["pure_support_pass"],C06_F=rec["direct_F_rel"]))
        costs.append(dict(base,**rec["cost"],bytes=rec["disk_bytes"]))
    for role,tags in training.items():
        save("learning/"+role+"/catalog.json",tags)
        save("learning/"+role+"/small.json",{t:r for t,r in tags.items() if r["scale"] in ("S1","S2")})
        if role=="train":
            for n in (25,50,100):
                save(f"learning/train/n{n}.json",{t:r for t,r in tags.items() if r["rank"]<=n})
    save("learning/combinations.json",combos())
    need(len(states)==len({s["state_id"] for s in states})==2081 and len(labels)==11602,"state_totals")
    keys=("project_id","parent","geometry_id","mech_config_id","state_id","case_type","case","solver","source")
    need(len(set(tuple(r[k] for k in keys) for r in labels))==len(labels),"key_collision")
    for name,rows in (("states",states),("responses",labels),("archives",files),("new_loads",novel),
            ("mechanism",controls),("C06",baseline),("components",components),("wind",wind),("load_checks",health),
            ("production_cost",costs)):
        table(name+".csv",rows)
    rows=[]
    for role,tasks in grouped(labels,"role").items():
        for group,items in grouped(tasks,"group").items():
            for mode,block in grouped(items,"case_type").items():
                rows.append(dict(role=role,group=group,case_type=mode,parents=len({r["parent"] for r in block}),
                    states=len({r["state_id"] for r in block}),outputs=len(block),passed=sum(r["passed"] for r in block)))
    table("counts.csv",rows)
    table("pairs.csv",pairs)
    need(len(pairs)==3720 and len({(r["parent"],r["damaged"]) for r in pairs})==3720,"pair_coverage")
    need(all(row["passed"] for row in labels+baseline+controls+components) and
         all(row["pure_support"] and not row["full_near"] and not row["free_near"] for row in health),"physical_or_load")
    need(len(novel)==49 and all(x["decision"]=="novel" for x in novel),"new_loads")
    need(len(controls)==5400 and len(baseline)==1200 and len(components)==3000 and len(wind)==800,"controls")
    need(all(r["passed"]=="True" for r in csvrows("controls.csv")+csvrows("key_rejections.csv")),"negative")
    for t,n in (("train",130),("dev",30),("test",40)):
        counts=Counter(r["group"] for r in labels if r["role"]==t)
        need(counts["healthy"]==n*39 and counts["single"]==n*12 and counts["A_control"]==n*6,"paired")
    stats=dict(accepted=len(parents),reserve=30,attempts=len(ledger),rejected=sum(r["accepted"]=="False" for r in ledger),
         splits=Counter(r["role"] for r in parents),cross_role=csvrows("template_overlap.csv"),
         range_bars=[fn(int(r["bars"]) for r in admitted) for fn in (min,max)],
         min_geometry={k:min(float(r[k]) for r in admitted) for k in ("min_angle_deg","min_vertical_m","min_normal_m","min_clearance_margin_m")},
         max_spectral={k:max(float(r[k]) for r in admitted) for k in ("max_eigen_residual","kappa")},
         states=len(states),responses=len(labels),direct=sum(r["source"]=="direct" for r in labels),
         response_counts={k:Counter(r["group"] for r in block) for k,block in grouped(labels,"role").items()},
         archive_bytes=sum(r["bytes"] for r in files),protected_files=sum(r["protected"] for r in files),
         symmetry_applicable=sum(r["symmetry_rel"] is not None for r in labels),
         max_physics={k:max(r[k] for r in labels if r[k] is not None) for k in ("maximum","fixed_m","free_balance","reaction","axial","force","moment","symmetry_rel")},
         max_replay=read("replay.json")["max_replay"],max_mechanism={k:max(r["rel"] for r in block) for k,block in grouped(controls,"check").items()},
         max_state={k:max(r[k] for r in states) for k in ("mass_rel","weight_rel","K_sym","K_BDB_rel")},
         max_load=max(max(r["nodal_rel"],r["resultant_rel"],r["moment_rel"]) for r in components),
         max_wind=max(max(r["nodal"],r["resultant"],r["moment"]) for r in wind),
         C06_F=max(r["C06_F"] for r in health),
         C06={z:{q:max(r["rel"] for r in block if r["channel"]==q) for q in Q} for z,block in grouped(baseline,"check").items()},
         min_load_distance={k:min(r[k] for r in health) for k in ("full_min","free_min")},
         rank_free=Counter(r["rank_free"] for r in health),new_load_min={k:min(r[k] for r in novel) for k in ("eta","eta_raw")},
         cost=dict(production_cpu_s=sum(a["cpu_s"] for a in costs),production_peak_worker_MiB=max(r["process_peak_MiB"] for r in costs)),
         apdl=read("apdl/summary.json"))
    save("summary.json",stats)
    save("environment.json",dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,
         processes=dict(admit=5,production=4,audit=4,mapdl=1),logical_cpus=psutil.cpu_count(),blas_threads=1,
         units=dict(length="m",area="m2",force="N",mass="kg",stress="Pa",gravity="m/s2",frequency="Hz"),
         solver=read("apdl/plan.json")["executable"]))
    print(stats["states"],stats["responses"],stats["max_physics"],stats["new_load_min"])
if __name__=="__main__":main()
