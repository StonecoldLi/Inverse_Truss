"""Read back the locked development jobs, verify each field, and recreate Table 2-2 supplement."""
import json
from supplement import (HERE,JOBS,PLAN,POINTS,EXTRA,LIMITS,register,bind,apdl,records,fe,
                        states02,geometry02,need,B,rng,sys,np,rel,read,sha,dumps,now,save,time,traceback)
from batch02 import table,csvrows,combos,plan

def check_inputs(item,s,r,m,h):
    j=item["job"]
    code=j["variant"]
    if code=="support":
        need(np.array_equal(m["xyz"],h["xyz"]) and (m["K"]!=h["K"]).nnz==0,"support K")
        need(np.array_equal(np.setdiff1d(m["fixed"],h["fixed"]),
             [3*h["node_ids"].index(EXTRA)+2]),"support dof")
        geom=dict(same_as="j01",added_Z=EXTRA)
    else:
        geom,errors=geometry02.inspect(r,s)
        need(not errors,"geometric checks "+repr(errors))
    state=states02.verify_state(m,m,[],0.,"H")
    spectrum=fe.spectrum(m,s,rng(2401,"condition",j["tag"],code,9))
    need(spectrum["passed"] and not spectrum["spectrum_review_required"],"stability")
    return dict(geometry=geom,state=state,stability=spectrum,wind=states02.windcheck(m),
                load_balance=m["load_balance"],nominal=plan.nominal(r)["mech_config_id"])

def gravity(src):
    # Rebuild weight from physical endpoints and sections, with 5+2 kg at each node.
    a,b=src["edges"].T
    length=np.linalg.norm(src["xyz"][a]-src["xyz"][b],axis=1)
    mass=length*src["A"]*7850.
    rod=np.zeros_like(src["xyz"])
    rod[:,2]=np.bincount(np.r_[a,b],weights=np.tile(mass*(-9.81/2),2),minlength=len(rod))
    parts=records.components(src)
    weight=rod.copy()
    for name,kg in (("D.ball_weight",5.),("D.other_nodal_weight",2.)):
        nodal=np.zeros_like(rod)
        nodal[:,2]=-9.81*kg
        need(rel(parts[name],nodal.ravel())<=1e-12,"nodal weight")
        weight+=nodal
    need(rel(parts["D.bare_member_weight"],rod.ravel())<=1e-12,"member weight")
    nonweight=sum(parts[k] for k in ("D.roof_dead_surface_force","Lr.roof_live","W+X.horizontal","W+X.suction"))
    return rod.ravel(),weight.ravel(),nonweight

def check_force(case,m,h,f,actual,tag):
    src=h if case=="fixed_C06" else m
    rods,g,rest=gravity(src)
    point=case=="point_Z"
    if point:
        rest=np.zeros_like(f)
        idx=3*m["node_ids"].index(POINTS[tag])+2
        need(idx in m["free"],"point F at fixed dof")
        rest[idx]=-1000.
        need(np.array_equal(f,rest) and np.array_equal(actual,f),"single point")
    copies=int(not point)
    expected=rest+copies*g
    count=float(np.dot(actual-rest,g)/np.dot(g,g))
    ci=m["fixed"]
    err=rel(actual,expected)
    ferr=rel(actual,f)
    need(max(err,ferr,abs(count-copies),rel(f,expected),rel(actual[ci],f[ci]))<=LIMITS["actual_F"],"force or gravity")
    return dict(weight_rule="none" if point else ("baseline" if case=="fixed_C06" else "current"),
        expected_copies=copies,observed_copies=count,rod_weight_Z_N=copies*rods[2::3].sum(),
        joint_weight_Z_N=copies*(g-rods)[2::3].sum(),total_weight_Z_N=copies*g[2::3].sum(),
        actual_minus_rebuilt_rel=err,actual_F_rel=ferr,actual_F_max_N=np.max(np.abs(actual-f)),
        fixed_F_rel=rel(actual[ci],f[ci]),fixed_F_norm_N=np.linalg.norm(actual[ci]),
        actual_F_Z_N=actual[2::3].sum(),wrong_plus_one_copy_rel=rel(expected+g,actual),
        wrong_without_weight_rel=rel(rest,actual) if copies else None,
        vs_baseline_C06_rel=rel(actual,sum(records.components(h).values())) if not point else None)

def direct(m,src,key,f,y):
    loads={b:src["forces"][b] for b in B}
    coeff=combos()["C06"]
    combo_F=np.column_stack(list(loads.values()))@coeff
    err=rel(combo_F,f)
    combo=records.combine(fe.solve(m,loads),coeff)
    rows=records.compare(m,combo,y,"FE_superposition",key,LIMITS["direct_vs_reconstructed"])
    return dict(F=err,**{q["channel"]:q["rel"] for q in rows})

def channels(m,case,y,z):
    rows=records.compare(m,y,z,"cross",case,LIMITS["cross_L2"])
    rows+=records.compare(m,y,dict(N=z["native_N"]),"cross_native",case,LIMITS["cross_L2"],channels=("N",))
    for row in rows:
        q=row["channel"]
        field="native_N" if row["check"]=="cross_native" else q
        a,b=records.subset(m,y[q],q),records.subset(m,z[field],q)
        peak=np.max(abs(b))
        near=abs(b)<.001*peak if peak else np.ones(len(b),bool)
        delta=abs(a-b)[near]
        row.update(field=field,units="m" if q=="u" else "N",components=len(b),
                   near_threshold=.001*peak,near_count=len(delta),
                   near_abs_max=float(delta.max()) if len(delta) else None,
                   near_abs_l2=float(np.linalg.norm(delta)) if len(delta) else None)
    return rows

def summarize(rows,jobs,channel_rows,ph,forces,projections,superpos):
    need(len(rows)==11 and len(channel_rows)==44 and len(jobs)==6 and len(ph)==22
         and len(superpos)==8 and len(projections)==3,"row counts")
    need(len({(r["run"],r["case"]) for r in rows})==11 and
         len({(r["run"],r["case"],r["field"]) for r in channel_rows})==44,"key counts")
    prior=csvrows(HERE.parents[1]/"tables/2-2.csv")
    covered={r["family"]+"_"+r["scale"] for r in prior if int(r["APDL_FE_unique"])}
    prev={r[k] for r in prior for k in ("MAPDL02","MAPDL04") if r[k]}
    tags={r["tag"] for r in rows if r["passed"] and r["variant"]=="H" and r["case"]=="C06"}
    cells={"_".join(t.split("_")[1:3]) for t in tags}
    need(len(prior)==15 and len(prev)==len(covered)==12 and not (covered & cells),"scope overlap")
    channels={}
    for q in ("u","N","R","native_N"):
        items=[r for r in channel_rows if r["field"]==q]
        near=[r for r in items if r["near_count"]]
        channels[q]=dict(total=len(items),passed=sum(x["passed"] for x in items),max_rel=max(x["rel"] for x in items),
                         units=items[0]["units"],max_abs=max(x["max_abs"] for x in items),
                         near_count=sum(x["near_count"] for x in items),
                         max_near_abs=max((x["near_abs_max"] for x in near),default=None))
    return dict(plan_sha256=sha(PLAN),original_2_2_sha256=sha(HERE.parents[1]/"tables/2-2.csv"),
        prior_static_cells=len(covered),combined_static_cells=len(covered|cells),
        combined_unique_dev_parents=len(tags|prev),development_parents=sorted(tags),
        jobs=len(jobs),steps=len(rows),failed_steps=sum(not r["passed"] for r in rows),
        warnings=sum(x["warnings"] for x in jobs),errors=sum(x["errors"] for x in jobs),
        process_s=sum(x["process_s"] for x in jobs),license_s=sum(x["license_s"] for x in jobs),
        max_peak_tree_MiB=max(x["peak_tree_MiB"] for x in jobs),
        min_eta=min(p["eta"] for p in projections),min_eta_raw=min(p["eta_raw"] for p in projections),
        max_actual_F_rel=max(x["actual_F_rel"] for x in forces),max_actual_F_abs_N=max(x["actual_F_max_N"] for x in forces),
        max_weight_count_abs=max(abs(x["observed_copies"]-x["expected_copies"]) for x in forces),
        max_FE_superposition=max(x[k] for x in superpos for k in ("F","u","N","R")),
        max_physics={source:max(x["maximum"] for x in ph if x["source"]==source) for source in ("Python","MAPDL")},
        channels=channels)

def audit(mode):
    need(mode in ("build","verify"),"mode")
    build=mode=="build"
    seal=HERE/"evidence.json"
    def manifest():
        roots=[JOBS,HERE/"details"]
        evidence=[f for d in roots for f in d.rglob("*") if f.is_file()]
        evidence+=[HERE/k for k in ("plan.json","supplement.py","audit.py","summary.json")]
        evidence+=list(HERE.glob("*.csv"))
        return {p.relative_to(HERE).as_posix():sha(p) for p in sorted(evidence)}
    if build:
        need(not seal.exists(),"completed supplement is read only")
    else:
        need(manifest()==read(seal)["sha256"],"evidence drift")
    def export(name,obj):
        path=HERE/name
        if name.endswith(".csv"):
            if build:table(path,obj)
            else:
                stored=csvrows(path)
                need(len(obj)==len(stored),"table length")
                for a,b in zip(obj,stored):
                    need(all((str(v) if v is not None else "")==b[k] for k,v in a.items()),"table drift "+name)
        elif name.endswith(".npz"):
            if build:np.savez_compressed(path,**obj)
            else:
                with np.load(path,allow_pickle=False) as stored:
                    need(stored.files==list(obj) and all(np.array_equal(v,stored[k]) for k,v in obj.items()),"array drift")
        elif build:save(path,obj)
        else:need(dumps(obj)==dumps(read(path)),"replay drift "+name)
    rows,jobs,allch,phys,forces,projections,superpos=[],[],[],[],[],[],[]
    for info,s,r,m,h,F,payload in register("audit"):
        j=info["job"]
        folder=JOBS/j["run"]
        prefix="details/"+j["run"]
        launch=read(folder/"launch.json")
        need(launch["job"]==j and launch["exit_code"]==0 and launch["deck_sha256"]==info["deck_sha256"],"receipt")
        with bind(m,F,payload):
            out,receipt=apdl.read_job(folder,m,F,{},0,j["slot"])
        checks=check_inputs(info,s,r,m,h)
        spec=checks["stability"]
        export(prefix+".json",dict(input_checks=checks,receipt=receipt))
        jobs.append(dict(**j,steps=len(F),nodes=info["nodes"],bars=info["bars"],
            fixed=len(m["fixed"]),free=len(m["free"]),lambda_min_N_m=spec["lambda_min_n_per_m"],
            kappa=spec["kappa"],max_spectrum_residual=spec["max_eigen_residual"],
            process_s=launch["seconds"],peak_tree_MiB=launch["peak_tree_MiB"],
            license_s=receipt["license_wait_s"],warnings=receipt["warnings"],errors=receipt["errors"],
            deck_sha=sha(folder/"input.dat"),log_sha=sha(folder/"solve.out")))
        p=info["point_Z"]
        if p:
            projections.append(dict(tag=j["tag"],node=p["node_id"],axis=p["axis"],value_N=p["value_N"],
                template_count=p["template_count"],free_rows=p["free_rows"],rank=p["free"]["rank"],
                rank_raw=p["raw"]["rank"],eta=p["eta"],eta_raw=p["eta_raw"],decision=p["decision"]))
        fields={k:m[k] for k in ("node_ids","member_ids","xyz","edges","fixed","free","E","A","rho","L")}
        fields.update({"part__"+k:v for k,v in records.components(m).items()})
        fields.update({"basis__"+k:m["forces"][k] for k in B})
        Y=fe.solve(m,F)
        for i,(case,f) in enumerate(F.items(),1):
            key=dict(tag=j["tag"],run=j["run"],variant=j["variant"],step=i,case=case)
            y,z=Y[case],out[case]
            force=check_force(case,m,h,f,z["F"],j["tag"])
            forces.append(dict(**key,**force))
            fields[case+"__F"]=f
            for label,sol in (("Python",y),("MAPDL",z)):
                fields.update({case+"__"+label+"__"+q:v for q,v in sol.items()})
                check=fe.check(m,f if label=="Python" else z["F"],sol)
                del check["symmetry"]
                phys.append(dict(**key,source=label,**check))
            super_ok=True
            if case!="point_Z":
                delta=direct(m,h if case=="fixed_C06" else m,case,f,y)
                super_ok=max(delta.values())<=LIMITS["direct_vs_reconstructed"]
                superpos.append(dict(**key,**delta,passed=super_ok))
            ch=channels(m,case,y,z)
            allch.extend(dict(**key,**q) for q in ch)
            rows.append(dict(**key,bars=info["bars"],nodes=info["nodes"],free=len(m["free"]),fixed=len(m["fixed"]),
                point_Z=p["node_id"] if case=="point_Z" else None,extra_Z=info["extra_Z_node"],
                f_ratio=info["f_ratio"],weight_rule=force["weight_rule"],F_rel=force["actual_F_rel"],
                **{q["field"]+"_rel":q["rel"] for q in ch},
                passed=super_ok and all(q["passed"] for q in ch+phys[-2:])))
        export(prefix+".npz",fields)
        print("read",j["run"],len(F),flush=True)
    result=summarize(rows,jobs,allch,phys,forces,projections,superpos)
    for name,obj in (("2-2-supplement",rows),("jobs",jobs),("channels",allch),("physics",phys),
                     ("forces",forces),("projections",projections),("superposition",superpos)):
        export(name+".csv",obj)
    export("summary.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    need(not result["failed_steps"],"case failed")
    if build:save(seal,dict(timestamp=now(),sha256=manifest()))

if __name__=="__main__":
    try:audit(sys.argv[1] if len(sys.argv)>1 else "verify")
    except Exception:
        if sys.argv[1:]==["build"]:
            save(HERE/"failures"/("audit_"+str(time.time_ns())+".json"),dict(timestamp=now(),traceback=traceback.format_exc()))
        raise
