"""Cross solver audit. Reopen each MAPDL receipt and the corresponding production response."""
from batch02 import *
from mapdl02 import planned, prepare, CROSS, apdl, modal, records
from vault02 import inspect_arrays

def cross(j,v):
    folder=CROSS/j["run"]
    m,F,parts=prepare(j,v)
    meta=read(folder/"result.json")
    report=read(f"audit/{j['tag']}.json.gz")
    code=j["mode"]+("3" if j["mode"]!="H" else "")
    st,=[a for a in report["states"] if a["state"]==code]
    need(st["members"]==([m["member"]] if code!="H" else []) and st["d"]==m["d"],"anchor")
    scope=st["scope"]
    x,y=[inspect_arrays(report["files"][scope+s],"production_QC") for s in ("_x","_y")]
    out,receipt=apdl.read_job(folder,m,F,parts,meta["modes"],j["slot"])
    need(json.loads(dumps(receipt))==read(folder/"audit.json"),"receipt")
    with np.load(folder/"responses.npz",allow_pickle=False) as z:
        for k,a in out.items():
            for q,col in a.items():need(np.array_equal(z[k+"_"+q],col),"cross_output_drift")
    p=dict(run=j["run"],tag=j["tag"],mode=j["mode"],project=v["project_id"],parent=v["parent"],
        geometry=v["geometry_id"],config=st["mech_config_id"],state_id=st["state_id"],solver="MAPDL212",source="direct")
    result=[]
    for k in F:
        kind="basis" if k in B else "direct_combo"
        row,=[r for r in report["responses"] if r["state"]==code and r["case"]==k and r["case_type"]==kind]
        loc=row["slot"]
        load=x[loc+"_F"].ravel()
        need(np.array_equal(load,F[k]) and fp(m,load)["force_sha256"]==row["force_sha256"],"cross_force")
        u=np.zeros(len(load));R=u.copy()
        u[m["free"]]=y[loc+"_u"]
        R[m["fixed"]]=y[loc+"_R"]
        truth=dict(u=u,R=R,N=y[loc+"_N"])
        base=p|dict(case_type=kind,python_slot=loc,python_force_sha=row["force_sha256"],
                    actual_force_sha=fp(m,out[k]["F"])["force_sha256"])
        for r in records.compare(m,truth,out[k],"cross",k,1e-6):
            result.append(base|r)
        native=dict(N=out[k]["native_N"])
        result.extend(base|r for r in records.compare(m,truth,native,"cross_native",k,1e-6,channels=("N",)))
    if j["mode"]=="H":
        c=combos()["C06"]
        rec=records.combine(out,c)
        base=p|dict(case_type="direct_combo")
        result.extend(base|r for r in records.compare(m,rec,out["C06"],"APDL_C06", "C06",1e-12))
        native={k:dict(out[k],N=out[k]["native_N"]) for k in out}
        result.extend(base|r for r in records.compare(m,records.combine(native,c),native["C06"],
                      "native_storage_diagnostic","C06",1e-12,channels=("N",)))
    return result

def mode_checks(jobs):
    segments=[]; modes=[]; shapes=[]
    mass_control=[modal._rod(lumped) for lumped in (False,True)]
    need([r["actual"] for r in mass_control]==["accept","wrong_consistent_mass"],"lump_fixture")
    save("apdl/mass_negative.json",mass_control)
    for j in jobs:
        if not j["modal"]:continue
        folder=CROSS/j["run"]
        info=read(folder/"modal.json")
        check=info["comparison"]
        with np.load(folder/"modal.npz",allow_pickle=False) as r:
            common=dict(job=j["run"],tag=j["tag"],mode=j["mode"])
            item=dict(common,n_modes=len(r["f_Hz"]),n_primary=info["selection"]["n_primary"],
                total_kg=info["total_kg"],mass_full_rel=info["source"]["full_mass"]["full_relative"],
                translated_kg=info["source"]["full_mass"]["translated_kg"],K_rel=info["K_rel"],M_rel=info["M_rel"],
                max_freq_rel=check["max_frequency_error"],MAC_min=min(c["mass_mac"] for c in check["shapes"] if "mass_mac" in c),
                gap_py=check["reference_selection"]["gap_after"],gap_mapdl=check["other_selection"]["gap_after"],
                positive=all(not info[k]["negative_root_ids"] and not info[k]["zero_root_ids"] for k in ("reference","actual")),
                max_residual=max(info[k]["max_residual"] for k in ("reference","actual")),
                max_mass_orthogonality=max(info[k]["mass_orthogonality_error"] for k in ("reference","actual")),
                full_sha=info["source"]["sha256"],passed=info["passed"])
            if j["mode"]=="H":
                baseline={k:r[k] for k in ("Kff","Mff","python_Kff","python_Mff")}
            for key in ("Kff","Mff"):
                dk=r[key]-baseline[key]
                dp=r["python_"+key]-baseline["python_"+key]
                item["delta_"+key]=np.linalg.norm(dk-dp)/np.linalg.norm(baseline["python_"+key])
                need(item["delta_"+key]<=1e-8,"delta_matrix")
            segments.append(item)
            for i,e in enumerate(check["relative_frequency_errors"]):
                modes.append(dict(common,index=i+1,primary=i+1<=item["n_primary"],python_Hz=r["python_f_Hz"][i],
                   APDL_Hz=r["f_Hz"][i],freq_rel=e,python_residual=info["reference"]["residuals"][i],
                   APDL_residual=info["actual"]["residuals"][i]))
            shapes.extend(common|c for c in check["shapes"])
            if j["mode"]=="A":
                area={k:r[k] for k in ("Kff","Mff","phi","f_Hz","python_phi","python_f_Hz")}
            if j["mode"]=="G":
                ag={k:modal._mode_comparison(r["python_Mff"],area[k+"f_Hz"],area[k+"phi"],r[k+"f_Hz"],r[k+"phi"])
                    for k in ("","python_")}
                save("apdl/AG_modes.json",dict(APDL=ag[""],python=ag["python_"]))
                need(all(x["passed"] for x in ag.values()) and
                    max(rel(area[k],r[k]) for k in ("Mff","Kff"))<=1e-8,"AG_modal")
    table("apdl/modal_segments.csv",segments)
    table("apdl/modal_modes.csv",modes)
    table("apdl/modal_clusters.csv",shapes)
    need(len(segments)==4 and all(x["passed"] and x["positive"] for x in segments),"modal_segment")
    return segments,shapes

def main():
    data=models()
    jobs=planned()
    runs=csvrows("apdl/jobs.csv")
    need(len(runs)==len(jobs)==13 and sum(int(i["steps"]) for i in runs)==96 and
         all(i["warnings"]==i["errors"]=="0" for i in runs),"launch_count")
    rows=[]
    for j in jobs:rows.extend(cross(j,data[j["tag"]]))
    groups={key:[r for r in rows if r["check"]==key] for key in
           ("cross","cross_native","APDL_C06","native_storage_diagnostic")}
    table("apdl/channels.csv",groups["cross"])
    table("apdl/native.csv",groups["cross_native"])
    table("apdl/superposition.csv",groups["APDL_C06"]+groups["native_storage_diagnostic"])
    stats={k:dict(count=len(a),passed=sum(v["passed"] for v in a),max_rel=max(v["rel"] for v in a),
             max_rel_by_channel={q:max(v["rel"] for v in a if v["channel"]==q) for q in sorted(set(v["channel"] for v in a))})
             for k,a in groups.items()}
    print(stats,flush=True)
    segments,shapes=mode_checks(jobs)
    missing=sorted({(f,k) for f in ("F1","C1","C2") for k in ("S1","S2","S3","S4","S5")}
        -{(data[j["tag"]]["seat"]["family"],data[j["tag"]]["seat"]["scale"]) for j in jobs})
    summary=dict(static=stats,starts=len(jobs),unique_parents=len(set(j["tag"] for j in jobs)),steps=96,
        untested_cells=missing,launch_s=sum(float(r["process_s"]) for r in runs),
        license_s=sum(float(r["license_wait_s"]) for r in runs),peak_MiB=max(float(r["peak_tree_MiB"]) for r in runs),
        modal_segments=len(segments),mode_count=sum(r["n_modes"] for r in segments),
        multiple_clusters=sum(r["first"]!=r["last"] for r in shapes),
        MAC_min=min(r["MAC_min"] for r in segments),modal_max={k:max(r[k] for r in segments)
        for k in ("max_freq_rel","max_residual","K_rel","M_rel","delta_Kff","delta_Mff","mass_full_rel","max_mass_orthogonality")})
    save("apdl/summary.json",summary)
    need([len(a) for a in groups.values()]==[288,96,30,10] and stats["cross"]["passed"]==288 and
          stats["APDL_C06"]["passed"]==30,"cross_failures")
if __name__=="__main__":main()
