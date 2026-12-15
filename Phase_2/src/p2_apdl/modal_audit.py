"""P2.2-A offline modal delivery and content checks. No eigensolve or solver invocation.

All source paths are relative to the archived D run, all projected L3 paths are
relative to the new evidence package. The witness is not a measured full cluster.
"""
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np

from .. import pilot as ctl
from ..p2_schema import schema
from ..p2_schema.schema_forces import load_set_identity
from . import apdl_log, modal, modal_full, plan
from .modal import _require as check
from .records import array_record, read_record

SOLVERS=("Python_FP64","MAPDL212")
FIELDS=("geometry_id","mech_config_id","state_id","case_type","mass_model","solver_id","mode_index")


def _key(row):
    return tuple(row[field] for field in FIELDS)


def _ref(root,path):
    return {"path":path.relative_to(root).as_posix(),"sha256":plan.fingerprint(path)["sha256"].lower()}


def _state(root,out,g,nominal,mode,member):
    tag="s00_H" if mode=="H" else f"s00_{mode}_{member}_2500"
    st=plan.state(nominal["mech_config_id"],mode,member,.25 if member else 0.)
    path=root/"states"/tag
    saved=read_record(path/"model_state.json.gz")
    check(st==ctl.read_json(path/"state.json")==saved["state"] and
          saved["configuration"]==nominal["mech_config_id"] and
          saved["model"]=="models/seat_00.json.gz","modal_state_binding")
    model=nominal|dict(states=[st])
    _,constraints=schema._check_mechanics(model,g)
    check(model["modal_mass_model"]=="consistent_3d_rod_plus_isotropic_nodes","modal_mass_form")
    dofs=[(n,axis) for n in model["node_ids"] for axis in "XYZ"]
    fixed=np.array([key in constraints for key in dofs])
    model.update(fixed=np.flatnonzero(fixed),free=np.flatnonzero(~fixed))
    original=read_record(path/"l3.json.gz")
    projected=out.parent/"contracts"/"in_dist"/"states"/tag/"l3.json.gz"
    if projected.is_file():
        local=read_record(projected)
        check(local["load_set_id"]==load_set_identity(local) and
              not local.get("ood_loads") and not local.get("ood_ids"),"modal_projected_L3")
        l3ref=_ref(out.parent,projected)
    else:
        local={k:v for k,v in original.items() if k not in ("ood_loads","ood_ids")}
        local["load_set_id"]=load_set_identity(local)
        l3ref=None
    prefix=(g["geometry_id"],model["mech_config_id"],st["state_id"])
    check(all(tuple(row[f] for f in FIELDS[:3])==prefix for row in [original,local]),"modal_L3_binding")
    return dict(tag=tag,mode=mode,member=member,st=st,model=model,g=g,prefix=prefix,constraints=constraints,
                free_order=[list(dofs[j]) for j in model["free"]],saved=saved,
                l3_id=local["load_set_id"],l3_ref=l3ref,original_id=original["load_set_id"])


def _physical_mass(s):
    """Independent nominal to effective area change, including all constrained rows."""
    g,model,saved=s["g"],s["model"],s["saved"]
    area=np.array(model["area_m2"])
    modulus=np.array(model["E_Pa"])
    if s["member"] is not None:
        ix=model["member_ids"].index(s["member"])
        (modulus if s["mode"]=="M" else area)[ix]*=.75
    check(np.array_equal(saved["area_m2"],area) and np.array_equal(saved["E_Pa"],modulus),
          "modal_effective_state")
    coords=np.asarray(g["xyz_m"])
    index={node:i for i,node in enumerate(g["node_ids"])}
    ends=np.array([[index[n] for n in row["ends"]] for row in g["members"]])
    masses=area*np.asarray(model["density_kg_m3"])*np.linalg.norm(coords[ends[:,1]]-coords[ends[:,0]],axis=1)
    check(np.allclose(saved["mass_kg"],masses,atol=0,rtol=1e-12),"modal_state_mass")
    nodes=np.array(model["ball_mass_kg"])+np.array(model["other_mass_kg"])
    check(np.all(nodes==7.),"modal_nodal_mass")
    M=np.diag(np.repeat(nodes,3))
    for edge,value in zip(ends,masses,strict=True):
        dofs=modal._indices(edge)
        M[np.ix_(dofs,dofs)]+=modal._bar_mass(value)
    return M,math.fsum(masses)+math.fsum(nodes)


def _jobs(rows):
    check(len(rows)==len({r["job"] for r in rows}),"modal_duplicate_job")
    check({r["job"] for r in rows}=={"d01","d10","d11","d12"},"modal_job_coverage")
    check(all(r["passed"]=="True" for r in rows),"modal_unverified_job")
    return {r["job"]:r for r in rows}


def _read_segment(root,s,entry,row):
    job,mode=entry["job"],entry["mode"]
    model=s["model"]
    pair=root/"apdl_pairs"/job
    ap=root/"_ansys_tmp"/job
    ev=ap/"modal_evidence"
    package=ctl.read_json(pair/"plan.json")
    spec=package["expected"]
    done=ctl.read_json(pair/"completion.json")
    check(spec["job"]==done["job"]==job and done["mode"]==spec["state"]==mode and
          done["run_id"]==root.name and done["seat_id"]==entry["seat_id"]=="seat_00" and
          done["status"]=="passed" and done["mapdl_starts"]==done["modal_requested"]==1 and
          done["exit_code"]==0 and row["tag"]==package["source"]==s["tag"] and
          spec["deck_sha256"]==plan.fingerprint(ap/"input.dat")["sha256"],"modal_launch_identity")
    check([v["case"] for v in spec["static"]]==entry["load_ids"].split("|") and
          all(tuple(key[:3])==s["prefix"] for key in package["direct_keys"]) and
          any(key[4]=="C06" for key in package["direct_keys"]),"modal_static_binding")
    raw=ctl.read_json(ev/"audit.json")
    ref=ctl.read_json(pair/"modal_python.json")
    check(raw==json.loads(row["metrics"])==ctl.read_json(pair/"modal_checks.json") and
          ref==ctl.read_json(ev/"reference.json") and raw["job"]==job and raw["passed"] is True
          and ref["passed"] is True and raw["mode"]==ref["mode"]==mode and
          raw["member"]==ref["member"]==s["member"],"modal_source_identity")
    eig=np.asarray(ref["all_eigenvalues_rad2_s2"])
    free=model["free"]
    check(eig.shape==free.shape and np.all(eig>0),"modal_reference_spectrum")
    freq=np.sqrt(eig)/(2*np.pi)
    selection=modal._selection(freq,len(eig))
    n=selection["n_modes"]
    check(n==spec["n_modes"]==raw["n_modes"]==ref["n_modes"] and
          np.array_equal(freq[:n],ref["frequencies_Hz"]),"modal_reference_count")
    log=apdl_log.check_log(ap,spec,model)
    check(log["segments"][-1]["kind"]=="MODAL","modal_log")
    mass,total=_physical_mass(s)
    stem="dm"+job[1:]
    full=ap/(stem+".full")
    k,m,mapping,header=modal_full.mapped(full,model,expected_name=stem,
            expected_mass=mass,total_kg=total,limit=modal.MATRIX_LIMIT)
    check(header["sha256"]==raw["header"]["sha256"] and
          plan.read_table(ev/"equation_map.csv")==[{f:str(v) for f,v in r.items()} for r in mapping],
          "modal_map")
    with np.load(ev/"effective.npz",allow_pickle=False) as f:
        K,M=f["python_Kff_N_m"],f["python_Mff_kg"]
        check(np.array_equal(f["free"],free) and np.array_equal(k,f["Kff_N_m"]) and
              np.array_equal(m,f["Mff_kg"]) and modal._digest(K)==ref["Kff_SHA256"] and
              modal._digest(M)==ref["Mff_SHA256"],"modal_matrix_identity")
    err_k=modal._error(k,K)
    err_m=modal._error(m,M)
    check(err_k["passed"] and err_m["passed"],"modal_matrix_error")
    hz,xyz=modal._read_modes(ap,model,n)
    check(np.linalg.norm(xyz[model["fixed"]])<=1e-10,"modal_fixed_rows")
    with np.load(ev/"output.npz",allow_pickle=False) as f:
        check(np.array_equal(f["free"],free) and np.array_equal(xyz,f["raw_xyz"]) and
              np.array_equal(hz,f["frequencies_Hz"]),"modal_raw_mismatch")
    pyq=np.asarray(ref["vectors"])
    refdiag=np.asarray(ref["checks"]["mass_diagonal_before_normalization"])
    check(refdiag.shape==(n,) and np.max(np.abs(refdiag-1.))<=1e-8,"modal_python_mass")
    # Raw Python directions are recoverable up to normalization rounding from
    # the archived vectors and pre-normalization mass diagonal. MAPDL gives xyz directly.
    pc,_=modal._residual(K,M,freq[:n],pyq*np.sqrt(refdiag))
    ac,aq=modal._residual(k,m,hz,xyz[free])
    cross=modal._mode_comparison(M,freq[:n],pyq,hz,aq)
    check(pc["passed"] and ac["passed"] and cross["passed"],"modal_numerics")
    with np.load(ev/"normalized.npz",allow_pickle=False) as f:
        check(np.array_equal(f["python_q"],pyq) and np.array_equal(f["python_f"],freq[:n])
              and np.array_equal(f["apdl_f"],hz) and np.array_equal(f["apdl_q"],aq),
              "modal_normalized_identity")
    sources={p.name:_ref(root,p) for p in (pair/"plan.json",pair/"completion.json",ap/"solve.out",full,
        ap/"input.dat",ap/"modes_u.txt",ap/"frequencies.txt",pair/"modal_python.json",ev/"audit.json",
        ev/"equation_map.csv",ev/"effective.npz",root/"states"/s["tag"]/"state.json",root/"models"/"seat_00.json.gz")}
    s.update(job=job,selection=selection,cross=cross,header=header,py=(freq[:n],pyq,pc),ap=(hz,aq,ac),
             sources=sources,M=M,k=k,m=m,mass=mass,total=total,raw=xyz[free],spec=spec,path=ap,
             K_rel=err_k["relative"],M_rel=err_m["relative"])


def _record(s):
    clusters=[]
    labels=[]
    src=s["sources"]
    for solver,(freq,q,stats) in zip(SOLVERS,(s["py"],s["ap"]),strict=True):
        ap=solver=="MAPDL212"
        shape_source=src["modes_u.txt" if ap else "modal_python.json"]
        freq_source=src["frequencies.txt" if ap else "modal_python.json"]
        selection=modal._selection(freq,len(s["model"]["free"]))
        bounds=list(selection["clusters"])
        if not selection["spectrum_tail"]:
            bounds.append([selection["n_modes"]]*2)
        for number,(first,last) in enumerate(bounds,1):
            witness=first>selection["n_primary"]
            role="gap_witness" if witness else "primary"
            cid=f"{s['job']}.{solver}.{number:03d}"
            ids=list(range(first,last+1))
            clusters.append(dict(cluster_id=cid,solver_id=solver,mode_indices=ids,role=role,
                                 complete_cluster=not witness))
            for i in ids:
                j=i-1
                validation=dict(frequency_relative=s["cross"]["relative_frequency_errors"][j],
                                residual=stats["residuals"][j],
                                orthogonality=stats["mass_orthogonality_error"],
                                raw_orthogonality=stats["raw_mass_orthogonality_error"])
                labels.append(dict(zip(FIELDS,(*s["prefix"],"modal",s["model"]["modal_mass_model"],solver,i)),
                    cluster_id=cid,role=role,job=s["job"],tag=s["tag"],status="verified",
                    raw_output_ref=shape_source,frequency_ref=freq_source,
                    state_ref=src["state.json"],validation_ref=src["audit.json"],validation=validation,
                    channels=[dict(name="frequency",units="Hz",index=[i],values=[float(freq[j])]),
                              dict(name="mode_shape",units="kg^-0.5",index=s["free_order"],values=q[:,j].tolist())]))
    return dict(version=schema.VERSION,load_set_id=s["l3_id"],feature={"channels":[]},
                labels=labels,mode_clusters=clusters,audit=dict(N_convention="tension_positive",
                R_convention="support_on_structure",sources=src,original_load_set_id=s["original_id"],
                projected_load_ref=s["l3_ref"],gap_rule="adjacent relative frequency gap < 1e-3",
                mode_shape="free XYZ, mass normalized. Witness is not a complete cluster."))


def _validate(obj,s):
    keys=[_key(r) for r in obj["labels"]]
    expected={(*s["prefix"],"modal",s["model"]["modal_mass_model"],solver,i)
              for solver in SOLVERS for i in range(1,s["selection"]["n_modes"]+1)}
    check(len(set(keys))==len(keys),"modal_duplicate_root")
    check(all(key[4]==s["model"]["modal_mass_model"] for key in keys),"modal_mass_model")
    check(set(keys)==expected,"modal_root_coverage")
    check(all(r["state_ref"]==s["sources"]["state.json"] and r["job"]==s["job"]
              and r["tag"]==s["tag"] for r in obj["labels"]),"modal_state_ref")
    real=_record(s)
    check(obj["mode_clusters"]==real["mode_clusters"],"modal_partition")
    check(all(obj[k]==real[k] for k in ("version","load_set_id","audit")),"modal_provenance")
    truth={_key(r):dict(passed=True,raw_output=r["raw_output_ref"],validation=r["validation_ref"],
                         record_sha256=schema.digest(r)) for r in real["labels"]}
    checked=schema._check_outputs(obj,s["g"],s["model"],s["st"]["state_id"],{},
                                  s["constraints"],{"response_evidence":truth},False)
    check(checked==expected,"modal_schema_coverage")
    return checked


def _controls(states,rows):
    tests=[]
    def test(case_id,expected,fn):
        try:
            fn()
            actual="accept"
        except schema.ContractError as error:
            actual=error.code
        except ValueError as error:
            actual=str(error)
        tests.append(dict(case_id=case_id,expected=expected,actual=actual,passed=actual==expected))

    h,a,g=states["H"],states["A"],states["G"]
    test("replace_d12_with_d11","modal_duplicate_job",lambda:_jobs(rows[:3]+[rows[2]]))
    test("d11_full_as_d12","full_job_identity",lambda:modal_full.read_full(
        a["path"]/"dm11.full",expected_name="dm12"))
    # Verify the two embedded job fields independently, including the 32-byte field.
    with (a["path"]/"dm11.full").open("rb") as f:
        standard=np.frombuffer(f.read(408),dtype="<i4",offset=8).copy()
    for start in (14,30):
        bad=standard.copy()
        bad[start]=int.from_bytes(b"21md","little")
        test("embedded_name_"+str(start),"full_job_identity",lambda:modal_full._job_names(bad,"dm11"))
    bad_mass=h["mass"].copy()
    row=h["model"]["fixed"][0]
    check(row==0,"modal_control_expected_fixed_1_X")
    bad_mass[row,row]+=1.
    test("fixed_UX_plus_1kg","full_rigid_mass_X",lambda:modal_full.full_mass_check(
        bad_mass,h["mass"],h["total"],modal.MATRIX_LIMIT))
    raw=h["raw"].copy()
    raw[:,0]*=2
    freq=h["ap"][0]
    test("raw_mode_doubled","raw_mass_orthogonality",lambda:modal._residual(h["k"],h["m"],freq,raw))
    raw[:,0]*=-.5
    def flipped():
        stats,q=modal._residual(h["k"],h["m"],freq,raw)
        check(stats["passed"] and modal._mode_comparison(h["M"],*h["py"][:2],freq,q)["passed"],
              "sign_flip")
    test("raw_sign_flip","accept",flipped)
    def cluster_rotation():
        check(modal._pair_control("rotate")["actual"]=="accept","cluster_rotation_failure")
    test("repeated_root_rotation","accept",cluster_rotation)
    test("truncated_8_9","truncated_cluster",lambda:modal._selection([1,2,3,4,5,6,7,8,8],10))
    spec=h["spec"]
    model=h["model"]
    original=apdl_log._read(h["path"]/"solve.out")
    pos=list(apdl_log.SOLVE.finditer(original))[-1].start()
    for name,line in (("method","MODOPT,SUBSP,9"),("mass","USE LUMPED MASS MATRIX FORMULATION"),
                      ("norm","NORMALIZE THE MODE SHAPES TO UNITY")):
        edited=original[:pos]+line+"\n"+original[pos:]
        test("override_"+name,"apdl_modal_effective_settings",lambda:apdl_log._parse(
             edited,len(spec["static"]),spec["n_modes"],spec["static"],len(model["node_ids"]),
             len(model["member_ids"]),len(model["free"]),spec["job"]))
    def replacement(code,expected,mutate):
        data=deepcopy(a["record"])
        mutate(data)
        test(code,expected,lambda:_validate(data,a))
    replacement("A_to_G_ref","modal_state_ref",lambda x:x["labels"][0].update(state_ref=g["sources"]["state.json"]))
    replacement("duplicate_index","modal_duplicate_root",lambda x:x["labels"].__setitem__(1,x["labels"][0]))
    replacement("remove_witness","modal_root_coverage",lambda x:x["labels"].pop())
    replacement("wrong_mass_model","modal_mass_model",lambda x:x["labels"][0].update(mass_model="lumped"))
    replacement("truncate_cluster","modal_partition",lambda x:x["mode_clusters"][0]["mode_indices"].pop())
    replacement("wrong_unit","response_unit",lambda x:x["labels"][0]["channels"][0].update(units="rad/s"))
    replacement("wrong_order","response_index",lambda x:x["labels"][0]["channels"][1]["index"].reverse())
    replacement("wrong_shape_values","response_evidence_binding",
                lambda x:x["labels"][0]["channels"][1]["values"].reverse())
    return tests


def _write(out,s):
    target=out/"modal_records"/(s["job"]+".json.gz")
    array_record(target,_record(s))
    data=read_record(target)
    keys=_validate(data,s)
    s["record"]=data
    modes=[]
    clusters=[]
    for row in data["labels"]:
        f,q=row["channels"]
        modes.append(dict(job=s["job"],tag=s["tag"],**dict(zip(FIELDS,_key(row))),role=row["role"],
            cluster_id=row["cluster_id"],frequency_Hz=f["values"][0],frequency_unit=f["units"],
            shape_unit=q["units"],free_dofs=len(q["index"]),free_order_sha256=schema.digest(q["index"]),
            shape_sha256=modal._digest(q["values"]),relative_frequency=row["validation"]["frequency_relative"],
            residual=row["validation"]["residual"],raw_orthogonality=row["validation"]["raw_orthogonality"],
            orthogonality=row["validation"]["orthogonality"],raw_output_ref=row["raw_output_ref"],
            frequency_ref=row["frequency_ref"],record_sha256=schema.digest(row),
            record=target.relative_to(out).as_posix(),passed=True))
    for c in data["mode_clusters"]:
        clusters.append(dict(job=s["job"],tag=s["tag"],state_id=s["st"]["state_id"],**c,passed=True))
    return modes,clusters,keys


def _export(out,name,rows):
    path=out/(name+".csv")
    ctl.table(path,rows)
    expected=[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else ("" if v is None else str(v))
               for k,v in row.items()} for row in rows]
    check(plan.read_table(path)==expected,"modal_serialization_"+name)


def audit(root:Path,out:Path):
    """Read the frozen four-segment plan. Write only to a new controller-owned directory."""
    frozen=ctl.read_json(root/"expected_locked.json")
    entries=[r for r in plan.read_table(plan.APDL) if r["modal"]=="1"]
    check([r["job"] for r in entries]==frozen["modal"]==["d01","d10","d11","d12"] and
          [r["mode"] for r in entries]==list("HMAG") and frozen["anchor"],"modal_plan")
    rows=_jobs(plan.read_table(root/"modal_checks.csv"))
    shared=read_record(root/"models"/"seat_00.json.gz")
    states={}
    modes=[]
    clusters=[]
    keys=set()
    for entry in entries:
        mode=entry["mode"]
        s=_state(root,out,shared["geometry"]["l1"],shared["nominal"],mode,
                 None if mode=="H" else frozen["anchor"])
        _read_segment(root,s,entry,rows[entry["job"]])
        state_modes,state_clusters,state_keys=_write(out,s)
        states[mode]=s
        modes.extend(state_modes)
        clusters.extend(state_clusters)
        keys.update(state_keys)
    check(len(keys)==len(modes) and len({r["cluster_id"] for r in clusters})==len(clusters),
          "modal_global_uniqueness")
    a,g=states["A"],states["G"]
    ag={kind:modal._mode_comparison(a["M"],*a[kind][:2],*g[kind][:2]) for kind in ("ap","py")}
    check(all(c["passed"] for c in ag.values()),"modal_A_vs_G")
    plan.dump(out/"modal_AG.json",ag)
    segments=[]
    for s in states.values():
        mass=s["header"]["full_mass"]
        segments.append(dict(job=s["job"],tag=s["tag"],state_id=s["st"]["state_id"],
            embedded_names=s["header"]["embedded_job_names"],full_sha256=s["header"]["sha256"],
            modes_per_solver=s["selection"]["n_modes"],primary_per_solver=s["selection"]["n_primary"],
            gap_after=s["selection"]["gap_after"],spectrum_tail=s["selection"]["spectrum_tail"],
            Kff_relative=s["K_rel"],Mff_relative=s["M_rel"],**mass,
            effective_settings="LANB, default consistent mass, mass normalization, no prestress",
            log_sha256=s["sources"]["solve.out"]["sha256"],passed=True))
    controls=_controls(states,[rows[j] for j in frozen["modal"]])
    _export(out,"modal_controls",controls)
    check(all(t["passed"] for t in controls),"modal_controls_failed")
    _export(out,"modal_modes",modes)
    _export(out,"modal_clusters",clusters)
    _export(out,"modal_segments",segments)
    return dict(passed=True,checks=len(modes),primary=sum(m["role"]=="primary" for m in modes),
                witnesses=sum(m["role"]=="gap_witness" for m in modes),segments=len(segments),
                controls=len(controls),max_frequency_error=max(r["relative_frequency"] for r in modes),
                max_residual=max(r["residual"] for r in modes),
                max_orthogonality=max(r["orthogonality"] for r in modes),
                max_raw_orthogonality=max(r["raw_orthogonality"] for r in modes),
                max_full_mass_error=max(r["full_relative"] for r in segments),
                max_translation_error=max(max(r["translation_relative"]) for r in segments))
