"""D adapter for a single isolated 2021 R2 job. No solver launch or budget mutation.

The native element result and the full-precision axial value are separate
outputs. Neither uses a Python solution. MAPDL recovers the latter on its own
database in POST1, using current element properties and nodal displacements.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from .. import pilot as ctl
from ..p2_schema.gate_guard import fingerprint
from .apdl_log import check_log, fixture_logs

HEALTHY=("D","Lr","W+X","W-X","W+Y","W-Y","S_half","S_full","C06")
DAMAGED=("C06","W+X")
AXES=("X","Y","Z")
ACTIVE=("xyz","spc","elem","props","masse","types")
FIELDS=("force","u","rf","bar","index")


def check(ok,code):
    if not ok:
        raise ValueError(code)


def num(x):
    check(np.isfinite(x),"nonfinite_apdl_input")
    return format(float(x),".17g")


def _definitions(model):
    ids=list(map(int,model["node_ids"]))
    bars=list(map(int,model["member_ids"]))
    check(sorted(ids)==list(range(1,len(ids)+1)) and sorted(bars)==list(range(1,len(bars)+1)),
          "apdl_id_not_complete")
    target=int(model["member"]) if model["mode"]!="H" else None
    check(target is None or target in bars,"apdl_target_id")
    # Pair unique material and section numbers, even for equal properties on the anchor.
    groups={}
    indices=[]
    for key,e,a,rho in zip(bars,model["E"],model["A"],model["rho"],strict=True):
        prop=(float(e),float(a),float(rho),key==target)
        check(min(prop[:3])>0,"apdl_nonpositive_property")
        indices.append(groups.setdefault(prop,len(groups)+1))
    if target is not None:
        check(indices.count(indices[bars.index(target)])==1,"apdl_shared_anchor")
    return ids,bars,groups,indices


def _vec(name,nn,item,fields,mode=None):
    append=",,APPEND" if mode is not None else ""
    lines=[f"*CFOPEN,{name},txt{append}", f"*DO,qi,1,{nn}"]
    for i,key in enumerate(fields,1):
        lines.append(f"*GET,qv{i},NODE,qi,{item},{key}")
        if item=="D":
            # MAPDL uses a very large value (e.g., 2E100) for an absent constraint.
            lines.extend([f"*IF,qv{i},GT,1E30,THEN",f"qv{i}=999","*ENDIF"])
    header="qi" if mode is None else "qmode,qi"
    width=1 if mode is None else 2
    lines.extend([f"*VWRITE,{header},qv1,qv2,qv3",f"({width}F9.0,3E26.17)","*ENDDO","*CFCLOS"])
    return lines


def _model(model,tag):
    ids,bars,groups,indices=_definitions(model)
    n,m=len(ids),len(bars)
    lines=["/NOPR","/PREP7","/UNITS,SI","ET,1,LINK180","ET,2,MASS21","KEYOPT,2,3,2",
           "TYPE,1"]
    for (e,a,rho,_),k in groups.items():
        lines.extend([f"MP,EX,{k},{num(e)}",f"MP,PRXY,{k},0.3",f"MP,DENS,{k},{num(rho)}",
                      f"SECTYPE,{k},LINK",f"SECDATA,{num(a)}","SECCONTROL,0,0"])
    for node,xyz in zip(ids,model["xyz"],strict=True):
        lines.append(f"N,{node},"+",".join(map(num,xyz)))
    prev=None
    for bar,(i,j),k in zip(bars,model["edges"],indices,strict=True):
        if k!=prev:
            lines.extend([f"MAT,{k}",f"SECNUM,{k}"])
            prev=k
        lines.append(f"EN,{bar},{ids[i]},{ids[j]}")
    lines.extend(["TYPE,2","MAT,1","R,11,7","REAL,11"])
    lines.extend(f"EN,{m+node},{node}" for node in ids)
    for row in model["fixed"]:
        lines.append(f"D,{ids[row//3]},U{AXES[row%3]},0")
    lines+=_vec("xyz"+tag,n,"LOC",AXES)
    lines+=_vec("spc"+tag,n,"D",("UX","UY","UZ"))
    lines.extend([f"*CFOPEN,elem{tag},txt",f"*DO,qi,1,{m}",
                  "*GET,qn1,ELEM,qi,NODE,1","*GET,qn2,ELEM,qi,NODE,2",
                  "*GET,qtyp,ELEM,qi,ATTR,TYPE","*GET,qmat,ELEM,qi,ATTR,MAT",
                  "*GET,qsec,ELEM,qi,ATTR,SECN","*GET,qlive,ELEM,qi,ATTR,LIVE",
                  "*VWRITE,qi,qn1,qn2,qtyp,qmat,qsec,qlive","(7F9.0)","*ENDDO","*CFCLOS",
                  f"*CFOPEN,props{tag},txt",f"*DO,qi,1,{len(groups)}",
                  "*GET,qem,EX,qi,TEMP,0","*GET,qrho,DENS,qi,TEMP,0",
                  "*GET,qarea,LINK,qi,PROP,AREA","*GET,qextra,LINK,qi,PROP,ADDMAS",
                  "*GET,qtens,LINK,qi,PROP,TENSKEY",
                  "*VWRITE,qi,qem,qrho,qarea,qextra,qtens","(F8.0,4E26.17,F8.0)","*ENDDO","*CFCLOS",
                  f"*CFOPEN,masse{tag},txt",f"*DO,qi,{m+1},{m+n}",
                  "*GET,qn1,ELEM,qi,NODE,1","*GET,qtyp,ELEM,qi,ATTR,TYPE","*GET,qrid,ELEM,qi,ATTR,REAL",
                  "*GET,qmas,RCON,qrid,CONST,1","*GET,qlive,ELEM,qi,ATTR,LIVE",
                  "*VWRITE,qi,qn1,qtyp,qrid,qmas,qlive","(4F9.0,E26.17,F9.0)","*ENDDO","*CFCLOS",
                  f"*CFOPEN,types{tag},txt","*GET,qne,ELEM,0,COUNT","*GET,qnn,NODE,0,COUNT",
                  "*GET,qbt,ETYP,1,ATTR,ENAM","*GET,qmt,ETYP,2,ATTR,ENAM",
                  "*GET,qk1,ETYP,2,ATTR,KOP1","*GET,qk3,ETYP,2,ATTR,KOP3",
                  "*VWRITE,qnn,qne,qbt,qmt,qk1,qk3","(6F9.0)","*CFCLOS","FINISH"])
    return lines


def _bar_outputs(tag,m):
    # Native SMISC,1 may be stored as single precision in the 2021 R2 RST.
    # Independently recover N = E A (dx dot du) / (dx dot dx) inside MAPDL.
    return ["ESEL,S,TYPE,,1","ETABLE,qraw,SMISC,1",f"*CFOPEN,bar{tag},txt",
            f"*DO,qi,1,{m}","*GET,qnr,ELEM,qi,ETAB,qraw",
            "*GET,qmat,ELEM,qi,ATTR,MAT","*GET,qsec,ELEM,qi,ATTR,SECN",
            "*GET,qem,EX,qmat,TEMP,0","*GET,qarea,LINK,qsec,PROP,AREA",
            "*GET,qn1,ELEM,qi,NODE,1","*GET,qn2,ELEM,qi,NODE,2",
            "qdx=NX(qn2)-NX(qn1)","qdy=NY(qn2)-NY(qn1)","qdz=NZ(qn2)-NZ(qn1)",
            "qdu=UX(qn2)-UX(qn1)","qdv=UY(qn2)-UY(qn1)","qdw=UZ(qn2)-UZ(qn1)",
            "ql2=qdx*qdx+qdy*qdy+qdz*qdz",
            "qnfull=qem*qarea*(qdx*qdu+qdy*qdv+qdz*qdw)/ql2",
            "*VWRITE,qi,qnfull,qnr","(F9.0,2E26.17)","*ENDDO","*CFCLOS","ETABLE,ERAS","ALLSEL,ALL"]


def _reaction(tag,ids,fixed):
    lines=[f"*CFOPEN,rf{tag},txt"]
    for row in fixed:
        i,axis=divmod(int(row),3)
        node=ids[i]
        lines.extend([f"qn={node}",f"qdir={axis+1}",f"*GET,qreact,NODE,{node},RF,F{AXES[axis]}",
                      "*VWRITE,qn,qdir,qreact","(2F9.0,E26.17)"])
    return lines+["*CFCLOS"]


def _apply_forces(ids,parts,combo):
    lines=[]
    if combo:
        lines.append("FCUM,ADD")
    for vector in parts:
        for index in np.flatnonzero(vector):
            node,axis=divmod(int(index),3)
            lines.append(f"F,{ids[node]},F{AXES[axis]},{num(vector[index])}")
    if combo:
        lines.append("FCUM,REPL")
    return lines


def _static(model,tag,parts,combo,identity):
    ids,bars,_,_=_definitions(model)
    lines=["/GOPR",f"/COM,DSTATIC {identity}","/SOLU","ANTYPE,STATIC,NEW",
           "NLGEOM,OFF","PSTRES,OFF","EQSLV,SPARSE","FDELE,ALL,ALL","OUTRES,ALL,LAST","/NOPR"]
    lines+=_apply_forces(ids,parts,combo)
    lines+=_vec("force"+tag,len(ids),"F",("FX","FY","FZ"))
    lines+=["/GOPR","SOLVE","FINISH","/POST1","SET,LAST","RSYS,0","/NOPR",
            "*GET,qlst,ACTIVE,0,SET,LSTP","*GET,qsb,ACTIVE,0,SET,SBST",
            "*GET,qnt,ACTIVE,0,SET,NSET",f"*CFOPEN,index{tag},txt",
            "*VWRITE,qlst,qsb,qnt","(3F9.0)","*CFCLOS"]
    lines+=_vec("u"+tag,len(ids),"U",AXES)
    lines+=_reaction(tag,ids,model["fixed"])
    lines+=_bar_outputs(tag,len(bars))
    return lines+["FINISH","/GOPR",f"/COM,DSTATEND {identity}"]


def _modal(model,n_modes,job):
    n=len(model["node_ids"])
    lines=[r"/SYS,C:\Windows\System32\cmd.exe /d /c hash.cmd","FINISH","/CLEAR,NOSTART",f"/FILNAME,dm{job[1:]},0"]
    lines+=_model(model,"m")
    lines+=["/GOPR",f"/COM,DMODAL {job}","/SOLU","ANTYPE,MODAL,NEW","FDELE,ALL,ALL","PSTRES,OFF",
            "LUMPM,OFF",f"MODOPT,LANB,{n_modes},,,,OFF",f"MXPAND,{n_modes},,,YES","/NOPR"]
    lines+=_vec("forcem",n,"F",("FX","FY","FZ"))
    lines+=["/GOPR","SOLVE","FINISH","/POST1","RSYS,0"]
    for i in range(1,n_modes+1):
        lines.extend(["/GOPR",f"SET,1,{i}","/NOPR",f"qmode={i}","*GET,qfq,ACTIVE,0,SET,FREQ",
                      "*CFOPEN,frequencies,txt,,APPEND","*VWRITE,qmode,qfq","(F9.0,E26.17)","*CFCLOS"])
        lines+=_vec("modes_u",n,"U",AXES,mode=i)
    return lines+["FINISH","/GOPR",f"/COM,DMODEND {job}"]


def _payload(model,loads,components,n_modes,job):
    healthy=model["mode"]=="H"
    check(re.fullmatch(r"d(?:0[1-9]|1[012])",job) and
          healthy==(int(job[1:])<=9) and
          (healthy or model["mode"]=="MAG"[int(job[1:])-10]),"apdl_state_job")
    check(bool(n_modes)==(job=="d01" or not healthy),"apdl_mode_plan")
    check(tuple(loads)==(HEALTHY if healthy else DAMAGED),"apdl_order")
    check(len(components)>=3,"apdl_empty_components")
    check(all(np.asarray(a).shape==(3*len(model["node_ids"]),) for a in (*loads.values(),*components.values())),
          "apdl_vector_shape")
    check(np.linalg.norm(sum(components.values())-loads["C06"])/max(1.,np.linalg.norm(loads["C06"]))<=1e-10,
          "apdl_component_sum")
    state=model["mode"]
    spec={"job":job,"state":state,"n_modes":int(n_modes),"units":"m,N,kg,s,Hz,Pa",
          "static":[],"components":list(components),"active":[],"basis":healthy,
          "axial_fp64":"POST1 current E, A, endpoints, coordinates and displacements",
          "native_N":"LINK180 ETABLE SMISC,1 stored separately without modification"}
    lines=["FINISH","/CLEAR,NOSTART"]
    names=[]
    for i,(case,F) in enumerate(loads.items(),1):
        tag=f"{i:02d}"
        combo=case=="C06"
        if i==1 or combo:
            if i!=1:
                lines+=["FINISH","/CLEAR,NOSTART"]
            mark="c" if combo else "b"
            lines+=_model(model,mark)
            spec["active"].append(mark)
            names.extend(prefix+mark+".txt" for prefix in ACTIVE)
        identity=f"{job} {state} {tag} {case}"
        lines+=_static(model,tag,list(components.values()) if combo else [F],combo,identity)
        names.extend(prefix+tag+".txt" for prefix in FIELDS)
        spec["static"].append(dict(case=case,tag=tag,identity=identity))
    if n_modes:
        lines+=_modal(model,n_modes,job)
    lines+=["/GOPR","/EXIT,NOSAV",""]
    check(all(len(x)<128 and x.isascii() for x in lines),"apdl_line")
    data="\n".join(lines).encode("ascii")
    spec.update(deck_sha256=sha256(data).hexdigest().upper(),static_files=names)
    return data,spec


def _hash_script(names):
    lines=["@echo off","setlocal", "if exist checksum.sha exit /b 1"]
    for name in names:
        check(re.fullmatch("[a-z0-9]+[.]txt",name),"apdl_invalid_static_name")
        lines.extend([f"echo {name}>>checksum.sha",
                      f'"%SystemRoot%\\System32\\certutil.exe" -hashfile {name} SHA256 >>checksum.sha',
                      "if errorlevel 1 exit /b 2"])
    lines.extend(["echo DONE>>checksum.sha","endlocal",""])
    return "\r\n".join(lines).encode("ascii")


def write_job(directory,model,loads,components,n_modes,job):
    directory=Path(directory)
    ctl.check_path(directory)
    check(not directory.exists() or not any(directory.glob("*.txt")),"apdl_foreign_files")
    data,spec=_payload(model,loads,components,n_modes,job)
    ctl.write(directory/"input.dat",data)
    if n_modes:
        ctl.write(directory/"hash.cmd",_hash_script(spec["static_files"]))
        spec["checksum_script"]=fingerprint(directory/"hash.cmd")
    ctl.dumped(directory/"expected_apdl.json",spec)
    return spec


def _table(path,keys,width):
    # ID joins are independent of physical output order. Duplicate IDs fail before any reordering.
    a=np.loadtxt(path,dtype=np.float64,ndmin=2,comments=None)
    ids=np.asarray(keys).reshape(len(keys),-1)
    n=ids.shape[1]
    check(a.shape==(len(keys),width+n) and np.isfinite(a).all(),"apdl_bad_dimensions "+path.name)
    mapping={tuple(row):i for i,row in enumerate(a[:,:n])}
    check(len(mapping)==len(keys) and set(mapping)==set(map(tuple,ids)),"apdl_id_mismatch "+path.name)
    return a[[mapping[tuple(k)] for k in ids],n:]


def _rel(x,y,floor):
    return float(np.linalg.norm(x-y)/max(np.linalg.norm(y),floor))


def _active(directory,model,tag):
    ids,bars,groups,indices=_definitions(model)
    n,m=len(ids),len(bars)
    def fetch(label,keys,width):
        return _table(directory/(label+tag+".txt"),keys,width)
    xyz=fetch("xyz",ids,3)
    spc=fetch("spc",ids,3).ravel()
    goal=np.full(3*n,999.)
    goal[model["fixed"]]=0
    check(np.array_equal(spc,goal),"apdl_support_mismatch")
    xyz_error=_rel(xyz,model["xyz"],1.)
    check(xyz_error<=1e-12,"apdl_geometry")
    elems=fetch("elem",bars,6)
    conn=np.asarray(ids)[model["edges"]]
    expected=np.column_stack((conn,np.ones(m),indices,indices,np.ones(m)))
    check(np.array_equal(elems,expected),"apdl_active_members")
    prop=fetch("props",list(groups.values()),5)
    expected=np.array([[e,rho,a,0,0] for e,a,rho,_ in groups])
    error=np.abs(prop-expected)/np.where(expected==0,1.,expected)
    check(error.max()<=1e-12 and not np.any(prop[:,3:]),"apdl_material_or_section")
    mass=fetch("masse",[m+i for i in ids],5)
    expected=np.column_stack((ids,np.full(n,2),np.full(n,11),np.full(n,7),np.ones(n)))
    check(np.array_equal(mass,expected),"apdl_nodal_masses")
    typ=fetch("types",[n],5)
    check(np.array_equal(typ,[[n+m,180,21,0,2]]),"apdl_element_types")
    return dict(stage=tag,nodes=n,rods=m,masses=n,kg_per_node=7.,fixed=len(model["fixed"]),
                mass_keyopt_3=2,additional_line_mass=0.,tension_only=False,
                sections=len(groups),active_properties=prop.tolist(),max_property_rel=float(error.max()),
                coordinate_rel=xyz_error,member_mismatch=0,spc_mismatch=0)


def _static_hashes(directory,spec):
    files=spec["static_files"]
    pattern=re.compile(r"(?:"+"|".join(FIELDS)+r")\d+\.txt",re.I)
    names={p.name.lower() for p in directory.iterdir() if pattern.fullmatch(p.name)}
    check(names=={x for x in files if pattern.fullmatch(x)},"apdl_static_file_set")
    hashes={file:fingerprint(directory/file) for file in files}
    check(all(x["present"] for x in hashes.values()),"apdl_missing_static_file")
    if spec["n_modes"]:
        # Parse the locale-independent portions only. Hash text may have spaces.
        proof=(directory/"checksum.sha").read_bytes().decode("ascii",errors="replace").splitlines()
        names=[x.strip() for x in proof if x.strip().endswith(".txt")]
        digests=[x.replace(" ","").upper() for x in proof if re.fullmatch("[A-Fa-f0-9]{64}",x.replace(" ",""))]
        check(proof and proof[-1].strip()=="DONE" and names==files and
              digests==[x["sha256"] for x in hashes.values()],"apdl_static_checksum")
    return hashes


def _receipt(records,plan):
    records=list(records)
    # Detect any overwrite before interpreting the first row in readback order.
    check(len({row["tag"] for row in records})==len(records),"apdl_duplicate_slot")
    expected={x["tag"]:x for x in plan}
    check(len(expected)==len(plan),"apdl_duplicate_plan")
    seen=set()
    keys=set()
    for item in records:
        slot=item["tag"]
        check(slot not in seen,"apdl_duplicate_slot")
        check(slot in expected,"apdl_extra_slot")
        entry=expected[slot]
        check(item["state"]==entry["state"],"apdl_cross_state")
        same=item["content"]==entry["content"]
        if not same and "actual_vector" in item and "vector" in entry:
            same=_rel(item["actual_vector"],entry["vector"],1.)<=1e-10
        check(item["case"]==entry["case"] and same,"apdl_wrong_content")
        check(item["sets"]==[1,1,1],"apdl_stale_step")
        seen.add(slot)
        keys.update((item["state"],item["case"],q) for q in ("u","N","R"))
    check(seen==expected.keys() and len(keys)==3*len(plan),"apdl_missing_slot")
    return sorted(keys)


def _sig(f):
    return sha256(np.asarray(f,dtype="<f8").tobytes()).hexdigest()


def read_job(directory,model,loads,components,n_modes,job):
    directory=Path(directory)
    ids,bars,_,_=_definitions(model)
    data,spec=_payload(model,loads,components,n_modes,job)
    if n_modes:
        check((directory/"hash.cmd").read_bytes()==_hash_script(spec["static_files"]),"apdl_hash_command")
        spec["checksum_script"]=fingerprint(directory/"hash.cmd")
    check((directory/"input.dat").read_bytes()==data and ctl.read_json(directory/"expected_apdl.json")==spec,
          "apdl_input_mismatch")
    audit=check_log(directory,spec,model)
    hashes=_static_hashes(directory,spec)
    active=[_active(directory,model,t) for t in spec["active"]]
    if n_modes:
        active.append(_active(directory,model,"m"))
        check(not np.any(_table(directory/"forcem.txt",ids,3)),"apdl_modal_loaded")
    expected=[]
    receipts=[]
    outputs={}
    native={}
    constrained=[(ids[k//3],int(k%3)+1) for k in model["fixed"]]
    force_errors=[]
    for row in spec["static"]:
        case,tag=row["case"],row["tag"]
        expected.append(dict(tag=tag,case=case,state=job+":"+model["mode"],
                             content=_sig(loads[case]),vector=loads[case]))
    for row in reversed(spec["static"]):
        case,tag=row["case"],row["tag"]
        def table(prefix,keys,width):
            return _table(directory/(prefix+tag+".txt"),keys,width)
        ix=np.loadtxt(directory/("index"+tag+".txt"),ndmin=2,comments=None)
        check(ix.shape==(1,3),"apdl_result_index")
        f=table("force",ids,3).ravel()
        error=_rel(f,loads[case],1.)
        check(error<=1e-10,"apdl_active_load "+case)
        absolute=np.abs(f-loads[case])
        k=int(absolute.argmax())
        force_errors.append(dict(case=case,rel=error,denominator_N=float(np.linalg.norm(loads[case])),
                                 max_abs_N=float(absolute[k]),node=ids[k//3],dof="F"+AXES[k%3],
                                 measured_sha256=_sig(f),expected_sha256=_sig(loads[case])))
        u=table("u",ids,3).ravel()
        check(np.linalg.norm(u[model["fixed"]])<=1e-10,"apdl_nonzero_boundary")
        response=table("bar",bars,2)
        r=np.zeros(3*len(ids))
        r[model["fixed"]]=table("rf",constrained,1).ravel()
        exact,native_n=response.T
        err=_rel(exact,native_n,1e-6)
        delta=np.abs(exact-native_n)
        near=np.abs(native_n)<.001*abs(native_n).max() if native_n.any() else np.ones(len(bars),dtype=bool)
        native[case]=dict(rel=err,denominator_N=float(np.linalg.norm(native_n)),
                          max_abs_N=float(delta.max()),member_id=bars[int(delta.argmax())],
                          near_zero_count=int(near.sum()),near_zero_max_N=float(delta[near].max(initial=0.)),
                          near_zero_l2_N=float(np.linalg.norm(delta[near])))
        check(err<=1e-6,"apdl_axial_recovery "+case)
        outputs[case]=dict(u=u,N=exact,R=r,native_N=native_n,F=f)
        # The actual load has passed a physical comparison, independently of its
        # label. In particular FCUM order can differ in the very last bit.
        receipts.append(dict(tag=tag,case=case,state=audit["segments"][int(tag)-1]["identity"].split()[0]+
                             ":"+audit["segments"][int(tag)-1]["identity"].split()[1],
                             sets=ix[0].tolist(),content=_sig(f),actual_vector=f))
    keys=_receipt(receipts,expected)
    for entry in receipts:
        del entry["actual_vector"]
    check(set(outputs)==set(loads),"apdl_missing_case")
    audit.update(job=job,state=model["mode"],passed=True,active=active,actual_loads=force_errors,
                 static_files=hashes,checked_before_modal=bool(n_modes),native_recovery=native,
                 receipts=receipts,logical_keys=keys,deck_sha256=spec["deck_sha256"])
    return {case:outputs[case] for case in loads},audit


def read_modes(directory,model,n_modes):
    ids=list(map(int,model["node_ids"]))
    modes=list(range(1,n_modes+1))
    hz=_table(Path(directory)/"frequencies.txt",modes,1).ravel()
    vectors=_table(Path(directory)/"modes_u.txt",[(k,i) for k in modes for i in ids],3)
    return hz,vectors.reshape(n_modes,-1).T


def _receipt_test(n,error):
    # Distinct cases and arrays. The direct load always follows all bases.
    plan=[dict(case=f"B{i:02d}" if i<=n else "C06",tag=f"{i:02d}",state="H",
               content=_sig([i,-i,i*i])) for i in range(1,n+2)]
    rows=[r|dict(sets=[1,1,1]) for r in plan]
    if error=="overwrite":
        rows[-1]["tag"]="08"
    elif error=="swap":
        rows[-1]["content"],rows[0]["content"]=rows[0]["content"],rows[-1]["content"]
    elif error=="missing":
        rows.pop(1)
    elif error=="stale":
        rows[0]["sets"]=[1,1,2]
    elif error=="mixed":
        rows[0]["state"]="M"
    actual="accept"
    keys=[]
    try:
        keys=_receipt(reversed(rows),plan)
    except ValueError as exc:
        actual=str(exc)
    return dict(actual=actual,base=n,total=len(plan),measured=len(rows),logical_keys=len(keys),
                direct_index=n+1,read_order=[r["tag"] for r in reversed(rows)])


def _superposition():
    lines=_apply_forces([1],[np.array([0.,v,0.]) for v in (10.,-3.)],True)
    force={}
    additive=False
    for line in lines:
        fields=line.split(",")
        if fields[0]=="FCUM":
            additive=fields[1]=="ADD"
        else:
            key=fields[1]+"."+fields[2]
            force[key]=(force.get(key,0.) if additive else 0.)+float(fields[3])
    ok=force=={"1.FY":7.} and not additive and lines[-1]=="FCUM,REPL"
    return dict(actual="accept" if ok else "wrong_sum",newtons=force,lines=lines)


def fixture_cases():
    tests=fixture_logs()
    for n in (7,8,10):
        tests[f"D-APDL-B{n:02d}"]=(f"{n} 基加直解反序核对","accept",lambda n=n:_receipt_test(n,""))
    for name,label,code in (("overwrite","覆盖第八基","apdl_duplicate_slot"),
                            ("swap","交换内容","apdl_wrong_content"),
                            ("missing","遗漏一列","apdl_missing_slot"),
                            ("stale","残留旧步","apdl_stale_step"),
                            ("mixed","状态混号","apdl_cross_state")):
        tests["D-APDL-"+name.upper()]=(label,code,lambda name=name:_receipt_test(8,name))
    tests["D-APDL-SUM"]=("同一自由度叠加十与负三","accept",_superposition)
    return tests
