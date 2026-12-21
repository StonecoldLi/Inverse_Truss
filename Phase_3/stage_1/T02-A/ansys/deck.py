"""Static LINK180 sections adapted from Phase_2/src/p2_apdl/apdl.py.
Source SHA-256 2d4e6130e9e541d74ec2e27e873f16ed95a7c19b404b8a330173af1f41743f17.
Only model construction, static export and readback are used. No project imports.
Lengths checked explicitly for Python 3.9. The caller verifies 7 kg/node.
"""
import numpy as np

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
    check(len(ids)==len(model["xyz"]) and len(bars)==len(model["edges"])==
          len(model["E"])==len(model["A"])==len(model["rho"]), "apdl_length")
    target=int(model["member"]) if model["mode"]!="H" else None
    check(target is None or target in bars,"apdl_target_id")
    # Pair unique material and section numbers, even for equal properties on the anchor.
    groups={}
    indices=[]
    for key,e,a,rho in zip(bars,model["E"],model["A"],model["rho"]):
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
    for node,xyz in zip(ids,model["xyz"]):
        lines.append(f"N,{node},"+",".join(map(num,xyz)))
    prev=None
    for bar,(i,j),k in zip(bars,model["edges"],indices):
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


