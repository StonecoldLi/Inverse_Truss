"""Gate D SI truss verification. Nominal and state arrays are separate, all row maps explicit."""
from functools import partial
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import loads as load_rules, sections, supports
from .loads import ood
from ..p2_geometry import pilot_kinematics as kin

AXES = np.arange(3, dtype=int)


def _stiffness(model):
    u,v = model["edges"].T
    n = len(model["xyz"])
    e = model["direction"]
    # Entries in a member tile are constructed symmetrically before scatter.
    tiles = (e[:,:,None]*e[:,None,:])*model["axial_stiffness"][:,None,None]
    diagonal = np.zeros((n,3,3))
    np.add.at(diagonal,model["edges"].ravel(),np.repeat(tiles,2,axis=0))
    i = np.r_[np.arange(n),u,v]
    j = np.r_[np.arange(n),v,u]
    values = np.concatenate([diagonal,-tiles,-tiles])
    order = np.lexsort((j,i))
    ptr = np.r_[0,np.cumsum(np.bincount(i,minlength=n))]
    blocks = sparse.bsr_matrix((values[order],j[order],ptr),shape=(3*n,3*n))
    return blocks.tocsr()


def _rebuild_stiffness(model):
    """Independent scalar coordinate assembly from the node-pair equations."""
    a,b = model["edges"].T
    coords = model["xyz"]
    x,y,z = (coords[b]-coords[a]).T
    lengths = np.sqrt(x*x+y*y+z*z)
    e = (x/lengths,y/lengths,z/lengths)
    k = (model["E"]*model["A"])/lengths
    n = len(coords)
    rows=[]; columns=[]; values=[]
    for p in range(3):
        for q in range(3):
            component=(e[p]*e[q])*k
            # Sum in member order to match the declared canonical accumulation convention.
            diag = np.bincount(np.column_stack((a,b)).ravel(), np.repeat(component,2), minlength=n)
            rows.extend((3*np.arange(n)+p,3*a+p,3*b+p))
            columns.extend((3*np.arange(n)+q,3*b+q,3*a+q))
            values.extend((diag,-component,-component))
    return sparse.coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(columns))),
                             shape=(3*n,3*n)).tocsr()


def _mass(model):
    a,b=model["edges"].T
    n=len(model["xyz"])
    physical=model["mass"]
    diag=model["ball_mass"]+model["other_mass"]
    np.add.at(diag,model["edges"].ravel(),np.repeat(physical/3.,2))
    data=np.r_[diag,physical/6.,physical/6.]
    m=sparse.coo_matrix((data,(np.r_[np.arange(n),a,b],np.r_[np.arange(n),b,a])),shape=(n,n))
    return sparse.kron(m,sparse.eye(3),format="csr")


def build(record, seat, mode="H", member=None, d=0., independent=False):
    start=perf_counter()
    model=sections.properties(record,seat,mode,member,d,independent)
    supports.restraints(model,record,seat)
    model.update(Lchar=float(np.ptp(model["xyz"][:,:2],axis=0).max()),seat_id=seat["seat_id"])
    t=perf_counter()
    model["timings"]=dict(graph_s=t-start,factor_s=0.,solve_s=0.,recovery_s=0.,rhs_count=0,factorizations=0)
    e = model["direction"]
    n=model["xyz"].size
    nbar=len(e)
    cols = 3*model["edges"][:,:,None]+AXES
    B=sparse.csr_matrix((np.column_stack((-e,e)).ravel(),cols.ravel(),np.arange(nbar+1)*6),shape=(nbar,n))
    B.eliminate_zeros()
    B.sort_indices()
    model.update(B=B,axial_stiffness=(model["E"]*model["A"])/model["L"])
    K=_rebuild_stiffness(model) if independent else _stiffness(model)
    M=_mass(model)
    for matrix in (K,M):
        matrix.eliminate_zeros()
        matrix.sort_indices()
        if not np.isfinite(matrix.data).all():
            raise ValueError("nonfinite_matrix")
    _,ke=kin._symmetry(K)
    _,me=kin._symmetry(M)
    if not np.isfinite([ke,me]).all() or max(ke,me)>1e-12:
        raise ValueError("matrix_not_symmetric")
    model.update(K=K,M=M,checks=dict(support_dof_mismatches=0,K_symmetry=ke,M_symmetry=me,
                                    area_max_abs_error_m2=model["area_max_abs_error_m2"]))
    timing=model["timings"]
    timing["assembly_s"]=perf_counter()-t
    t=perf_counter()
    load_rules.assemble(model, record, seat)
    timing["loads_s"]=perf_counter()-t
    model["checks"]["passed"]=True
    return model


def spectrum(model, seat, rng):
    free=model["free"]
    block=model["K"][free][:,free].tocsr()
    block.sort_indices()
    sparse_path=seat["scale"] in ("S3","S4","S5")
    v0=rng.standard_normal(len(free)) if sparse_path else None
    info,evidence=kin._spectrum(block,sparse_path,v0)
    return dict(info,passed=bool(info["spectral_status"]=="pass"),
                evidence=evidence,matrix_id=kin._matrix_id(block,free),free_dofs=len(free),
                fixed_dofs=len(model["fixed"]))


def _endpoint(model,u):
    a,b=model["edges"].T
    xyz=model["xyz"]
    xyz_delta=xyz[b]-xyz[a]
    L=np.sqrt(np.sum(xyz_delta**2,axis=1))
    e=xyz_delta/L[:,None]
    nodal=u.reshape(-1,3)
    ext=np.sum((nodal[b]-nodal[a])*e,axis=1)
    N=(model["E"]*model["A"]/L)*ext
    internal=np.zeros_like(xyz)
    np.add.at(internal,a,-N[:,None]*e)
    np.add.at(internal,b,N[:,None]*e)
    return N,internal.ravel()


def solve(model, loads):
    """Every invocation factors the actual state. Only simultaneous columns share a factor."""
    t=perf_counter()
    if not loads:
        raise ValueError("empty_rhs")
    F=np.column_stack(tuple(loads.values()))
    free,c=model["free"],model["fixed"]
    K=model["K"]
    if F.shape!=(K.shape[0],len(loads)) or not np.isfinite(F).all():
        raise ValueError("invalid_rhs")
    factor=splu(K[free][:,free].tocsc())
    timings=model["timings"]
    timings["factor_s"]+=perf_counter()-t
    timings["factorizations"]+=1
    t=perf_counter()
    U=np.zeros_like(F)
    U[free]=factor.solve(F[free])
    if not np.isfinite(U).all():
        raise ValueError("nonfinite_displacement")
    timings["solve_s"]+=perf_counter()-t
    timings["rhs_count"]+=len(loads)
    t=perf_counter()
    results={}
    for j,key in enumerate(loads):
        u=U[:,j].copy()
        if model["independent"]:
            N,internal=_endpoint(model,u)
        else:
            N=model["axial_stiffness"]*(model["B"]@u)
            internal=K@u
        R=np.zeros_like(u)
        R[c]=internal[c]-F[c,j]
        if not np.isfinite(N).all() or not np.isfinite(R).all():
            raise ValueError("nonfinite_response")
        results[key]=dict(u=u,N=N,R=R)
    timings["recovery_s"]+=perf_counter()-t
    return results


def check(model,F,sol):
    """Per-column local and global equilibrium, support and constitutive checks."""
    u,N,R=sol["u"],sol["N"],sol["R"]
    xyz=model["xyz"]
    f,c=model["free"],model["fixed"]
    if any(v.shape!=(xyz.size,) for v in (F,u,R)) or N.shape!=(len(model["edges"]),):
        raise ValueError("response_shape")
    if any(not np.isfinite(v).all() for v in (F,u,N,R)):
        raise ValueError("response_not_finite")
    endpoint_N,endpoint_force=_endpoint(model,u)
    constitutive=model["axial_stiffness"]*(model["B"]@u)
    balance=model["K"]@u-F
    independent=endpoint_force-F
    p=(F+R).reshape(-1,3)
    S=float(np.linalg.norm(F.reshape(-1,3),axis=1).sum())
    Uf=float(np.linalg.norm(F[f]))
    Rc=float(np.linalg.norm(balance[c]))
    Ng=float(np.linalg.norm(endpoint_N))
    sym=supports.reaction_symmetry(model,F,R)
    errors=dict(fixed_m=float(np.linalg.norm(u[c])),free_balance=float(np.linalg.norm(balance[f])/max(Uf,1e-12)),
                reaction=float(np.linalg.norm(R[c]-balance[c])/max(Rc,1.)),
                axial=float(np.linalg.norm(N-constitutive)/max(Ng,1e-6)),
                endpoint_axial=float(np.linalg.norm(N-endpoint_N)/max(Ng,1e-6)),
                endpoint_reaction=float(np.linalg.norm(R[c]-independent[c])/max(Rc,1.)),
                endpoint_balance=float(np.linalg.norm(independent[f])/max(Uf,1e-12)),
                force=float(np.linalg.norm(p.sum(axis=0))/max(S,1.)),
                moment=float(np.linalg.norm(np.cross(xyz,p).sum(axis=0))/max(model["Lchar"]*S,1.)),
                spurious_free_reaction_N=float(np.linalg.norm(R[f])))
    worst=max(errors.values())
    symmetry=max((r["R_rel"] for r in sym),default=0.)
    if not np.isfinite([*errors.values(),S,Uf,Rc,Ng,symmetry]).all():
        raise ValueError("nonfinite_check")
    out=dict(errors,passed=bool(worst<=1e-10 and symmetry<=1e-8),maximum=worst,
             symmetry_count=len(sym),symmetry_rel=symmetry if sym else None,
             symmetry=sym if sym else "not_applicable",free_load_norm_N=Uf,reaction_norm_N=Rc,
             endpoint_N_norm=Ng,S_N=S,Lchar_m=model["Lchar"])
    for name,indices,delta in (("free",f,balance[f]),("fixed",c,R[c]-balance[c])):
        j=int(np.argmax(abs(delta)))
        out.update({name+"_max_abs_N":float(abs(delta[j])),name+"_worst_node":model["node_ids"][indices[j]//3],
                    name+"_worst_axis":"XYZ"[indices[j]%3]})
    j=int(np.argmax(abs(N-endpoint_N)))
    out.update(axial_max_abs_N=float(abs(N[j]-endpoint_N[j])),axial_worst_member=model["member_ids"][j])
    return out


def diagnostics(model, combos):
    if set(combos)!={f"C{i:02d}" for i in range(1,25)}:
        raise ValueError("diagnostic_coverage")
    net=np.column_stack([sol["N"] for sol in combos.values()])
    keys=list(combos)
    z=combos["C02"]["u"][2::3]
    if not np.isfinite(net).all() or not np.isfinite(z).all():
        raise ValueError("nonfinite_diagnostics")
    support=set(model["fixed"]//3)
    slim=model["L"]/model["radius"]
    rows=[]
    for i,member in enumerate(model["member_ids"]):
        a,b=model["edges"][i]
        near=a in support or b in support
        low,high=int(np.argmin(net[i])),int(np.argmax(net[i]))
        compress,tension=bool(net[i,low]<0),bool(net[i,high]>0)
        tensile_limit=250 if near else 300
        rows.append(dict(member_id=member,role=model["roles"][i],effective_length_m=float(model["L"][i]),
                         nominal_gyration_radius_m=float(model["radius"][i]),slenderness=float(slim[i]),
                         min_N=float(net[i,low]),max_N=float(net[i,high]),min_case=keys[low],max_case=keys[high],
                         compression_reference=180,tension_reference=tensile_limit,
                         exceeds_compression_reference=bool(slim[i]>180) if compress else None,
                         exceeds_tension_reference=bool(slim[i]>tensile_limit) if tension else None,
                         near_support=near,mixed=compress and tension,tensile=tension,compressive=compress))
    short=float(np.ptp(model["xyz"][:,:2],axis=0).min())
    j=int(np.argmax(abs(z)))
    return dict(members=rows,deflection=dict(case="C02",node_id=model["node_ids"][j],
                max_abs_z_m=float(abs(z[j])),signed_z_m=float(z[j]),B_m=short,reference_m=short/250.,
                exceeds_reference=bool(abs(z[j])>short/250.),scope="synthetic_diagnostic_only"))


def support_probe(model):
    free,fixed=int(model["free"][0]),int(model["fixed"][0])
    F=np.zeros((model["xyz"].size,3))
    F[free]=[1,1,2]
    F[fixed]=[0,1,1]
    c=np.array([3.,2.,1.])
    rhs=dict(base=F@c,all_null=F@(c+[1,1,-1]),free_null=F@(c+[-1,1,0]))
    result=solve(model,rhs)
    checks={k:check(model,rhs[k],v) for k,v in result.items()}
    delta=np.zeros(len(F))
    delta[fixed]=-1
    errors={}
    for variant in ("all_null","free_null"):
        for channel in ("u","N","R"):
            expect=delta if channel=="R" and variant=="free_null" else 0.
            errors[variant+"_"+channel]=float(np.linalg.norm(result[variant][channel]-result["base"][channel]-expect))
    return dict(free_dof=free,fixed_dof=fixed,fixture_matrix_N=[[1,1,2],[0,1,1]],rhs_count=3,
                reaction_delta_N=float(result["free_null"]["R"][fixed]-result["base"]["R"][fixed]),
                checks=checks,errors=errors,passed=all(c["passed"] for c in checks.values()) and
                all(v<=(1e-12 if k.endswith("_u") else 1e-9) for k,v in errors.items()))


def _component_fixture(case):
    # One inclined 2 m by 1 m panel cut at its middle, with a restrained corner.
    xyz=np.array([[-1.,-.5,.25],[-1.,.5,.5],[1.,-.5,.25],[1.,.5,.5]])
    model=dict(xyz=xyz,edges=np.array([[0,1],[0,2],[1,3],[2,3]]),node_ids=list("1234"),
               rho=np.full(4,7850.),Aweight=np.full(4,.001),L=np.array([np.hypot(1,.25),2,2,np.hypot(1,.25)]),
               Lchar=2.,fixed=np.arange(3))
    grid=[dict(id=str(i+1),layer="upper",i=i//2,j=i%2) for i in range(4)]
    surface={"parameters":dict(ax_m=2.,ay_m=1.,Lx_m=2.,Ly_m=1.)}
    record={"l1":{"surface":surface},"node_grid":grid}
    seat=dict(m=1,n=1)
    parts,_,_ = load_rules._integration(model,record,seat,False)
    reference,regions,_ = load_rules._integration(model,record,seat,True)
    target={"normal":("W+X","suction"),"corner":("Lr","roof_live"),"ball":("D","ball_weight"),
            "double":("D","bare_member_weight"),"unit":("S_full","snow"),
            "both":("D","roof_dead_surface_force"),"half":("S_half","snow")}[case]
    v=parts[target[0]][target[1]]
    details={}
    if case=="normal":
        v*=-1
    elif case=="corner":
        v[:3]=0
    elif case=="ball":
        v[:]=0
    elif case=="double":
        v*=2
    elif case=="unit":
        v*=1000
    elif case=="both":
        v[2]+=10.
        wrong_second_end=reference["D"]["roof_dead_surface_force"].copy()
        wrong_second_end[2]+=10.
        details["both_end_difference_N"]=float(np.linalg.norm(v-wrong_second_end))
        details["changed_constrained_dof"]=2
        assert details["both_end_difference_N"]==0. and 2 in model["fixed"]
    else:
        nodal=v.reshape(-1,3)
        moment=np.cross(xyz,nodal).sum(axis=0)
        # Uniform -600 N/m² over [-1,0] x [-.5,.5]. Exact centroid is (-.5,0).
        details["analytic_force_error_N"]=float(np.linalg.norm(nodal.sum(axis=0)-[0,0,-600]))
        details["analytic_moment_error_Nm"]=float(np.linalg.norm(moment-[0,-300,0]))
        assert max(details.values())<=1e-10
    rows=load_rules._audit(model,parts,reference,regions)
    failures=[r for r in rows if not r["passed"]]
    assert len(rows)==15
    if failures:
        assert len(failures)==1 and (failures[0]["basis"],failures[0]["component"])==target
        assert failures[0]["nodal_rel"]>1e-10
    return dict(actual="load_component_balance" if failures else "pass",target=target,
                failed=failures,extra=details,terms=len(rows))


def _section_fixture(outer,wall):
    try:
        sections.tube([outer],[wall])
    except ValueError as exc:
        return dict(actual=str(exc),outer=outer,wall=wall)
    return dict(actual="pass",outer=outer,wall=wall)


def fixture_cases():
    cases={"D-FE-"+key.upper():(desc,"pass" if key=="half" else "load_component_balance",
                               partial(_component_fixture,key)) for key,desc in (
                               ("normal","反向风吸力"),("corner","漏角点屋面活载"),
                               ("ball","漏节点球重量"),("double","裸杆重复自重"),
                               ("unit","雪载放大1000倍"),("both","两端同错约束点外力10 N"),
                               ("half","斜面半雪裁剪重心合力矩"))}
    cases["D-FE-THICK"]=("零壁厚","invalid_tube",partial(_section_fixture,.159,0.))
    cases["D-FE-INNER"]=("零内径","invalid_tube",partial(_section_fixture,.1,.05))
    regressions=kin.fixture_cases()
    for i,desc,code in ((1,"旧平卡六约束翘曲","mechanism_or_nonpositive_stiffness"),
                        (2,"整排多锁竖向","support_dof_mismatch"),
                        (3,"稀疏零小根与多个大正根","mechanism_or_nonpositive_stiffness"),
                        (5,"稀疏不收敛","eigensolver_nonconvergence"),
                        (6,"不对称刚度","stiffness_not_symmetric"),
                        (7,"最小最大根比等号","mechanism_or_nonpositive_stiffness"),
                        (8,"条件数越界","spectrum_review_required"),
                        (9,"条件数等号","pass"),
                        (12,"错误特征对","spectral_residual_exceeded"),
                        (13,"漏低端","spectrum_low_endpoint_unresolved"),
                        (14,"漏高端","spectrum_high_endpoint_unresolved")):
        cases[f"D-FE-KIN-{i:02d}"]=(desc,code,regressions[f"C-KIN-{i:02d}"])
    return cases
