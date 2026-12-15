"""P2.2-A §4.5. Two-point tangent truth and independent two-step directional differences."""
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .. import pilot as ctl
from ..p2_schema.gate_guard import fingerprint

POINTS = (0., .10)
STEPS = (.001, .0005)
VALUES = (0., .0005, .001, .002, .099, .0995, .10, .1005, .101)


def _direction(model, member, mode):
    """The derivative direction is separate from the current damage table, also at d=0."""
    target = model["member_ids"].index(member)
    e_a_prime = np.zeros_like(model["A"], dtype=float)
    e_a_prime[target] = -model["E0"][target]*model["A0"][target]
    f_prime = np.zeros(model["xyz"].size)
    if mode == "G":
        # C06 has unit dead-load coefficient. Area loss removes only the bare rod weight.
        nominal_mass = model["rho"][target]*model["A0"][target]*model["L"][target]
        f_prime[model["edges"][target]*3+2] = 9.81*nominal_mass/2.
    elif mode != "M":
        raise ValueError("unexpected_direction")
    return e_a_prime/model["L"],f_prime


def _tangent(model, sol, member, mode, *, fault=None):
    t=perf_counter()
    b,free=model["B"],model["free"]
    k_prime, f_prime=_direction(model,member,mode)
    if fault=="missing_load":
        if not np.linalg.norm(f_prime[free])>0.:
            raise ValueError("degenerate_load_fixture")
        f_prime*=0.
    if fault=="empty_direction":
        k_prime*=0.
    extension=b@sol["u"]
    axial_direct=k_prime*extension
    k_prime_u=b.T@axial_direct
    rhs=f_prime-k_prime_u
    du=np.zeros_like(sol["u"],dtype=float)
    kff=model["K"][free][:,free].tocsc()
    du[free]=splu(kff).solve(rhs[free])
    residual=float(np.linalg.norm((kff@du[free])-rhs[free])/max(np.linalg.norm(rhs[free]),1e-12))
    if fault=="missing_axial":
        if not np.linalg.norm(axial_direct)>0.:
            raise ValueError("degenerate_axial_fixture")
        axial_direct=np.zeros_like(axial_direct)
    axial_displacement=(model["A"]*model["E"]/model["L"])*(b@du)
    dN=axial_displacement+axial_direct
    values=dict(u=du[free],N=dN,u_full=du,free=free,k_prime=k_prime,f_prime=f_prime,
                k_prime_u=k_prime_u,rhs=rhs,axial_displacement=axial_displacement,axial_direct=axial_direct)
    if not np.isfinite(residual) or not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("nonfinite_tangent")
    if residual>1e-10 or np.any(du[model["fixed"]]!=0.):
        raise ValueError("tangent_balance")
    extra=dict(tangent_balance=residual,tangent_fixed_m=float(np.linalg.norm(du[model["fixed"]])),
               free_load_derivative_N=float(np.linalg.norm(f_prime[free])),
               direct_axial_derivative_N=float(np.linalg.norm(axial_direct)),tangent_wall_s=perf_counter()-t)
    return values,extra


def _difference(series, point, h, first_order=False):
    if point==0.:
        delta=series[h]-series[0.]
        if first_order:
            return delta/h
        # Factored to minimize cancellation. Equal to (-3 y0 + 4 yh - y2h)/(2h).
        return (4.*delta-(series[2.*h]-series[0.]))/(2.*h)
    if point!=.10:
        raise ValueError("unknown_gradient_point")
    return (series[round(point+h,4)]-series[round(point-h,4)])/(2.*h)


def _compare(series, point, derivative, tau, *, first_order=False):
    derivative_norm=float(np.linalg.norm(derivative))
    denom=max(derivative_norm, tau/.10)
    rows=[]
    vectors={}
    for h in STEPS:
        vector=_difference(series,point,h,first_order)
        delta=abs(vector-derivative)
        norm=float(np.linalg.norm(delta))
        error=norm/denom
        if not np.isfinite([error,derivative_norm,denom,tau,norm]).all():
            raise ValueError("nonfinite_gradient_metric")
        rows.append(dict(point=point,h=h,error=error,l2=norm,denominator=denom,
                         tangent_norm=derivative_norm,tau=tau,max_abs=float(delta.max()),
                         worst_index=int(delta.argmax())))
        vectors[h]=vector
    limit=max(.8*rows[0]["error"],1e-7)
    good=rows[1]["error"]<=1e-5 and rows[1]["error"]<=limit
    for r in rows:
        r.update(fine_limit=1e-5,convergence_limit=limit,passed=bool(good),
                 e_coarse=rows[0]["error"],e_fine=rows[1]["error"])
    return rows,vectors


def _physical_inputs(models,solutions):
    if set(models)!=set(VALUES) or set(solutions)!=set(VALUES):
        raise ValueError("gradient_coverage")
    ref=models[0.]
    target=models[.10]
    mode,member=target["mode"],target["member"]
    if mode not in ("M","G") or member not in ref["member_ids"]:
        raise ValueError("gradient_target")
    k=ref["member_ids"].index(member)
    for d in VALUES:
        model=models[d]
        if not (model["d"]==d and model["mode"]==(mode if d else "H") and
                model["member"]==(member if d else None) and
                model["member_ids"]==ref["member_ids"] and model["node_ids"]==ref["node_ids"] and
                model["seat_id"]==ref["seat_id"] and np.array_equal(model["free"],ref["free"]) and
                np.array_equal(model["edges"],ref["edges"]) and np.array_equal(model["xyz"],ref["xyz"])):
            raise ValueError("gradient_registration")
        E,A=ref["E0"].copy(),ref["A0"].copy()
        (E if mode=="M" else A)[k]*=1.-d
        if not (np.array_equal(E,model["E"]) and np.array_equal(A,model["A"]) and
                np.array_equal(A,model["Aweight"])):
            raise ValueError("gradient_effective_properties")
        if solutions[d]["u"].size!=ref["xyz"].size or solutions[d]["N"].size!=len(ref["edges"]):
            raise ValueError("gradient_shape")
    return mode,member,k


def check_source(supplied, archived, tag):
    """A shape-compatible center substitution can leave centered differences intact."""
    for q in ("u", "N", "R", "F"):
        if q not in supplied or q not in archived or not np.array_equal(supplied[q], archived[q]):
            raise ValueError(f"gradient_source_{q}:{tag}")


def _registered_sources(models, solutions, folder):
    from ..p2_apdl import plan, records
    root = Path(folder).parent.parent
    for d in VALUES:
        m = models[d]
        row = records.read_record(root/"models"/(m["seat_id"]+".json.gz"))
        cfg = row["nominal"]
        state = plan.state(cfg["mech_config_id"], m["mode"], m["member"], d)
        path = root/"states"/m["tag"]
        if ctl.read_json(path/"state.json") != state:
            raise ValueError("gradient_source_state")
        expected = plan.key(cfg["geometry_id"], cfg["mech_config_id"], state, "C06")
        l4 = records.read_record(path/"l4.json.gz")
        labels = [r for r in l4["labels"] if r["case_id"] == "C06"]
        fields = ("geometry_id","mech_config_id","state_id","case_type","case_id","solver_id","solve_source")
        F = sum(records.components(m).values())
        if (len(labels) != 1 or tuple(labels[0][f] for f in fields) != expected or
                labels[0]["actual_F"] != records.fp(m, F)):
            raise ValueError("gradient_source_binding")
        with np.load(path/"responses.npz", allow_pickle=False) as raw:
            check_source(solutions[d] | {"F":F}, {q:raw["C06_"+q] for q in ("u","N","R","F")}, m["tag"])


def evaluate(models,solutions,folder):
    """Persist two tangent systems and eight estimates for one registered C06 direction."""
    mode,member,index=_physical_inputs(models,solutions)
    _registered_sources(models, solutions, folder)
    ref=models[0.]
    folder=Path(folder)
    ctl.check_path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    series={"u":{d:sol["u"][ref["free"]] for d,sol in solutions.items()},
            "N":{d:sol["N"] for d,sol in solutions.items()}}
    tau={q:max(floor,.001*float(np.linalg.norm(series[q][0.]))) for q,floor in (("u",1e-6),("N",10.))}
    delta={q:float(np.linalg.norm(values[.10]-values[0.])) for q,values in series.items()}
    strong={q:delta[q]>tau[q] for q in series}
    result=[]
    for point in POINTS:
        tangent,detail=_tangent(models[point],solutions[point],member,mode)
        out=folder/("point_0.npz" if point==0. else "point_10.npz")
        saved=dict(tangent)
        entries=[]
        for q in ("u","N"):
            rows,vectors=_compare(series[q],point,tangent[q],tau[q])
            for label,h in zip(("coarse","fine"),STEPS,strict=True):
                saved[f"fd_{q}_{label}"]=vectors[h]
            for row in rows:
                j=row["worst_index"]
                if q=="u":
                    dof=int(ref["free"][j])
                    worst=ref["node_ids"][dof//3]+"."+"XYZ"[dof%3]
                else:
                    worst=ref["member_ids"][j]
                row.update(channel=q,units="m" if q=="u" else "N",worst_id=worst,strong=strong[q],
                           dual=all(strong.values()),delta_at_010=delta[q],
                           rhs_count=int(not entries),member_id=member,member_role=ref["roles"][index],
                           seat_id=ref["seat_id"],mode=mode,load_id="C06",
                           stencil="right_second_order" if point==0. else "centered",
                           **detail)
                entries.append(row)
        with out.open("xb") as stream:
            np.savez_compressed(stream,**saved)
        relative=out.resolve().relative_to(ctl.ROOT).as_posix()
        sha=fingerprint(out)["sha256"]
        for row in entries:
            row.update(output_ref=relative,output_sha256=sha)
        result.extend(entries)
    return result


def _fixture(fault):
    # One vertical member. Its lower node is restrained and the only free DOF is top Z.
    # k=1000 N/m. The healthy applied load is 1000 N after all gravity components.
    # In G, removing d of the bare 100 kg/m unit-length bar adds 490.5*d N at the free node.
    mode="G" if fault=="missing_load" else "M"
    k=1000.
    B=sparse.csr_matrix([[0.,0.,-1.,0.,0.,1.]])
    model=dict(mode="H",damage=[],member=None,xyz=np.array([[0.,0.,0.],[0.,0.,1.]]),
               edges=np.array([[0,1]],int),member_ids=["1"],A=np.ones(1),A0=np.ones(1),
               L=np.ones(1),rho=np.array([100.]),E=np.array([k]),E0=np.array([k]),
               K=(k*(B.T@B)).tocsr(),B=B,free=np.array([5]),fixed=np.arange(5))
    sol=dict(u=np.array([0.,0.,0.,0.,0.,1.]))
    tangent,extra=_tangent(model,sol,"1",mode,fault=fault)
    channel="N" if fault=="missing_axial" else "u"
    values={d:np.array([1000.+(490.5*d if mode=="G" else 0.)]) for d in VALUES}
    if channel=="u":
        values={d:v/(k*(1.-d)) for d,v in values.items()}
    rows,_=_compare(values,0.,tangent[channel],.001 if channel=="u" else 10.,
                    first_order=fault=="first_order")
    if fault=="valid":
        assert abs(rows[0]["error"] - 2.006e-6)<2e-10 and abs(rows[1]["error"]-5.008e-7)<2e-10
        assert tangent["u"][0]==1.
    return dict(actual="accept" if rows[1]["passed"] else "gradient_fine_failure",fault=fault,
                healthy_damage=[],registered_direction=mode,channel=channel,
                derivative=float(tangent[channel][0]),metrics=rows,detail=extra)


def fixture_cases():
    return {"D-GRAD-"+name:(desc,"accept" if key=="valid" else "gradient_fine_failure",partial(_fixture,key))
            for name,key,desc in (("RIGHT","valid","健康空表与独立方向二阶右差"),
                                  ("ORDER","first_order","误用一阶单边差分"),
                                  ("LOAD","missing_load","遗漏联动自由载荷导数"),
                                  ("AXIAL","missing_axial","遗漏目标杆有效刚度对轴力导数"),
                                  ("ZERO","empty_direction","健康处错误清除方向"))}
