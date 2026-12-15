"""SI nodal force integration. Independent reference uses wedge complements on cut triangles."""
import numpy as np

from ..p2_schema.load_space import load_rank_diagnostics, analyze_projection

BASIS = ("D","Lr","W+X","W-X","W+Y","W-Y","S_half","S_full")
WIND = {k:np.array(v,dtype=float) for k,v in zip(BASIS[2:6], ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0)))}
G = np.array([0.,0.,-9.81])


def _clip(x):
    """Sutherland-Hodgman in the original barycentric triangle; integrate by centroid fans."""
    bary = np.eye(3)
    polygon = []
    for j in range(3):
        i = j-1
        if (x[i] < 0 < x[j]) or (x[j] < 0 < x[i]):
            t=x[i]/(x[i]-x[j])
            polygon.append((1-t)*bary[i]+t*bary[j])
        if x[j] <= 0:
            polygon.append(bary[j])
    out = np.zeros(3)
    for j in range(1,len(polygon)-1):
        a,b,c=polygon[0],polygon[j],polygon[j+1]
        area_ratio=abs((b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]))
        out += area_ratio*(a+b+c)/3.
    return out


def _wedge(x):
    # A cut makes either a single corner wedge or its complement.
    order = np.argsort(x)
    inverted = x[order[1]]<=0
    p,j,k = order[::-1] if inverted else order
    u = x[p]/(x[p]-x[j])
    v = x[p]/(x[p]-x[k])
    integrals = np.empty(3)
    integrals[p] = (3.-u-v)*u*v/3.
    integrals[j] = u*u*v/3.
    integrals[k] = v*v*u/3.
    return (1./3.-integrals) if inverted else integrals


def _surface(xyz, tri, independent):
    nodes=xyz[tri]
    e1,e2=nodes[:,1]-nodes[:,0],nodes[:,2]-nodes[:,0]
    if independent:
        # 2x2 minors of the chart Jacobian, independent of the normal kernel.
        a,b,c=e1.T
        d,e,f=e2.T
        area_vector=.5*np.column_stack((b*f-c*e, c*d-a*f, a*e-b*d))
    else:
        area_vector=np.cross(e1,e2)/2.
    actual=np.linalg.norm(area_vector,axis=1)
    projected=area_vector[:,2]
    if not np.isfinite(actual).all() or np.any(projected<=0):
        raise ValueError("invalid_top_orientation")
    x=nodes[:,:,0]
    coeff=np.zeros((len(tri),3))
    whole=np.max(x, axis=1)<=0
    coeff[whole,:] = 1./3.
    for t in np.flatnonzero((np.min(x,axis=1)<0)&~whole):
        coeff[t]=(_wedge if independent else _clip)(x[t])
    if np.min(coeff)<-16*np.finfo(float).eps or np.max(coeff.sum(1))>1.+16*np.finfo(float).eps:
        raise ValueError("invalid_clip_integral")
    return nodes,projected,actual,area_vector/actual[:,None],coeff


def _faces(model, record, seat, independent):
    if independent:
        # Reconstruct addresses using the coordinate lattice and upper-node label set.
        p = record["l1"]["surface"]["parameters"]
        hi = {n["id"] for n in record["node_grid"] if n["layer"]=="upper"}
        lookup = {(round((x+p["Lx_m"]/2)/p["ax_m"]),round((y+p["Ly_m"]/2)/p["ay_m"])):idx
                  for idx,(x,y,_) in enumerate(model["xyz"]) if model["node_ids"][idx] in hi}
    else:
        indices={k:i for i,k in enumerate(model["node_ids"])}
        lookup={(n["i"],n["j"]):indices[n["id"]] for n in record["node_grid"] if n["layer"]=="upper"}
    all_faces=[]
    for i in range(seat["m"]):
        for j in range(seat["n"]):
            ll,lr,ur,ul=lookup[i,j],lookup[i+1,j],lookup[i+1,j+1],lookup[i,j+1]
            all_faces.extend(((ll,lr,ur),(ll,ur,ul)))
    return np.asarray(all_faces,dtype=int)


def _integration(model, record, seat, independent):
    xyz, edge = model["xyz"], model["edges"]
    tri=_faces(model,record,seat,independent)
    nodes,projected,actual,normal,coeff = _surface(xyz,tri,independent)
    count=len(xyz)
    parts={case:{} for case in BASIS}
    regions={}
    def scatter(ids, contribution):
        if independent:
            return np.column_stack([np.bincount(ids.ravel(),weights=contribution[...,k].ravel(),minlength=count)
                                    for k in range(3)])
        values=np.zeros_like(xyz)
        np.add.at(values,ids.ravel(),contribution.reshape(-1,3))
        return values

    def save(case,key,values,locations,local,area=0.,kind="nodal"):
        parts[case][key]=values.ravel()
        regions[case,key]=dict(force=local.sum(axis=0),moment=np.cross(locations,local).sum(axis=0),
                               area_m2=float(area),kind=kind)
    mass=model["rho"]*model["Aweight"]*model["L"]
    w=mass[:,None]*G
    beam_weight=scatter(edge,np.repeat(w[:,None,:]*.5,2,axis=1))
    save("D","bare_member_weight",beam_weight,xyz[edge].mean(axis=1),w)
    for key,kg in (("ball_weight",5.),("other_nodal_weight",2.)):
        values=np.tile(G*kg,(count,1))
        save("D",key,values,xyz,values)
    centroid=nodes.mean(axis=1)
    def distribute(case,key,density,area,kind):
        local=area[:,None]*np.asarray(density)
        if case=="S_half":
            portion=coeff.sum(axis=1)
            centers=np.einsum('ti,tij->tj',coeff,nodes)
            valid=portion>0.
            centers[valid]/=portion[valid,None]
            output=scatter(tri,local[:,None,:]*coeff[:,:,None])
            save(case,key,output,centers,local*portion[:,None],area@portion,kind)
        else:
            output=scatter(tri,np.repeat((local/3.)[:,None,:],3,axis=1))
            save(case,key,output,centroid,local,area.sum(),kind)
    distribute("D","roof_dead_surface_force",[0.,0.,-300.],projected,"XY")
    distribute("Lr","roof_live",[0.,0.,-500.],projected,"XY")
    for case,axis in WIND.items():
        distribute(case,"horizontal",250.*axis,actual,"actual")
        distribute(case,"suction",350.*normal,actual,"actual")
    distribute("S_half","snow",[0.,0.,-600.],projected,"XY_x_le_zero")
    distribute("S_full","snow",[0.,0.,-600.],projected,"XY")
    meta = dict(triangles_zero_based=tri,normal=normal,projected_area_m2=projected,
                actual_area_m2=actual,clipped_shape_integrals_per_projected_area=coeff)
    return parts, regions, meta


def _audit(model, parts, oracle, regions):
    xyz=model["xyz"]
    rows=[]
    for case,key in regions:
        ref=oracle[case][key].reshape(-1,3)
        forces=parts[case][key].reshape(-1,3)
        if not np.isfinite(forces).all() or not np.isfinite(ref).all():
            raise ValueError("nonfinite_component")
        region=regions[case,key]
        total=forces.sum(axis=0)
        torque=np.cross(xyz,forces).sum(axis=0)
        den=max(float(np.linalg.norm(ref)),1.)
        scale=float(np.linalg.norm(forces,axis=1).sum())
        denom_F=max(scale,1.)
        denom_M=max(scale*model["Lchar"],1.)
        nodal=np.linalg.norm(forces-ref)/den
        force=np.linalg.norm(total-region["force"])/denom_F
        moment=np.linalg.norm(torque-region["moment"])/denom_M
        bad=int(np.argmax(abs(forces-ref)))
        if not np.isfinite([nodal,force,moment]).all():
            raise ValueError("nonfinite_load_balance")
        rows.append(dict(basis=case,component=key,region=region["kind"],area_m2=region["area_m2"],
                         resultant_N=total.tolist(),reference_resultant_N=region["force"].tolist(),
                         moment_Nm=torque.tolist(),reference_moment_Nm=region["moment"].tolist(),
                         nodal_denom_N=den,S_N=scale,Lchar_m=model["Lchar"],nodal_rel=float(nodal),
                         resultant_rel=float(force),moment_rel=float(moment),
                         max_abs_N=float(np.max(abs(forces-ref))),worst_id=model["node_ids"][bad//3],
                         worst_axis="XYZ"[bad%3],passed=bool(max(nodal,force,moment)<=1e-10)))
    return rows


def closed_form_reference(record, seat, coupled_member=None, d=0.):
    """Third route for the fixed D lattice. No production pressure constants or clipper.

    On each rectangular XY cell the half-snow boundary cuts at local x=q. Integrating
    each affine shape function over 0<=x<=q gives (a,b,b) and (c,a,c), expressed as
    fractions of the full projected triangle. Surface slopes give the wind area vector.
    """
    geom = record["l1"]
    ids = geom["node_ids"]
    positions = {k:i for i,k in enumerate(ids)}
    xyz = np.asarray(geom["xyz_m"], dtype=float)
    top = {(r["i"],r["j"]):positions[r["id"]] for r in record["node_grid"] if r["layer"]=="upper"}
    lattice = np.array([[top[i,j] for j in range(seat["n"]+1)] for i in range(seat["m"]+1)])
    lo, right, hi, left = (v.ravel() for v in (lattice[:-1,:-1], lattice[1:,:-1],
                                                  lattice[1:,1:], lattice[:-1,1:]))
    a0, a1, a2, a3 = (xyz[k] for k in (lo, right, hi, left))
    dx = a1[:,0]-a0[:,0]
    dy = a3[:,1]-a0[:,1]
    if not (np.all(dx>0) and np.all(dy>0) and np.array_equal(a0[:,1], a1[:,1])
            and np.array_equal(a0[:,0], a3[:,0]) and np.array_equal(a2[:,1], a3[:,1])
            and np.array_equal(a2[:,0], a1[:,0])):
        raise ValueError("closed_form_requires_xy_grid")
    tri = np.column_stack((lo,right,hi,lo,hi,left)).reshape(-1,3)
    sx = np.column_stack(((a1[:,2]-a0[:,2])/dx, (a2[:,2]-a3[:,2])/dx)).ravel()
    sy = np.column_stack(((a2[:,2]-a1[:,2])/dy, (a3[:,2]-a0[:,2])/dy)).ravel()
    projected = np.repeat(dx*dy*.5, 2)
    vectors = np.column_stack((-sx*projected, -sy*projected, projected))
    area = projected*np.sqrt(1.+sx*sx+sy*sy)
    q = np.clip(-a0[:,0]/dx, 0., 1.)
    a,b,c = q*q-2*q**3/3., q**3/3., (1.-(1.-q)**3)/3.
    clipped = np.column_stack((a,b,b,c,a,c)).reshape(-1,3)
    meta = dict(triangles_zero_based=tri, normal=vectors/area[:,None], projected_area_m2=projected,
                actual_area_m2=area, clipped_shape_integrals_per_projected_area=clipped)
    members = geom["members"]
    edges = np.array([[positions[i] for i in row["ends"]] for row in members])
    upper = set(top.values())
    web = np.array([(i in upper) != (j in upper) for i,j in edges])
    length = np.linalg.norm(xyz[edges[:,0]]-xyz[edges[:,1]],axis=1)
    sec = np.pi*np.where(web,.004*(.114-.004),.006*(.159-.006))
    if coupled_member is not None:
        sec[[row["id"] for row in members].index(coupled_member)] *= 1.-d
    weights = -9.81*7850.*sec*length
    ref, regions = {}, {}

    def add(case, component, nodes, contributions, kind="nodal", surface=0.):
        table = np.zeros_like(xyz)
        for k in range(nodes.shape[1]):
            np.add.at(table, nodes[:,k], contributions[:,k])
        ref.setdefault(case,{})[component] = table.ravel()
        regions[case,component] = dict(kind=kind,area_m2=float(surface),
            force=contributions.sum(axis=(0,1)),moment=np.cross(xyz[nodes], contributions).sum(axis=(0,1)))

    down = np.array([0.,0.,1.])
    add("D","bare_member_weight",edges, weights[:,None,None]*np.ones((1,2,1))*down/2.)
    for name,mass in (("ball_weight",5.),("other_nodal_weight",2.)):
        add("D",name,np.arange(len(ids))[:,None],np.tile(-9.81*mass*down,(len(ids),1,1)))
    for case,part,rate in (("D","roof_dead_surface_force",-300.),("Lr","roof_live",-500.),
                           ("S_full","snow",-600.),("S_half","snow",-600.)):
        half = case=="S_half"
        coeff = clipped if half else np.full(tri.shape,1./3.)
        nodal_areas = projected[:,None]*coeff
        add(case,part,tri,nodal_areas[:,:,None]*down*rate,"XY_x_le_zero" if half else "XY",nodal_areas.sum())
    for case,axis,pressure in (("W+X",0,250.),("W-X",0,-250.),("W+Y",1,250.),("W-Y",1,-250.)):
        horizontal = np.zeros_like(vectors)
        horizontal[:,axis] = area*pressure
        for part,f in (("horizontal",horizontal),("suction",350.*vectors)):
            add(case,part,tri,np.repeat(f[:,None,:]/3.,3,axis=1),"actual",area.sum())
    return ref,regions,meta


def check_closed_form(model, record, seat, parts, surface):
    """Check the live assembly against the independent formula before any solve."""
    reference,regions,meta = closed_form_reference(record,seat,
        model["member"] if model["mode"]=="G" else None,model["d"])
    if any(not np.array_equal(surface[k],v) if k=="triangles_zero_based" else
           not np.allclose(surface[k],v,rtol=1e-10,atol=1e-10) for k,v in meta.items()):
        raise ValueError("analytic_surface_mismatch")
    rows = _audit(model,parts,reference,regions)
    if len(rows)!=15 or not all(r["passed"] for r in rows):
        raise ValueError("analytic_load_component_balance")
    return max(max(r["nodal_rel"],r["resultant_rel"],r["moment_rel"]) for r in rows)



def assemble(model, record, seat):
    parts,_,meta = _integration(model,record,seat,model["independent"])
    oracle,regions,_ = _integration(model,record,seat,not model["independent"])
    rows = _audit(model,parts,oracle,regions)
    if len(rows)!=15 or not all(row["passed"] for row in rows):
        raise ValueError("load_component_balance")
    span=np.ptp(model["xyz"],axis=0)
    plan=float(span[0]*span[1])
    if any(abs(row["area_m2"]/plan-(.5 if row["basis"]=="S_half" else 1.))>1e-10
           for row in rows if row["region"].startswith("XY")):
        raise ValueError("surface_area_mismatch")
    model["checks"]["closed_form_max_error"] = check_closed_form(model,record,seat,parts,meta)
    model.update(parts=parts,forces={k:sum(p.values()) for k,p in parts.items()},
                 load_balance=rows,geometric_loads=meta)
    basis=np.column_stack(tuple(model["forces"].values()))
    model["checks"].update(full_rank=load_rank_diagnostics(basis),
                           free_rank=load_rank_diagnostics(basis[model["free"]]),
                           max_load_error=max(max(r["nodal_rel"],r["resultant_rel"],r["moment_rel"]) for r in rows))


def ood(model, record):
    """Try each maintenance force once. The tested vector never enters the basis."""
    if model["mode"]!="H":
        raise ValueError("maintenance_requires_healthy")
    basis=np.column_stack([model["forces"][k] for k in BASIS])
    free=np.zeros(len(basis),dtype=bool)
    free[model["free"]]=True
    ids={key:i for i,key in enumerate(model["node_ids"])}
    p=record["l1"]["surface"]["parameters"]
    candidates=sorted((n["i"],n["j"],n["id"]) for n in record["node_grid"] if
                      n["layer"]=="upper" and 0<n["i"]<p["m"] and 0<n["j"]<p["n"])
    ledger=[]
    for i,j,key in candidates:
        index=3*ids[key]+2
        if not free[index]:
            continue
        candidate=np.zeros(len(free))
        candidate[index]=-1000.
        metrics=analyze_projection(basis,free,candidate,independent_source=True,max_columns=8)
        ledger.append(dict(i=i,j=j,node_id=key,dof=index,passed=metrics["decision"]=="novel",**metrics))
        if ledger[-1]["passed"]:
            return candidate,ledger
        if metrics["decision"].startswith("isolate"):
            break
    error=ValueError("maintenance_unresolved")
    error.ledger=ledger
    raise error
