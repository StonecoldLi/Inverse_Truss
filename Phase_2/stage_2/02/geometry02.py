"""Original-order geometry, grid checks and elastic stability. No load response selection."""
from batch02 import *
from Phase_2.src.p2_geometry import geometry_checks as gc, pilot_kinematics as kin
MECH=read(P/"configs/mechanics.json")
def generate(s):
    m,n,f,a=s["m"],s["n"],s["family"],s["a_m"]
    design=pg._plan(m,n,a)
    Lx,Ly=m*a,n*a
    ref=Ly if f!="C2" else math.hypot(Lx,Ly)
    p=dict(m=m,n=n,ax_m=a,ay_m=a,Lx_m=Lx,Ly_m=Ly,h_m=s["h_ratio"]*ref)
    surf=grid.surface_parameters(f,dict(rise_over_reference=s["f_ratio"],depth_designation=s["h_reference"]),p)
    surf.update({k:v for k,v in p.items() if k!="h_m"})
    surf.setdefault("reference_chord_m",None)
    surf.setdefault("radius_m",None)
    upper,lower,bars=grid.topology(m,n)
    nodes,xyz=grid.card_coordinates(f,p,surf,upper,lower)
    ids=[v["id"] for v in nodes]
    src=pg._origin(design,s,"batch1a_grid_1",ids,bars)
    src.update(generator_config_sha256=sha("rules.json"),generator_code_sha256=sha("geometry02.py"),
               geometry_library_sha256=sha(Path(pg.__file__)))
    g=dict(version=schema.VERSION,source_id=src["source_id"],geometry_id=schema.geometry_identity(
        dict(zip(ids,xyz.tolist())),bars),group_id=src["parent_design_id"],node_ids=ids,
        xyz_m=xyz.tolist(),members=bars,surface=dict(family=f,parameters=surf))
    g["canonical_fingerprint"]=pg._fingerprint(g)
    return dict(name=f,seat_id=s["seat_id"],node_grid=nodes,l0=src,l1=g,material=MECH["material"],
         sections=pg._sections(MECH),supports=pg._supports(f,m,n,upper,xyz,MECH["supports"][f]))
def inspect(r,s):
    m,n=s["m"],s["n"]
    g=r["l1"]
    ids=g["node_ids"]
    xyz=np.asarray(g["xyz_m"])
    bars=g["members"]
    index={k:i for i,k in enumerate(ids)}
    addr=gc.expected_grid(m,n)
    need({(t["layer"],t["i"],t["j"]):t["id"] for t in r["node_grid"]}==addr,"address")
    err,rows=gc._topology(ids,xyz,bars,addr,m,n)
    need(not err and len(rows)==len(bars)==8*m*n,"edges:"+str(err))
    need([b["id"] for b in bars]==[str(i+1) for i in range(len(bars))],"bar_order")
    need(pg._actual_scale(len(bars))==s["scale"],"scale")
    src=r["l0"]
    need(src["base_design"]==pg._plan(m,n,s["a_m"]) and src["purpose"]==s["purpose"] and
        src["project_id"]=="design:"+schema.digest(src["base_design"]) and
        g["group_id"]==src["parent_design_id"]=="plan:"+schema.digest(src["base_design"]),"origin")
    schema.validate_record(r,"geometry_only")
    targets,metrics,details=pg._targets(s,s["a_m"],ids,xyz,addr,g["surface"],r["supports"])
    need(not targets,"targets:"+str(targets))
    ix=np.array([[index[i] for i in b["ends"]] for b in bars])
    ang=gc.angular_check(xyz,ix)
    faces,faults=pg._cells(m,n,addr,xyz,index)
    diam=np.array([r["sections"][b["role"]]["outer_diameter_m"] for b in bars])
    margin=pg.clearance(xyz,ix,diam,[b["id"] for b in bars])
    metrics.update(nodes=len(ids),bars=len(bars),checked_edges=len(rows),min_angle_deg=ang["min_angle_deg"],
        below_preferred_pairs=ang["at_or_below_45_deg_pairs"],faces=len(faces),
        min_normal_m=min(c["normal_m"] for c in faces),min_vertical_m=min(c["vertical_m"] for c in faces),
        clearance_pairs=margin["pairs"],retained_pairs=margin["retained"],
        min_clearance_margin_m=margin["minimum_margin"]["margin_m"])
    errors=list(faults)
    if ang["status"]!="pass": errors.append(ang["status"])
    if margin["status"]!="accept": errors.append(margin["status"])
    if metrics["min_vertical_m"]<=.001: errors.append("vertical_depth")
    need(len(faces)==2*m*n,"depth_count")
    return metrics,list(dict.fromkeys(errors))
def screen(s,save_file=True):
    t=prof()
    tag=s["seat_id"]
    r=generate(s)
    path=f"attempts/{tag}_k{s['attempt']:02d}.json.gz"
    if save_file:
        save(path,r)
        r=read(path)
    metrics,err=inspect(r,s)
    geom_time=elapsed(t)
    if not err:
        k=kin.validate(r,s,rng(2401,tag,"spectrum",9,s["attempt"]))
        metrics.update(k["summary"])
        if not k["passed"] or k["summary"]["spectrum_review_required"]:
            err+=k["errors"] or ["spectrum_review_required"]
        if save_file: save(path.replace(".json.gz","_spectrum.json.gz"),k["details"]["spectrum"])
    row=dict(**s,geometry_id=r["l1"]["geometry_id"],parent_design_id=r["l0"]["parent_design_id"],
        project_id=r["l0"]["project_id"],fingerprint=r["l1"]["canonical_fingerprint"],
        path=path,**{k:v for k,v in metrics.items() if k not in s},errors=err,geometry_s=geom_time["wall_s"],
        **elapsed(t))
    if save_file:
        row.update(sha256=sha(path),bytes=(ROOT/path).stat().st_size)
        save(path.replace(".json.gz","_result.json"),row)
    return row
