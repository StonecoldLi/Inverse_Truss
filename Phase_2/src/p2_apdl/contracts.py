"""D storage boundary. Keep distribution, held-out cases and access capabilities separate."""
from collections import defaultdict
from copy import deepcopy
import json

import numpy as np

from ..p2_schema import schema, schema_forces as sf
from ..p2_schema.gate_guard import GateError
from ..p2_mechanics import loads, sections
from .plan import BASE, ctl, dump, key, require, read_table, fingerprint
from .records import array_record, read_record, save_arrays


def sha(path):
    return fingerprint(path)["sha256"].lower()


def surface_binding(model, path):
    """Use ordered triangles, not a single orientation vector, for suction."""
    from .plan import plain
    g = model["geometry"]
    with np.load(path, allow_pickle=False) as z:
        tri, normals = z["triangles_zero_based"], z["normal"]
        ref = loads._faces(dict(xyz=np.asarray(g["l1"]["xyz_m"]), node_ids=g["l1"]["node_ids"]),
                           g, model["seat"], True)
        require(np.array_equal(ref, tri), "face_order")
        a, b, c = np.asarray(g["l1"]["xyz_m"])[tri].transpose(1,0,2)
        v = np.cross(b-a, c-a)
        n = v / np.linalg.norm(v, axis=1)[:,None]
        require(np.all(n[:,2] > 0) and np.max(np.abs(n-normals)) <= 1e-12, "face_normal")
        return dict(file_sha256=sha(path), count=len(tri), normals_sha256=schema.digest(plain(normals)),
                    face_order_sha256=schema.digest(plain(tri)), index="triangles_zero_based",
                    field="normal", orientation="upward unit normals in XYZ, per ordered triangle")


def localize(l3, l4, surface):
    """Derive new content hashes. Never repurpose the joint ID for a partial load set."""
    require("ood_loads" not in l3 and not any(x["case_id"]=="OOD" for x in l4["labels"]), "held_out_case")
    l3.pop("ood_ids", None)
    l3["surface_binding"] = surface
    for basis in l3["bases"]:
        for component in basis["components"]:
            if not component["self_weight"]:
                component.update(normal_role="global_up_reference_only",
                                 normal_field=l3["geometry_integration_ref"]+"#normal",
                                 force_direction=("face_normal" if component["physical_source"]=="suction"
                                      else "horizontal_"+basis["id"][1:] if basis["id"].startswith("W")
                                      else "global_-Z"))
    l3["hash_semantics"] = dict(combos="nominal coefficient product",
                direct="actual_F.force_sha256 with node_order_sha256, C06 uses direct_C06_actual")
    l3["load_set_id"] = l4["load_set_id"] = sf.load_set_identity(l3)


def holdout(l3, loads_ood, labels_ood):
    require(len(loads_ood)==len(labels_ood)==1 and loads_ood[0]["id"]==labels_ood[0]["case_id"]=="OOD",
            "holdout_denominator")
    p = dict(geometry_id=l3["geometry_id"], mech_config_id=l3["mech_config_id"], state_id=l3["state_id"],
             in_dist_load_set_id=l3["load_set_id"], ood_loads=loads_ood)
    ident = schema.digest(p)
    return p | dict(ood_load_set_id=ident), dict(ood_load_set_id=ident, labels=labels_ood)


def check_case(label, row, model, arrays, expected, validation, binding):
    case = row["case_id"]
    order = model["node_ids"]
    constraints = {(s["node_id"],s["axis"]) for s in model["supports"]}
    coords = [[node,ax] for node in order for ax in "XYZ"]
    mask = np.array([tuple(k) in constraints for k in coords])
    inv = {"u":[k for k in coords if tuple(k) not in constraints],
           "N":model["member_ids"],"R":[k for k in coords if tuple(k) in constraints]}
    fields = ("geometry_id","mech_config_id","state_id","case_type","case_id","solver_id","solve_source")
    require(list(expected)==[label[k] for k in fields]==json.loads(row["key"]), "case_key")
    require(label["raw_output_ref"]==binding and row["response_path"]==binding["path"], "case_source")
    require(validation["passed"] is True and label["status"]=="verified" and
            label["validation"]=={"maximum":validation["maximum"]}, "validation_source")
    F = arrays[case+"_F"]
    fp = schema.force_fingerprint(order, F.reshape(-1,3))
    require(fp==label["actual_F"]=={k:row[k] for k in sf.FORCE_KEYS}, "actual_force_order")
    channels = label["channels"]
    require(len(channels)==3 and {r["name"] for r in channels}==set(inv), "channel_set")
    for ch in channels:
        k = ch["name"]
        require(ch["index"]==inv[k], "channel_order")
        require(ch["units"]==("m" if k=="u" else "N"), "channel_units")
        raw = arrays[case+"_"+k]
        require(raw.dtype==np.dtype("<f8") and raw.shape==(len(inv[k]) if k=="N" else len(coords),)
                and np.isfinite(raw).all(), "channel_raw")
        vals = raw if k=="N" else raw[mask if k=="R" else ~mask]
        require(np.array_equal(ch["values"],vals), "channel_values")
    return fp


def reject(rows, case, expected, fn):
    try:
        fn()
    except GateError as exc:
        require(str(exc)==expected, "unexpected_rejection "+str(exc))
        rows.append(dict(case_id=case, expected=expected, actual=str(exc), passed=True))
        return
    raise GateError("missed_negative "+case)


def corruptions(rows, label, inputs):
    for code, reason in (("drop_N","channel_set"), ("index_swap","channel_order"), ("unit","channel_units"),
                         ("replace_value","channel_values"), ("swap_force_nodes","actual_force_order")):
        test = deepcopy(label)
        args = list(inputs)
        ch = next(r for r in test["channels"] if r["name"]=="N")
        if code=="drop_N":
            test["channels"].remove(ch)
        elif code=="index_swap":
            ch["index"][:2] = ch["index"][:2][::-1]
        elif code=="unit":
            ch["units"] = "kN"
        elif code=="replace_value":
            ch["values"][0] += 1.
        else:
            case = args[0]["case_id"]
            force = args[2][case+"_F"].copy().reshape(-1,3)
            j = int(np.flatnonzero(np.any(force!=force[0], axis=1))[0])
            force[[0,j]] = force[[j,0]]
            args[2] = dict(args[2]) | {case+"_F":force.ravel()}
        reject(rows, code, reason, lambda:check_case(test,*args))


def external_truth(model, st):
    g, seat = model["geometry"], model["seat"]
    b = st["damage"][0] if st["damage"] else {}
    mode = ("H" if not b else "M" if b["mechanism"]=="axial_modulus_loss" else
            "G" if st["self_weight_mode"]=="coupled_self_weight" else "A")
    prop = sections.properties(g,seat,mode,b.get("member_id"),b.get("d",0.),True)
    parts, regions, _ = loads._integration(prop,g,seat,True)
    external = {}
    for base, pieces in parts.items():
        for part, force in pieces.items():
            if part not in sf.WEIGHT_PARTS:
                region = regions[base,part]["kind"]
                external.setdefault(base,{})[part] = {region:force.reshape(-1,3)}
    return dict(external_forces_N=external,response_evidence={})


def local_state(folder, tag, model, surface):
    """Deserialize from a distribution-only tree. No directory traversal or holdout input."""
    p = folder/"states"/tag
    l3 = read_record(p/"l3.json.gz")
    l4 = read_record(p/"l4.json.gz")
    state = ctl.read_json(p/"state.json")
    require(not set(l3).intersection({"ood_ids","ood_loads"}) and
            l3["load_set_id"]==l4["load_set_id"]==sf.load_set_identity(l3), "in_dist_identity")
    require(l3.get("surface_binding")==surface and all(
        x.get("normal_role")=="global_up_reference_only" and
        x["normal_field"]==l3["geometry_integration_ref"]+"#normal" and
        (x["physical_source"]!="suction" or x["force_direction"]=="face_normal")
        for b in l3["bases"] for x in b["components"] if not x["self_weight"]), "surface_binding")
    g, nominal = model["geometry"], model["nominal"]
    truth = external_truth(model,state)
    rawsha = sha(p/"responses.npz")
    checksha = sha(p/"checks.json")
    checks = ctl.read_json(p/"checks.json")
    with np.load(p/"responses.npz",allow_pickle=False) as z:
        names = {x["case_id"] for x in l4["labels"]}
        require(names==set(checks) and "OOD" not in names and set(z.files)==
                {k+"_"+q for k in names for q in ("F","u","N","R")}, "in_dist_payload")
        for x in l4["labels"]:
            k = x["case_id"]
            ident = key(l3["geometry_id"],l3["mech_config_id"],state,k)
            ref = dict(path=f"states/{tag}/responses.npz",sha256=rawsha)
            log = dict(path=f"states/{tag}/checks.json",sha256=checksha)
            row = dict(case_id=k,key=json.dumps(ident),response_path=ref["path"],**x["actual_F"])
            fp = check_case(x,row,nominal,z,ident,checks[k],ref)
            if k=="C06":
                require(fp==l3["direct_C06_actual"],"C06_actual")
            else:
                require(all(fp[f]==x[f] for f in sf.FORCE_KEYS),"basis_actual")
            truth["response_evidence"][ident] = dict(passed=True,raw_output=ref,validation=log,
                                                       record_sha256=schema.digest(x))
    rec = dict(l0=g["l0"],l1=g["l1"],l2=nominal|dict(states=[state]),l3=l3,l4=l4)
    result = schema.validate_record(rec,"verified_response",truth)
    require(result["response_eligible"] and len(result["response_keys"])==len(names), "local_schema")
    return l3, l4



def read_c06(folder, purpose, allow_sha256, tag, *, targets=False):
    """Only fetch a physically separated C06 payload by an explicitly pinned allowlist."""
    require(purpose in ("T","V","B","R","single"), "scope")
    base = folder/"c06"/purpose
    manifest = base/"allowed.json"
    ctl.check_path(manifest)
    require(sha(manifest)==allow_sha256, "allowlist_binding")
    rows = ctl.read_json(manifest)
    require(tag in rows and tag.isascii() and tag.replace("_","").isalnum(), "forbidden_state")
    part = "targets" if targets else "inputs"
    src = folder/"c06"/"payload"/tag/(part+".npz")
    ctl.check_path(src)
    require(sha(src)==rows[tag][part], "payload_binding")
    with np.load(src, allow_pickle=False) as z:
        names = {"u","N"} if targets else {"xyz_m","connectivity","member_role","supports","E_Pa","nu",
            "density_kg_m3","outer_diameter_m","wall_m","area_m2","continuous_damage","actual_force_N"}
        require(set(z.files)==names and len(z.files)==len(names), "payload_domain")
        return {k:z[k] for k in names}


def write_c06(folder, tag, model, st, raw):
    p = folder/"c06"/"payload"/tag
    m = model["nominal"]
    g = model["geometry"]["l1"]
    nodes = {s:i for i,s in enumerate(m["node_ids"])}
    fixed = np.zeros((len(nodes),3),bool)
    for r in m["supports"]:
        fixed[nodes[r["node_id"]],"XYZ".index(r["axis"])] = True
    damage = np.zeros(len(m["member_ids"]))
    for d in st["damage"]:
        require(d["mechanism"]=="axial_modulus_loss" and d["d"]==.25, "core_mechanism")
        damage[m["member_ids"].index(d["member_id"])] = d["d"]
    with np.load(raw,allow_pickle=False) as z:
        X = dict(xyz_m=np.array(g["xyz_m"]), connectivity=np.array([[nodes[k] for k in e["ends"]] for e in g["members"]]),
            member_role=np.array([("upper_chord","lower_chord","web").index(e["role"]) for e in g["members"]]),
            supports=fixed,continuous_damage=damage,actual_force_N=z["C06_F"].reshape(-1,3),
            **{k:np.array(m[k]) for k in ("E_Pa","nu","density_kg_m3","outer_diameter_m","wall_m","area_m2")})
        Y = dict(u=z["C06_u"][~fixed.ravel()],N=z["C06_N"])
    save_arrays(p/"inputs.npz",**X)
    save_arrays(p/"targets.npz",**Y)
    for name, expected in (("inputs",X),("targets",Y)):
        with np.load(p/(name+".npz"),allow_pickle=False) as z:
            require(set(z.files)==set(expected) and all(np.array_equal(z[k],v) for k,v in expected.items()),
                    "payload_roundtrip")
    return {k:sha(p/(k+".npz")) for k in ("inputs","targets")}


def access_check(folder, access, rows, single):
    require(not (folder/"ood_eval").exists(), "distribution_only")
    access["single"] = {k:access["T"][k] for k in single}
    result = []
    seen = {}
    for role,n in (("T",48),("V",24),("B",24),("R",48),("single",2)):
        require(len(access[role])==n, "scope_count "+role)
        path = folder/"c06"/role/"allowed.json"
        dump(path,access[role])
        pin = sha(path)
        for tag in access[role]:
            x = read_c06(folder,role,pin,tag)
            y = read_c06(folder,role,pin,tag,targets=True)
            require(len(y["u"])==int((~x["supports"]).sum()) and y["N"].shape==x["continuous_damage"].shape,
                    "scope_shapes")
            if role!="single":
                require(tag not in seen, "role_overlap")
                seen[tag] = role
        result.append(dict(scope=role,states=n,allowed_sha256=pin,path=path.relative_to(folder).as_posix(),
                           pairs=(n*3//4 if role!="single" else 1),passed=True))
    for bad in (next(iter(access["V"])), "s00_G_1_2500", "s00_M_1_1000","../ood_eval/s00_H", "OOD"):
        reject(rows,"T_denies_"+bad,"forbidden_state",lambda:read_c06(folder,"T",result[0]["allowed_sha256"],bad))
    reject(rows,"T_denies_V_pointer","allowlist_binding",lambda:read_c06(folder,"T",result[1]["allowed_sha256"],"s00_H"))
    return result


def audit(root,out,tick=lambda _:None):
    """Only this offline audit may read both branches. Rebuild no response by solving."""
    folder = out/"in_dist"
    grouped = defaultdict(list)
    for row in read_table(root/"direct_manifest.csv"):
        grouped[row["tag"]].append(row)
    plan = ctl.read_json(root/"expected_locked.json")
    wanted = {tuple(r) for r in plan["main"]}
    require(len(wanted)==len(plan["main"])==626-plan["overlap"], "planned_keys")
    pairs = read_table(root/"damaged_pairs_manifest.csv")
    pool = {tuple(json.loads(r[f+"_key"])):r["role"] for r in pairs for f in ("damaged","healthy")}
    require(len(pool)==144, "core_states")
    single = {"s00_H",f"s00_M_{plan['anchor']}_2500"}
    models, surfaces, access = {}, {}, defaultdict(dict)
    results, isolates, mapping, controls, diagnostics = [],[],[],[],[]
    old_breaks = 0
    actual = set()
    for index, (tag, group) in enumerate(sorted(grouped.items())):
        seat = group[0]["seat"]
        if seat not in models:
            for suffix in (".json.gz","_surfaces.npz"):
                src = root/"models"/(seat+suffix)
                ctl.write(folder/"models"/src.name,src.read_bytes())
            models[seat] = read_record(folder/"models"/(seat+".json.gz"))
            surfaces[seat] = surface_binding(models[seat],folder/"models"/(seat+"_surfaces.npz"))
        model = models[seat]
        m, surface = model["nominal"], surfaces[seat]
        p = root/"states"/tag
        st = ctl.read_json(p/"state.json")
        l3,l4 = (read_record(p/(k+".json.gz")) for k in ("l3","l4"))
        old_id = l3["load_set_id"]
        require(old_id==l4["load_set_id"] and l3["geometry_integration_ref"]=="models/"+seat+"_surfaces.npz",
                "original_sources")
        healthy = tag.endswith("_H")
        if healthy:
            old_breaks += int(sf.load_set_identity(l3)!=old_id)
            o3,o4 = (read_record(root/"ood_eval"/(tag+"_"+k+".json.gz")) for k in ("l3","l4"))
            require(sf.load_set_identity(l3|{"ood_loads":o3})==old_id, "joint_identity")
        else:
            require(sf.load_set_identity(l3)==old_id,"original_identity")
            o3,o4 = [],[]
        labels = {v["case_id"]:v for v in l4["labels"]+o4}
        require(set(labels)=={r["case_id"] for r in group} and len(labels)==len(group)==len(l4["labels"])+len(o4),
                "source_coverage")
        log = ctl.read_json(p/"checks.json")["static"]
        require(set(log)==set(labels),"log_keys")
        val = dict(path=f"states/{tag}/checks.json",sha256=sha(p/"checks.json"))
        dst = folder/"states"/tag
        dump(dst/"state.json",st)
        dump(dst/"checks.json",{k:v for k,v in log.items() if k!="OOD"})
        ctl.write(dst/"responses.npz",(p/"responses.npz").read_bytes())
        raw_refs = {False:dict(path=f"states/{tag}/responses.npz",sha256=sha(p/"responses.npz"))}
        if healthy:
            raw_refs[True] = dict(path=f"ood_eval/{tag}.npz",sha256=sha(root/"ood_eval"/(tag+".npz")))
        localize(l3,l4,surface)
        bases = {b["id"]:np.asarray(b["actual_force_N"]) for b in l3["bases"]}
        c06 = bases["D"]+.75*bases["Lr"]+.45*bases["W+X"]
        for r in group:
            k = r["case_id"]
            label = labels[k]
            ident = key(m["geometry_id"],m["mech_config_id"],st,k)
            require(ident in wanted and ident not in actual and label["validation_ref"]==val,"source_key")
            actual.add(ident)
            raw = raw_refs[k=="OOD"]
            with np.load(root/raw["path"],allow_pickle=False) as z:
                args = (r,m,z,ident,log[k],raw)
                fp = check_case(label,*args)
                if tag=="s00_H" and k=="D":
                    corruptions(controls,label,args)
                if k=="C06":
                    F = z["C06_F"].reshape(-1,3)
                    diff = np.abs(c06-F)
                    require(fp==l3["direct_C06_actual"] and np.linalg.norm(diff)/max(1.,np.linalg.norm(F))<=1e-10,
                            "force_combination")
                    diagnostics.append(dict(tag=tag,nominal=label["force_sha256"],actual=fp["force_sha256"],
                            node_order=fp["node_order_sha256"],max_abs_N=float(diff.max()),passed=True))
                    if ident in pool:
                        require(pool[ident]==r["role"], "supervision_role")
                        access[r["role"]][tag] = write_c06(folder,tag,model,st,p/"responses.npz")
                if k=="OOD":
                    require(set(z.files)=={"OOD_"+q for q in ("u","N","R","F")} and
                            np.array_equal(z["OOD_F"].reshape(-1,3),o3[0]["actual_force_N"]) and
                            all(o3[0][f]==label[f]==fp[f] for f in sf.FORCE_KEYS),"holdout_force")
                    expected = np.zeros((len(m["node_ids"]),3))
                    node = next(n["id"] for n in model["geometry"]["node_grid"] if n["i"]==n["j"]==1 and n["layer"]=="upper")
                    expected[m["node_ids"].index(node),2] = -1000.
                    require(np.array_equal(expected,o3[0]["actual_force_N"]),"maintenance_force")
                    free = sf.load_binding(l3,{(s["node_id"],s["axis"]) for s in m["supports"]})[1]
                    projection = sf.analyze_projection(np.column_stack([bases[b].ravel() for b in BASE]),free,
                                expected.ravel(),independent_source=True,known_old_combo=False)
                    require(projection["decision"]=="novel" and all(abs(projection[v]-o3[0]["projection"][v])<=1e-12
                            for v in ("eta","eta_raw")), "holdout_projection")
                    s3,s4 = holdout(l3,o3,o4)
                    for nm,value in (("l3",s3),("l4",s4)):
                        dest = out/"ood_eval"/(tag+"_"+nm+".json.gz")
                        array_record(dest,value)
                        require(read_record(dest)==value,"ood_roundtrip")
                    isolates.append(dict(tag=tag,ood_load_set_id=s3["ood_load_set_id"],in_dist_id=l3["load_set_id"],
                        eta=projection["eta"],eta_raw=projection["eta_raw"],passed=True))
                else:
                    label["validation_ref"] = val|dict(sha256=sha(dst/"checks.json"))
                results.append(dict(tag=tag,key=ident,case_id=k,scope="holdout" if k=="OOD" else "in_dist",
                                    channels=3,max_abs=0,**fp,passed=True))
        array_record(dst/"l3.json.gz",l3)
        array_record(dst/"l4.json.gz",l4)
        local_state(folder,tag,model,surface)
        if tag=="s00_H":
            reject(controls,"wrong_face_reference","surface_binding",
                   lambda:local_state(folder,tag,model,surface|{"normals_sha256":"0"*64}))
        mapping.append(dict(tag=tag,seat=seat,original_id=old_id,in_dist_load_set_id=l3["load_set_id"],
                     faces_sha256=surface["face_order_sha256"],normals_sha256=surface["normals_sha256"],
                     surface_file_sha256=surface["file_sha256"],local_keys=len(l4["labels"]),passed=True))
        if index%48==0:
            tick(tag)
    require(actual==wanted and len(grouped)==len(diagnostics)==298 and len(isolates)==len(surfaces)==36,
            "serialization_denominators")
    scopes = access_check(folder,access,controls,single)
    for name, rows in (("serialized",results),("identities",mapping),("holdout",isolates),
                       ("c06_force",diagnostics),("scopes",scopes),("contract_controls",controls)):
        ctl.table(out/(name+".csv"),rows)
    minimum = min(isolates,key=lambda x:x["eta_raw"])
    return dict(passed=True,checks=len(results),channels=len(results)*3,states=len(mapping),healthy=len(isolates),
                old_healthy_identity_failures=old_breaks, in_dist=len(results)-len(isolates),controls=len(controls),
                min_eta=min(r["eta"] for r in isolates),min_raw=minimum["eta_raw"],min_raw_tag=minimum["tag"],
                raw_00=next(r["eta_raw"] for r in isolates if r["tag"]=="s00_H"),
                nominal_hash_differences=sum(r["nominal"]!=r["actual"] for r in diagnostics),
                max_load_diff_N=max(r["max_abs_N"] for r in diagnostics),c06_states=len(pool))
