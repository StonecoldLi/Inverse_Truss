"""Gate D. Recover nominal properties from section dimensions, then apply one explicit state."""
import numpy as np


def tube(outer, wall):
    outer, wall = np.asarray(outer, np.float64), np.asarray(wall, np.float64)
    inside = outer - 2 * wall
    if not (np.isfinite(outer).all() and np.isfinite(wall).all() and
            np.all(wall > 0) and np.all(inside > 0)):
        raise ValueError("invalid_tube")
    area = np.pi * (outer**2 - inside**2) / 4.0
    radius = np.sqrt(outer**2 + inside**2) / 4.0
    return area, radius


def properties(record, seat, mode, member, d, independent):
    g = record["l1"]
    ids, rows = g["node_ids"], g["members"]
    mids = [row["id"] for row in rows]
    if len(set(mids)) != len(mids) or len(set(ids)) != len(ids):
        raise ValueError("duplicate_ids")
    if mode not in ("H", "M", "A", "G") or (mode == "H" and (member is not None or d != 0)) or (
            mode != "H" and (not 0 < d < 1 or member not in mids)):
        raise ValueError("invalid_state")
    xyz = np.asarray(g["xyz_m"], dtype=np.float64)
    if xyz.shape != (len(ids), 3) or not np.isfinite(xyz).all():
        raise ValueError("invalid_coordinates")
    idmap = {k: i for i, k in enumerate(ids)}
    edges = np.array([[idmap[x] for x in row["ends"]] for row in rows], dtype=np.int64)
    if edges.shape != (len(mids), 2) or len({tuple(sorted(e)) for e in edges}) != len(mids):
        raise ValueError("invalid_edges")
    u, v = edges.T
    delta = xyz[v] - xyz[u]
    L = np.sqrt(np.sum(delta * delta, axis=1))
    if not np.all(np.isfinite(L) & (L > 0)):
        raise ValueError("invalid_length")
    if len(mids) != 8 * seat["m"] * seat["n"]:
        raise ValueError("member_count")
    # Determine the chord layers independently by the exported grid stratification.
    upper = {node["id"] for node in record["node_grid"] if node["layer"] == "upper"}
    if len(upper) != (seat["m"] + 1) * (seat["n"] + 1):
        raise ValueError("upper_nodes")
    roles = [("lower_chord", "web", "upper_chord")[sum(k in upper for k in r["ends"])] for r in rows]
    if roles != [r["role"] for r in rows]:
        raise ValueError("role_mismatch")
    sections = record["sections"]
    if set(sections) != {"upper_chord", "lower_chord", "web"}:
        raise ValueError("section_identity")
    material = record["material"]
    if (material["E_Pa"], material["density_kg_m3"], material["nu"]) != (206e9, 7850., .3):
        raise ValueError("material_mismatch")
    diam = np.asarray([sections[r]["outer_diameter_m"] for r in roles])
    wall = np.asarray([sections[r]["wall_m"] for r in roles])
    web = np.asarray(roles) == "web"
    if not (np.array_equal(diam, np.where(web, .114, .159)) and
            np.array_equal(wall, np.where(web, .004, .006))):
        raise ValueError("section_mismatch")
    if independent:
        # Derive a second time from the endpoint classes, without reading the effective state arrays.
        diam = np.where(web, .114, .159)
        wall = np.where(web, .004, .006)
        # Use exactly the specified Di = Do - 2t to avoid rounding twice.
        inner = diam - (wall + wall)
        A0 = (np.pi / 4.) * (diam * diam - inner * inner)
        radius = .25 * np.sqrt(diam * diam + inner * inner)
        E0 = np.full(len(rows), 206e9)
        rho = np.full(len(rows), 7850.)
    else:
        A0, radius = tube(diam, wall)
        E0 = np.full(len(rows), float(material["E_Pa"]))
        rho = np.full(len(rows), float(material["density_kg_m3"]))
    reported = np.array([sections[r]["area_m2"] for r in roles])
    if not (np.isfinite(A0).all() and np.isfinite(reported).all() and np.all(A0 > 0) and
            np.allclose(reported, A0, atol=0, rtol=1e-12)):
        raise ValueError("section_area")
    target = None if mode == "H" else mids.index(member)
    E, A = E0.copy(), A0.copy()
    if target is not None:
        if mode == "M":
            E[target] *= 1 - d
        else:
            A[target] *= 1 - d
    return dict(node_ids=list(ids), member_ids=mids, roles=roles, xyz=xyz, edges=edges, L=L,
                E0=E0, A0=A0, E=E, A=A, Amass=A.copy(), Aweight=(A if mode=="G" else A0).copy(),
                rho=rho, nu=np.full(len(rows), .3), outer_diameter_m=diam, wall_m=wall,
                direction=delta/L[:,None], radius=radius, mode=mode, member=member, target=target, d=d,
                area_max_abs_error_m2=float(np.max(abs(reported - A0))),
                ball_mass=np.full(len(ids),5.), other_mass=np.full(len(ids),2.),
                mass=rho*A*L, nominal_mass=rho*A0*L, independent=independent)
