"""Gate D exact one-to-one restraint checks and conditional reaction symmetries."""
import numpy as np
from ..p2_geometry.pilot_kinematics import _supports


def restraints(model, record, seat):
    ids, xyz = model["node_ids"], model["xyz"]
    fixed, mismatch, detail = _supports(ids, xyz, seat, record["supports"])
    if mismatch:
        raise ValueError("support_dof_mismatch")
    grid = {n["id"]: (n["layer"], n["i"], n["j"]) for n in record["node_grid"]}
    cells = {loc: index for index, key in enumerate(ids) for loc in [grid[key]]}
    if len(cells) != len(ids):
        raise ValueError("grid_duplicate")
    mask = np.zeros_like(xyz, dtype=bool)
    family, m, n = seat["family"], seat["m"], seat["n"]
    for (layer,i,j), index in cells.items():
        if layer != "upper":
            continue
        xend,yend = i in (0,m), j in (0,n)
        if family=="C1":
            mask[index] = (i==j==0, yend, yend)
        else:
            corner = xend and yend
            mask[index] = (corner,corner,corner or (family=="C2" and (xend or yend)))
    if not np.array_equal(fixed, np.flatnonzero(mask.ravel())):
        raise ValueError("support_grid_mismatch")
    free = np.flatnonzero(~mask.ravel())
    model.update(fixed=fixed,free=free,supports=detail)
    model["symmetries"] = _symmetries(model, cells, mask, m, n)


def _symmetries(model, cells, mask, m, n):
    # Test the rectangular-plan isometries on the 3D coordinates, pinned supports,
    # connectivity and active E, A. Do not assume a diagonal quadrature is mirror invariant.
    edges,xyz = model["edges"],model["xyz"]
    by_edge = {tuple(sorted(e)):j for j,e in enumerate(edges)}
    span = float(np.ptp(xyz,axis=0).max())
    physical = []
    for swap in ([False,True] if m==n else [False]):
        for sx,sy in ((1,1),(1,-1),(-1,1),(-1,-1)):
            if not swap and sx==sy==1:
                continue
            axes = [1,0,2] if swap else [0,1,2]
            sign = np.array([sx,sy,1])
            perm = np.empty(len(xyz),dtype=int)
            for (layer,i,j), original in cells.items():
                shift=int(layer=="lower")
                x,y = (j,i) if swap else (i,j)
                loc=(layer, x if sx>0 else m-shift-x, y if sy>0 else n-shift-y)
                perm[original]=cells[loc]
            if not np.array_equal(mask[perm],mask[:,axes]):
                continue
            if np.max(abs(xyz[perm]-xyz[:,axes]*sign)) > 128*np.finfo(float).eps*span:
                continue
            bars = np.array([by_edge.get(tuple(sorted(k)),-1) for k in perm[edges]])
            if np.any(bars < 0) or any(not np.array_equal(model[key],model[key][bars]) for key in ("E","A")):
                continue
            physical.append((perm,axes,sign))
    return physical


def reaction_symmetry(model, F, R):
    applied, reaction = F.reshape(-1,3), R.reshape(-1,3)
    rows=[]
    for perm,axes,sign in model.get("symmetries",()):
        error=float(np.linalg.norm(applied[perm]-applied[:,axes]*sign)/max(np.linalg.norm(applied),1.))
        if error > 128*np.finfo(float).eps:
            continue
        delta = reaction[perm]-reaction[:,axes]*sign
        rows.append(dict(axes=axes,sign=sign.tolist(),load_rel=error,
                         R_rel=float(np.linalg.norm(delta)/max(np.linalg.norm(reaction),1.))))
    return rows
