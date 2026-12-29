"""S3-04 supporting geometry and fixed, within-graph nearest neighbours.

No file access. Input uses physical XYZ axes and zero-based connectivity.
An anchor is any end web, regardless of distance or response. Outcomes are
looked up only after the two control IDs have been selected from geometry.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


TOL = 1e-6  # m
FEATURES = ("length_m", "area_m2", "angle_deg", "near_support_m")
VALUES = ("D", "U_m_per_N", "S5_um")
FLAGS = ("low", "blind_U", "blind_S5")
GROUPS = ("inner_web", "lower_chord")


def describe(g, x):
    """Return member geometry in registry order, followed by a node ledger."""
    xyz = np.asarray(x["xyz_m"], dtype=float)
    n = len(xyz)
    conn = np.asarray(x["connectivity"])
    free, fixed = (np.asarray(x[key]).ravel() for key in ("free", "fixed"))
    if (xyz.shape != (n, 3) or not np.isfinite(xyz).all()
            or conn.ndim != 2 or conn.shape[1] != 2
            or conn.min() < 0 or conn.max() >= n
            or not np.array_equal(np.sort(np.r_[free, fixed]), np.arange(3*n))):
        raise ValueError(f"G{g} invalid coordinates, connectivity or DOF partition")
    fixed_mask = np.zeros(3*n, bool)
    fixed_mask[fixed] = True
    fixed_mask = fixed_mask.reshape(n, 3)
    supported = fixed_mask.any(axis=1)
    seats = np.flatnonzero(supported)
    if not len(seats):
        raise ValueError(f"G{g} no supported DOF")
    # Distances to any restrained node, including partially restrained nodes.
    dist = cdist(xyz, xyz[seats])
    which = np.argmin(dist, axis=1)
    nearest = seats[which]
    gap = dist[np.arange(n), which]
    lo = xyz[:, :2] - xyz[:, :2].min(axis=0)
    hi = xyz[:, :2].max(axis=0) - xyz[:, :2]
    dx, dy = np.minimum(lo, hi).T
    end, edge = dx <= TOL, dy <= TOL
    corner = end & edge
    axes = np.array(list("XYZ"))
    masks = ["".join(axes[row]) or "-" for row in fixed_mask]
    nodes = pd.DataFrame(dict(
        g=g, node0=np.arange(n), node1=np.arange(1, n+1),
        x_m=xyz[:, 0], y_m=xyz[:, 1], z_m=xyz[:, 2],
        x_lo_gap_m=lo[:, 0], x_hi_gap_m=hi[:, 0],
        y_lo_gap_m=lo[:, 1], y_hi_gap_m=hi[:, 1],
        end_x=end, edge_y=edge, corner=corner, support=supported,
        fixed_axes=masks, free_axes=["".join(axes[~row]) or "-" for row in fixed_mask],
        fix_X=fixed_mask[:, 0], fix_Y=fixed_mask[:, 1], fix_Z=fixed_mask[:, 2],
        near_node0=nearest, near_node1=nearest+1, near_support_m=gap,
    ))
    a, b = conn.T
    vec = xyz[b] - xyz[a]
    length = np.linalg.norm(vec, axis=1)
    supplied = np.asarray(x["length_m"]).ravel()
    if ((length <= 0).any() or supplied.shape != length.shape
            or not np.allclose(length, supplied, rtol=1e-7, atol=1e-12)):
        raise ValueError(f"G{g} geometric length discrepancy")
    ux, uy, uz = (vec / length[:, None]).T
    # Acute inclination is independent of endpoint order. Preserve the signed
    # direction cosines separately for the [-u, +u] incidence convention.
    angle = np.rad2deg(np.arctan2(abs(uz), np.hypot(ux, uy)))
    seat = np.where(gap[a] < gap[b], nearest[a], np.where(
        gap[b] < gap[a], nearest[b], np.minimum(nearest[a], nearest[b])))
    masks = np.asarray(masks)
    geom = pd.DataFrame(dict(
        a0=a, a1=a+1, b0=b, b1=b+1, ux=ux, uy=uy, uz=uz, angle_deg=angle,
        xyz_length_error_m=length-supplied, a_x_gap_m=dx[a], b_x_gap_m=dx[b],
        x_gap_m=np.minimum(dx[a], dx[b]), end_x=end[a] | end[b],
        a_fixed=masks[a], b_fixed=masks[b],
        touch_support=supported[a] | supported[b], touch_corner=corner[a] | corner[b],
        touch_supported_corner=(corner[a] & supported[a]) | (corner[b] & supported[b]),
        near_node0=seat, near_node1=seat+1, near_fixed=masks[seat],
        near_support_m=np.minimum(gap[a], gap[b]),
    ))
    return geom, nodes


def _pairs(part, control):
    """Match with replacement. Exact equal distances use lowest member0."""
    anchors = part.loc[part["end_x"] & part["role"].eq("web")]
    if control == "inner_web":
        pool = part.loc[~part["end_x"] & part["role"].eq("web")]
    else:
        pool = part.loc[part["role"].eq("lower_chord")]
    pool = pool.sort_values("member0")
    feats = list(FEATURES)
    all_x = part[feats].to_numpy(dtype=float)
    if not np.isfinite(all_x).all():
        raise ValueError("Missing geometry in matching input")
    scale = all_x.std(axis=0, ddof=0)
    scale[np.ptp(all_x, axis=0) == 0] = 0
    ax = anchors[feats].to_numpy(dtype=float)
    bx = pool[feats].to_numpy(dtype=float)
    rows = []
    for i, anchor in enumerate(anchors.itertuples(index=False)):
        r = dict(g=anchor.g, end_member0=anchor.member0, end_member1=anchor.member1,
                 control=control, pool_n=len(pool), matched=bool(len(pool)),
                 supported=False, control_member0=np.nan, control_member1=np.nan)
        if len(pool):
            dz = np.divide(ax[i]-bx, scale, out=np.zeros_like(bx), where=scale > 0)
            d2 = (dz**2).sum(axis=1)
            j = int(np.argmin(d2))
            linf = np.abs(dz).max(axis=1)
            fits = linf <= .5
            mate = pool.iloc[j]
            r.update(control_member0=mate.member0, control_member1=mate.member1,
                     euclidean_sd=np.sqrt(d2[j]), max_abs_sd=linf[j],
                     ties=int((d2 == d2[j]).sum()), supported=bool(fits[j]),
                     pool_in_caliper=int(fits.sum()))
            for k, name in enumerate(FEATURES):
                r["sd_"+name] = scale[k]
                r["diff_sd_"+name] = dz[j, k]
        for name in FEATURES + VALUES + FLAGS:
            r["end_"+name] = getattr(anchor, name)
            r["control_"+name] = mate[name] if len(pool) else np.nan
        for name in VALUES:
            r["diff_"+name] = r["end_"+name] - r["control_"+name]
        rows.append(r)
    return rows


def _stats(g, control, subset, pairs):
    """Pool by anchor, never treating reused controls as distinct structures."""
    hit = pairs.loc[pairs.matched]
    unique = len(hit[["g", "control_member0"]].drop_duplicates())
    counts = hit.groupby(["g", "control_member0"]).size()
    r = dict(g=g, control=control, subset=subset, anchors=len(pairs),
             matched=len(hit), unmatched=len(pairs)-len(hit),
             supported=int(hit.supported.sum()), outside=int((~hit.supported).sum()),
             unique_controls=unique, reuse_extra=len(hit)-unique,
             max_uses=int(counts.max()) if len(hit) else 0)
    if len(hit):
        r.update(tied=int(hit.ties.gt(1).sum()), no_in_caliper=int(hit.pool_in_caliper.eq(0).sum()),
                 median_distance=hit.euclidean_sd.median(), max_distance=hit.euclidean_sd.max())
        for name in FEATURES:
            r["mean_abs_sd_"+name] = hit["diff_sd_"+name].abs().mean()
        for name in FLAGS:
            complete = hit[["end_"+name, "control_"+name]].notna().all(axis=1)
            r["n_"+name] = int(complete.sum())
            if not complete.any():
                continue
            left = hit.loc[complete, "end_"+name].astype(bool)
            right = hit.loc[complete, "control_"+name].astype(bool)
            r["end_n_"+name] = int(left.sum())
            r["control_n_"+name] = int(right.sum())
            r["end_only_n_"+name] = int((left & ~right).sum())
            r["control_only_n_"+name] = int((~left & right).sum())
        for name in VALUES:
            complete = hit["diff_"+name].notna()
            r["n_"+name] = int(complete.sum())
            if not complete.any():
                continue
            r["end_median_"+name] = hit.loc[complete, "end_"+name].median()
            r["control_median_"+name] = hit.loc[complete, "control_"+name].median()
            r["median_diff_"+name] = hit.loc[complete, "diff_"+name].median()
    return r


def match(members):
    """Return anchor/control records and graph/pool summaries with gap counts."""
    if members.duplicated(["g", "member0"]).any():
        raise ValueError("Duplicate member key")
    rows = []
    for _, part in members.groupby("g", sort=True):
        for group in GROUPS:
            rows.extend(_pairs(part, group))
    pairs = pd.DataFrame(rows) if rows else pd.DataFrame({
        "g": pd.Series(dtype=int), "control": pd.Series(dtype=str),
        "control_member0": pd.Series(dtype=float), "matched": pd.Series(dtype=bool),
        "supported": pd.Series(dtype=bool)})
    pairs["uses"] = pairs.groupby(["g", "control", "control_member0"])["g"].transform("size")
    summary = []
    for g in sorted(members.g.unique()) + ["ALL"]:
        by_g = pairs if g == "ALL" else pairs.loc[pairs.g.eq(g)]
        for control in GROUPS:
            p = by_g.loc[by_g.control.eq(control)]
            for label, subset in (("all", p), ("supported", p.loc[p.supported]),
                                  ("outside", p.loc[p.matched & ~p.supported])):
                summary.append(_stats(g, control, label, subset))
    return pairs, pd.DataFrame(summary)
