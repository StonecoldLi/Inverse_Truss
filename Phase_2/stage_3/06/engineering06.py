"""06.1A engineering metrics from aligned 02 arrays. No I/O, inference or solve."""
import numpy as np


TEMPLATES = tuple(f'C{i:02d}' for i in range(1, 31))
ALLOWED = frozenset(TEMPLATES + ('S350', 'S650', 'W200', 'W400'))


def _envelopes(meta, members, keys, truth, pred, valid):
    """One signed extreme per member and direction. Use all 30 keys or none."""
    if not set(TEMPLATES).issubset(keys):
        return []
    rows = []
    order = [keys.index(k) for k in TEMPLATES]
    # Select first maxima in canonical C01..C30 order, even if the view was permuted.
    complete = bool(valid[order].all())
    for sign, name in ((1, 'tension'), (-1, 'compression')):
        y = sign * truth[order]
        fe = y.max(axis=0)
        fe_ctrl = y.argmax(axis=0)
        tied = y >= fe - np.maximum(1e-6, 1e-8 * np.abs(fe))
        count = tied.sum(axis=0)
        if complete:
            p = sign * pred[order]
            best = p.max(axis=0)
            ctrl = p.argmax(axis=0)
        for j, member in enumerate(members):
            active = bool(fe[j] > 0)
            hit = complete and active and best[j] > 0 and tied[ctrl[j], j]
            rows.append(dict(**meta, sign=name, member_id=member.item(),
                             valid=int(complete), eligible=int(active),
                             FE_N=float(sign * fe[j]), FE_key=TEMPLATES[fe_ctrl[j]],
                             pred_N=float(sign * best[j]) if complete else '',
                             pred_key=TEMPLATES[ctrl[j]] if complete else '',
                             ties=int(count[j]), control_hit=int(hit),
                             abs_error_N=float(abs(best[j] - fe[j])) if complete and active else ''))
    return rows


def collect(x, ids, keys, Y, P, meta):
    """Return per-load peaks, member envelopes and FE-selected critical members.

    Y and P contain (u_free, N, R_fixed) arrays in the same row order as keys.
    SI units. The vertical peak is signed at the absolute maximum of each field
    independently. A control hit requires an active FE sign, a predicted member
    extreme of that sign and a predicted key in the FE tie set. Tolerance in N
    is max(1e-6, 1e-8 * abs(FE extreme)), following 03/score03.py.
    """
    keys = tuple(keys)
    n = len(keys)
    if not n or len(set(keys)) != n or not set(keys) <= ALLOWED:
        raise ValueError('Expected distinct 06.1A keys')
    nodes, members = (np.asarray(ids[k]) for k in ('node_ids', 'member_ids'))
    xyz, bars = x['xyz_m'], x['connectivity']
    free, fixed = x['free'], x['fixed']
    if (nodes.shape != (len(xyz),) or members.shape != (len(bars),) or not len(bars)
            or np.unique(nodes).size != len(nodes) or np.unique(members).size != len(members)
            or not np.array_equal(np.sort(np.r_[free, fixed]), np.arange(xyz.size))):
        raise ValueError('Invalid node, member or DOF index')
    widths = (len(free), len(bars), len(fixed))
    for batch in (Y, P):
        if len(batch) != 3 or any(a.shape != (n, width) for a, width in zip(batch, widths)):
            raise ValueError('Expected aligned u/N/R row batches')
    if not all(np.isfinite(a).all() for a in Y):
        raise ValueError('Nonfinite reference')
    valid = np.logical_and.reduce([np.isfinite(a).all(axis=1) for a in P])
    u = np.zeros((2, n, xyz.size), dtype=np.float64)
    u[0][:, free] = Y[0]
    u[1][:, free] = np.where(valid[:, None], P[0], 0.)
    u = u.reshape(2, n, len(nodes), 3)

    # FE ranking only, stable tie break in archived member order.
    take = max(1, int(np.ceil(.05 * len(bars))))
    crit = np.argsort(-np.abs(Y[1]), axis=1, kind='stable')[:, :take]
    i, j = bars[crit].transpose(2, 0, 1)
    row = np.arange(n)[:, None]
    du = u[1] - u[0]
    jump = du[row, j] - du[row, i]
    jump_norm = np.linalg.norm(jump, axis=-1)
    length = x['length_m'][crit]
    axis = (xyz[j] - xyz[i]) / length[..., None]
    axial = np.einsum('ijk,ijk->ij', jump, axis)
    stiffness = x['E_Pa'][crit] * x['area_m2'][crit] / length
    projected = stiffness * axial
    peaks, critical = [], []
    for a, key in enumerate(keys):
        ok = bool(valid[a])
        info = dict(**meta, key=key, valid=int(ok))
        r = dict(info, critical_count=take)
        for arm, prefix, forces in ((0, 'FE_', Y[1]), (1, 'pred_', P[1])):
            z = u[arm, a, :, 2]
            force = forces[a]
            for field, values, labels, idx in (
                    ('z', z, nodes, np.abs(z).argmax()),
                    ('tension', force, members, force.argmax()),
                    ('compression', force, members, force.argmin())):
                r[prefix + field] = float(values[idx]) if not arm or ok else ''
                r[prefix + field + '_id'] = labels[idx].item() if not arm or ok else ''
        for field in ('z', 'tension', 'compression'):
            r[field + '_peak_MAE'] = abs(r['pred_' + field] - r['FE_' + field]) if ok else ''
        if ok:
            signed = P[1][a, crit[a]] - Y[1][a, crit[a]]
        r.update(critical_mean_signed=float(signed.mean()) if ok else '',
                 critical_MAE=float(np.abs(signed).mean()) if ok else '',
                 critical_max_abs=float(np.abs(signed).max()) if ok else '')
        peaks.append(r)
        for k, b in enumerate(crit[a]):
            critical.append(dict(**info, rank=k+1, member_id=members[b].item(),
                                 i_node_id=nodes[i[a,k]].item(), j_node_id=nodes[j[a,k]].item(),
                                 FE_N=float(Y[1][a,b]), pred_N=float(P[1][a,b]) if ok else '',
                                 signed_error_N=float(signed[k]) if ok else '',
                                 EA_over_L_N_per_m=float(stiffness[a,k]),
                                 du_error_norm_m=float(jump_norm[a,k]) if ok else '',
                                 axial_error_m=float(axial[a,k]) if ok else '',
                                 projected_error_N=float(projected[a,k]) if ok else ''))
    return peaks, _envelopes(meta, members, keys, Y[1], P[1], valid), critical
