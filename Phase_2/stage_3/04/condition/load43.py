"""04.3. Rebuild full nodal forces from nominal SI fields, independently of support masks.

C06 = D + 0.75 Lr + 0.45 W(+X). S350 covers the left 35% of the X span.
Roof, live and snow act on plan area. Wind uses oriented and true facet area.
The returned audit contains dimensionless errors only. No response or H__ field is used.
"""
import numpy as np
from numpy.linalg import norm


def _lattice(xyz, edge, roles):
    """Infer the upper rectangular grid from physical coordinates and chord edges."""
    top = edge[roles == 'upper_chord']
    up = np.unique(top)
    x, i = np.unique(xyz[up, 0], return_inverse=True)
    y, j = np.unique(xyz[up, 1], return_inverse=True)
    assert len(x) * len(y) == len(up) and min(len(x), len(y)) > 2
    mat = np.full((len(x), len(y)), -1)
    mat[i, j] = up
    assert (mat >= 0).all()
    for axis in (x, y):
        d = np.diff(axis)
        assert d.min() > 0 and np.ptp(d) < 1e-12 * d.mean()
    step = np.zeros((len(xyz), 2), int)
    step[up] = np.column_stack((i, j))
    assert (np.abs(step[top[:, 0]] - step[top[:, 1]]).sum(axis=1) == 1).all()
    assert len(np.unique(np.sort(top, axis=1), axis=0)) == len(top) == 2*mat.size-len(x)-len(y)
    return mat, x, y


def _snow_integral(points, cut):
    """Physical X clipping, then exact integration of linear shapes over a polygon fan."""
    level = points[:, 0] - cut
    if level.min() >= 0:
        return np.zeros(3)
    basis = np.eye(3)
    poly = []
    for b in range(3):
        a = b-1
        if (level[a] < 0) != (level[b] < 0):
            frac = level[a] / (level[a]-level[b])
            poly.append(basis[a] + frac * (basis[b]-basis[a]))
        if level[b] < 0:
            poly.append(basis[b])
    integ = np.zeros(3)
    for k in range(1, len(poly)-1):
        bary = np.stack((poly[0], poly[k], poly[k+1]))
        a, b, c = bary @ points[:, :2]
        s, v = b-a, c-a
        area = (s[0]*v[1] - s[1]*v[0]) / 2
        assert area >= -1e-12
        integ += area * bary.mean(axis=0)
    return integ


def rebuild(t, x):
    if not __debug__:
        raise RuntimeError('04.3 requires enabled assertions')
    xyz = np.asarray(x['xyz_m'], dtype=np.float64)
    edge = np.asarray(x['connectivity'])
    assert len(xyz) == len(set(x['node_ids'])) and np.isfinite(xyz).all()
    assert edge.shape[1] == 2 and edge.min() >= 0 and edge.max() < len(xyz)
    assert np.array_equal(np.sort(np.r_[x['free'], x['fixed']]), np.arange(xyz.size))
    mat, xs, ys = _lattice(xyz, edge, np.asarray(x['member_role']))
    m, n = len(xs)-1, len(ys)-1
    span = np.array((np.ptp(xs), np.ptp(ys)))
    area = span.prod()
    cut = xs[0] + .35 * span[0]
    assert len(edge) == 8*m*n
    checks = {}

    def audit(label, f, ref, moment):
        scale = norm(ref, axis=1).sum()
        assert scale > 0
        checks[label+'_node_rel'] = float(norm(f-ref)/norm(ref))
        checks[label+'_force_scaled'] = float(norm(f.sum(0)-ref.sum(0))/scale)
        checks[label+'_moment_scaled'] = float(norm(np.cross(xyz, f).sum(0)-moment)/(scale*span.max()))

    # Half of each member mass at either end. Independent mass uses measured lengths.
    gravity = x['gravity_m_s2']
    assert np.array_equal(gravity, [0., 0., -9.81])
    assert np.all(x['ball_mass_kg'] == 5.) and np.all(x['other_mass_kg'] == 2.)
    rho, section = x['density_kg_m3'], x['area_m2']
    assert np.all(rho == 7850.) and np.all(section > 0.) and np.all(x['E_Pa'] > 0.)
    mass = x['length_m'] * rho * section
    lump = np.bincount(edge.ravel(), np.repeat(mass/2, 2), minlength=len(xyz))
    bars = lump[:, None] * gravity
    joints = (x['ball_mass_kg'] + x['other_mass_kg'])[:, None] * gravity
    lengths = norm(xyz[edge[:, 1]]-xyz[edge[:, 0]], axis=1)
    assert lengths.min() > 0
    checks['length_rel'] = float(np.max(np.abs(x['length_m']/lengths-1)))
    line = (rho * section * lengths)[:, None] * gravity
    refbar = np.zeros_like(xyz)
    for ends in edge.T:
        np.add.at(refbar, ends, line/2)
    mbar = np.cross(xyz[edge].mean(axis=1), line).sum(0)
    refjoint = np.tile(7.*gravity, (len(xyz), 1))
    mjoint = np.cross(xyz, refjoint).sum(0)
    audit('bars', bars, refbar, mbar)
    audit('joints', joints, refjoint, mjoint)

    # Fixed diagonal 00--11. Similar corner triangles give the exact snow shape integrals.
    i, j = np.indices((m, n)).reshape(2, -1)
    a, b, c, d = mat[i,j], mat[i+1,j], mat[i+1,j+1], mat[i,j+1]
    faces = np.column_stack((a, b, c, a, c, d)).reshape(-1, 3)
    v = xyz[faces]
    av = np.cross(v[:,1]-v[:,0], v[:,2]-v[:,0]) / 2
    assert av[:,2].min() > 0
    checks['plan_area_rel'] = float(abs(av[:,2].sum()/area-1))
    q = np.clip(.35*m-i, 0., 1.)
    r = 1.-q
    w = np.empty_like(av)
    w[::2] = (q*q)[:,None] * np.column_stack((1-2*q/3, q/3, q/3))
    w[1::2] = 1/3 - (r*r)[:,None] * np.column_stack((r/3, 1-2*r/3, r/3))
    assert w.min() >= -1e-14 and w.max() <= 1/3+1e-14

    def distribute(facet, weights):
        f = np.zeros_like(xyz)
        np.add.at(f, faces.ravel(), (weights[:,:,None]*facet[:,None,:]).reshape(-1,3))
        return f

    vertical = av[:,2,None] * np.array([0., 0., -1.])
    full = np.full_like(w, 1/3)
    roof = distribute(300.*vertical, full)
    live = distribute(500.*vertical, full)
    wind = distribute(350.*av + 250.*norm(av, axis=1)[:,None]*np.array([1.,0.,0.]), full)
    snow = distribute(600.*vertical, w)

    # Traverse cells separately. Build area vectors via dz/dx and dz/dy on each plane.
    # Integrate clipped snow in physical coordinates, independent of the grid fraction.
    refwind, down, refsnow = (np.zeros_like(xyz) for _ in range(3))
    mwind, mdown = np.zeros(3), np.zeros(3)
    for h in range(m):
        for k in range(n):
            ll, lr, ur, ul = mat[h,k], mat[h+1,k], mat[h+1,k+1], mat[h,k+1]
            dx, dy = xs[h+1]-xs[h], ys[k+1]-ys[k]
            da = dx*dy/2
            z0, z1, z2, z3 = xyz[[ll,lr,ur,ul], 2]
            for ids, zx, zy in (([ll,lr,ur], z1-z0, z2-z1), ([ll,ur,ul], z2-z3, z3-z0)):
                pts = xyz[ids]
                slope = np.array([-zx/dx, -zy/dy, 1.])
                fw = 350.*da*slope
                fw[0] += 250.*da*norm(slope)
                refwind[ids] += fw/3
                down[ids,2] -= da/3
                refsnow[ids,2] -= 600.*_snow_integral(pts, cut)
                center = pts.mean(axis=0)
                mwind += np.cross(center, fw)
                mdown += np.cross(center, [0., 0., -da])
    audit('roof', roof, 300.*down, 300.*mdown)
    audit('live', live, 500.*down, 500.*mdown)
    audit('wind', wind, refwind, mwind)
    weight = -600.*.35*area
    center = [(xs[0]+cut)/2, (ys[0]+ys[-1])/2, 0.]
    checks['S350_area_rel'] = float(abs(snow[:,2].sum()/weight-1))
    audit('S350', snow, refsnow, np.cross(center, [0.,0.,weight]))
    c06 = bars + joints + roof + .75*live + .45*wind
    audit('C06', c06, refbar+refjoint+675.*down+.45*refwind, mbar+mjoint+675.*mdown+.45*mwind)
    for metric in ('node_rel', 'force_scaled', 'moment_scaled'):
        checks[metric] = max(v for k, v in checks.items() if k.endswith('_'+metric))
    assert all(np.isfinite(v) and v < 1e-10 for v in checks.values()), (t, checks)
    return np.stack((c06.ravel(), snow.ravel())), checks
