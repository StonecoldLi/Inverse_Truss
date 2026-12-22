"""T03-A checks only. All observation derivatives are in mm, before whitening."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import types

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


GATE_SHA = 'a21cc211eda441c7d31f20c6721c6a10a2e7f3a4dd3f19e3fa8d73582b51815c'
LOADS = ('C06', 'W+X')
ROLES = ('upper_chord', 'lower_chord', 'web')
STEPS = (2.e-4, 1.e-4)
RATE = .25


def need(ok, key):
    if not ok:
        raise ValueError(key)


def no_reader(*args, **kwargs):
    raise RuntimeError('historical reader disabled')


def gated_source():
    filename = Path.cwd().parents[2] / 'Phase_2/stage_2/05/gate.py'
    data = filename.read_bytes()
    need(hashlib.sha256(data).hexdigest() == GATE_SHA, 'gate.py source drift')
    # Use the original FE code, with neither historical config nor data readers.
    stub = types.ModuleType('records05')
    stub.ROOT = None
    stub.CONFIG = {'methods': ['FE']}
    stub.need, stub.sha, stub.load = need, no_reader, no_reader
    stub.json, stub.np = json, np
    gate = types.ModuleType('p3_gate_check')
    prev = sys.modules.get('records05')
    sys.modules['records05'] = stub
    try:
        exec(compile(data, str(filename), 'exec'), gate.__dict__)
    finally:
        if prev is not None:
            sys.modules['records05'] = prev
        else:
            del sys.modules['records05']
    return gate


def model_input(gate, x, fixed, free):
    values = {k: x[k] for k in gate.FIELDS if k not in gate.LOADS}
    # The legacy constructor requires nine slots. No other load is imported.
    values.update({k: np.zeros_like(x['force'][0]) for k in gate.LOADS})
    values[gate.HD] = x['force'][0]
    values['H__basis__W+X_F'] = x['force'][1]
    values.update(fixed=fixed, free=free)
    return values


class Unstable(Exception):
    pass


def support_rank(xyz, fixed):
    # Sample the six rigid-body fields on constrained displacement components.
    xyz = xyz - xyz.mean(axis=0)
    xyz = xyz / np.linalg.norm(xyz, axis=1).max()
    rigid = np.column_stack([np.tile(np.eye(3), (len(xyz), 1))] +
                            [np.cross(axis, xyz).ravel() for axis in np.eye(3)])
    return int(np.linalg.matrix_rank(rigid[fixed])) if len(fixed) else 0


class Direct:
    """Rebuild from 6x6 bar blocks. No registry template or gate matrix is used."""
    def __init__(self, x, fixed):
        self.fixed = fixed
        if support_rank(x['xyz_m'], fixed) < 6:
            raise Unstable('unrestrained_rigid_mode')
        nd = x['xyz_m'].size
        self.free = np.setdiff1d(np.arange(nd), fixed)
        self.z = 3 * x['pick'] + 2
        need(np.isin(self.z, self.free).all(), 'Z response constrained')
        i, j = x['connectivity'].T
        edge = x['xyz_m'][j] - x['xyz_m'][i]
        length = np.linalg.norm(edge, axis=1)
        self.k = (x['area_m2'] * x['E_Pa']) / length
        r = edge / length[:, None]
        self.dir = np.hstack([-r, r])
        self.blocks = self.k[:, None, None] * (self.dir[:, :, None] * self.dir[:, None, :])
        self.slots = (3 * x['connectivity'][:, :, None] + np.arange(3)).reshape(-1, 6)
        self.rc = (np.repeat(self.slots, 6, axis=1).ravel(), np.tile(self.slots, (1, 6)).ravel())
        self.nd = nd
        self.load = x['force'].reshape(2, -1).T[self.free]
        self.balance = 0.
        self.count = 0
        self.pivot = np.inf

    def solve(self, bar=None, d=0., check=False):
        block = self.blocks.copy()
        if bar is not None:
            block[bar] *= (1. - d)
        K = sparse.coo_matrix((block.ravel(), self.rc), shape=(self.nd, self.nd)).tocsc()
        K = K[self.free][:, self.free].tocsc()
        if check:
            if not (K.diagonal() > 0).all():
                raise Unstable('nonpositive diagonal')
            S = sparse.diags(K.diagonal()**(-.5))
            scaled = (S @ K @ S).tocsc()
            ld = splu(scaled, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0,
                      options={'SymmetricMode': True, 'Equil': False})
            self.pivot = float(np.min(ld.U.diagonal()))
            if not np.array_equal(ld.perm_r, ld.perm_c) or not self.pivot > 1.e-10:
                raise Unstable('weak symmetric pivot')
        fac = splu(K)
        self.count += 1
        full = np.zeros((self.nd, 2))
        full[self.free] = fac.solve(self.load)
        residual = np.linalg.norm(K @ full[self.free] - self.load, axis=0)
        balance = residual / np.maximum(np.linalg.norm(self.load, axis=0), 1.e-12)
        need(np.all(balance < 1.e-9), 'direct force imbalance')
        self.balance = max(self.balance, float(balance.max()))
        self.fac = fac
        return 1000. * full[self.z], full

    def scaled(self, j, h):
        v = self.fac.solve(self.load[:, j]*(1. + h))
        return 1000.*v[np.searchsorted(self.free, self.z)]


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def model_audit(gate, x, name, prefix, bars, tests, support):
    fixed = np.asarray(x[prefix+'fixed'])
    need(len(np.unique(fixed)) == len(fixed), 'duplicate constrained direction')
    additional = np.setdiff1d(fixed, x['fixed'])
    if prefix:
        need(len(additional) == 1 and additional[0] % 3 != 2 and
             np.isin(x['fixed'], fixed).all(), (name, prefix, 'support mismatch'))
    option = prefix.rstrip('_') or 'nominal'
    direct = Direct(x, fixed)
    y0, u0 = direct.solve(check=True)
    y0_err = float(np.abs(y0 - x[prefix+'base']).max())
    need(y0_err < 1.e-7, (name, option, y0_err))
    n_err = ''
    if not prefix:
        n0 = direct.k[:, None] * np.einsum('ij,ijk->ik', direct.dir, u0[direct.slots])
        n_err = float(np.abs(n0 - x['N']).max())
        need(n_err <= 1.e-5 + 1.e-8*np.abs(n0).max(), (name, 'axial', n_err))
    mdl = gate.Model(name, model_input(gate, x, fixed, direct.free))
    obs = gate.Mask(mdl, [('u', str(x['node_ids'][k]), 'Z', 'mm') for k in x['pick']])
    maxerr = 0.
    for bar in bars:
        y, _ = direct.solve(bar, RATE)
        slope = x[prefix+'T'][bar]
        denom = 1. - x[prefix+'rho'][bar]*RATE
        analytic = slope / (denom**2)
        delta = y - y0
        rank_err = float(np.abs(delta - slope * (RATE/denom)).max())
        maxerr = max(maxerr, rank_err)
        need(rank_err <= 1.e-7, (name, option, int(bar), rank_err))
        # First differentiate the force multiplier and drift on this damaged K.
        fd = {}
        for h in STEPS:
            fd['load_scale', h] = np.column_stack([(direct.scaled(j, h) - direct.scaled(j, -h))/(2*h)
                                                   for j in range(2)])
            fd['drift_mm', h] = ((y + h) - (y - h))/(2*h)
        # Independent reassembly for the two sides of each central difference.
        for h in STEPS:
            plus = direct.solve(bar, RATE+h)[0]
            minus = direct.solve(bar, RATE-h)[0]
            fd['damage', h] = (plus-minus)/(2*h)
        unit = np.zeros(mdl.m)
        unit[bar] = 1.
        for j, load in enumerate(LOADS):
            sol = gate.forward(mdl, 'M', RATE*unit, load, method='FE', seed=11)
            value = obs.apply(mdl, sol.y)
            gate_err = float(np.abs(value - y[:, j]).max())
            need(gate_err <= 1.e-7, (name, option, int(bar), load, gate_err))
            # Positive, nonconstant cotangent also tests m/mm and load direction.
            w = np.linspace(.5, 1.5, len(value))
            if j:
                w = w[::-1]
            w = w / np.linalg.norm(w)
            g = gate.vjp(sol, w, obs)
            tangent = gate.jvp(sol, unit, obs)
            dual_err = abs(float(w @ tangent - g[bar]))
            need(dual_err <= 1.e-8 + abs(float(g[bar]))*1.e-8, (name, 'duality', dual_err))
            slope_err = float(np.max(np.abs(tangent - analytic[:, j])))
            need(slope_err <= 1.e-7, (name, 'template tangent', slope_err))
            for kind, ref in [('damage', tangent), ('load_scale', value), ('drift_mm', np.ones_like(value))]:
                target = float(g[bar]) if kind == 'damage' else float(w @ ref)
                for h in STEPS:
                    vec = fd[kind, h][:, j]
                    actual = float(w @ vec)
                    err = abs(target-actual)
                    vector_err = float(np.max(np.abs(vec-ref)))
                    limit = 1.e-6 + abs(target)*1.e-6
                    vector_limit = 1.e-6 + float(np.max(np.abs(ref)))*1.e-6
                    tests.append(dict(graph=name, support=option, member=str(x['member_ids'][bar]),
                                      index0=int(bar), role=str(x['member_role'][bar]),
                                      rate=RATE, load=load, field=kind, h=h, target=target, central=actual,
                                      abs_error=err, limit=limit, vector_max_error=vector_err,
                                      vector_limit=vector_limit, gate_value_error_mm=gate_err,
                                      duality_error=dual_err if kind == 'damage' else '',
                                      template_jvp_error=slope_err if kind == 'damage' else '',
                                      passed=int(err <= limit and vector_err <= vector_limit)))
    support.append(dict(graph=name, option=option, constrained=len(fixed), free=len(direct.free),
                        additional_dof0=int(additional[0]) if prefix else '', min_scaled_pivot=direct.pivot,
                        max_force_residual=direct.balance, base_error_mm=y0_err, axial_error_N=n_err,
                        increment_error_mm=maxerr, factorizations=direct.count, passed=1))


def main():
    gate = gated_source()
    out = Path('grad')
    out.mkdir(exist_ok=True)
    checks, support, unstable = [], [], []
    for seq in range(25):
        name = f'{seq:02d}'
        with np.load(Path('registry')/(name+'.npz'), allow_pickle=False) as f:
            x = dict(f)
        with np.load(Path('targets')/(name+'.npz'), allow_pickle=False) as f:
            pool = np.unique(f['i'])
        pool = pool[pool >= 0]
        need(len(pool) > 0 and pool.max() < len(x['member_ids']), (name,'fit pool'))
        bars = [int(pool[x['member_role'][pool] == role].min()) for role in ROLES]
        need(not np.array_equal(np.sort(x['alt_fixed']), np.sort(x['unseen_fixed'])),
             (name, 'duplicate alternatives'))
        loose = x['fixed'][x['fixed'] % 3 != 0]
        try:
            Direct(x, loose)
        except Unstable as e:
            unstable.append(dict(graph=name, fixture='release_all_X', constrained=len(loose),
                                 rank=support_rank(x['xyz_m'], loose), rejection=str(e)))
        else:
            raise ValueError((name, 'unstable support accepted'))
        for prefix in ('', 'alt_', 'unseen_'):
            model_audit(gate, x, name, prefix, bars, checks, support)
        print(name, 'gradient rows', len(checks), flush=True)
    write_csv(out/'directions.csv', checks)
    write_csv(out/'supports.csv', support)
    write_csv(out/'unstable.csv', unstable)
    bad = [r for r in checks if not r['passed']]
    need(not bad, ('derivative mismatch', len(bad), bad[:2]))
    need(len(checks)==2700 and len(support)==75 and len(unstable)==25, 'gradient coverage')
    return dict(gate_sha=GATE_SHA, train=25, support_options=75, unstable_rejected=25,
                checks=len(checks), passed=len(checks)-len(bad),
                max_value_mm=max(r['base_error_mm'] for r in support),
                max_increment_mm=max(r['increment_error_mm'] for r in support),
                max_error={k:max(r['abs_error'] for r in checks if r['field']==k)
                           for k in ('damage','load_scale','drift_mm')})
