"""Sparse axial assembly and analytic static and generalized-modal tangents."""
from functools import cached_property
import sys

import numpy as np
from freeze_clean_splits_2d import FRAMEWORK, ROOT, STAGE
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

sys.path[:0] = [str(FRAMEWORK / "src"), str(STAGE / "stage5_usrp_inverse"),
                str(STAGE / "stage6_usrp_inverse")]

AREA = "axial_area_loss"
MODULUS = "axial_modulus_loss"
MECHANISMS = (AREA, MODULUS)
MODES = 8


class AxialFE:
    def __init__(self, coords, pairs, length, area, young, density, bc, loads, node_ids, member_ids):
        self.coords = np.asarray(coords)
        self.pairs = np.asarray(pairs)
        self.node_ids = list(node_ids)
        self.member_ids = list(member_ids)
        self.n = len(pairs)
        self.ndim = self.coords.shape[1]
        self.free = np.flatnonzero(~np.asarray(bc, bool).ravel())
        self.fixed = np.flatnonzero(np.asarray(bc, bool).ravel())
        self.force = np.asarray(loads).reshape(-1, self.coords.size).T
        self.dofs = (self.ndim * self.pairs[:, :, None] + np.arange(self.ndim)).reshape(self.n, -1)
        direction = (self.coords[self.pairs[:, 1]] - self.coords[self.pairs[:, 0]]) / length[:, None]
        b = np.concatenate((-direction, direction), axis=1)
        self.k = area * young / length
        self.b = coo_matrix((b.ravel(), (np.repeat(np.arange(self.n), b.shape[1]), self.dofs.ravel())),
                            shape=(self.n, self.coords.size)).tocsr()
        self.bf = self.b[:, self.free].tocsr()
        self.local_mass = (density * area * length / 6)[:, None, None] * np.kron(
            [[2, 1], [1, 2]], np.eye(self.ndim))
        self.mass_positions = tuple(np.broadcast_to(index, self.local_mass.shape).ravel()
                                    for index in (self.dofs[:, :, None], self.dofs[:, None, :]))
        self.zero = np.zeros(self.n)
        self.k0 = self.stiffness(self.zero)
        self.factor0 = splu(self.k0)
        self.u0 = self.factor0.solve(self.force[self.free])

    def stiffness(self, damage, softened=False):
        b = self.b if softened else self.bf
        matrix = (b.T @ diags(self.k * (1 - damage)) @ b).tocsc()
        if softened:
            support = np.zeros(self.coords.size)
            support[self.fixed] = self.support_stiffness
            matrix = matrix + diags(support, format="csc")
        return matrix

    @property
    def support_stiffness(self):
        return 1e4 * np.median(self.k)

    def mass(self, damage, softened=False):
        return self.assemble_mass(1 - damage, softened)

    def assemble_mass(self, area_factor, softened=False):
        mass = coo_matrix(((self.local_mass * area_factor[:, None, None]).ravel(), self.mass_positions),
                          shape=(self.coords.size,) * 2).tocsr()
        return mass if softened else mass[self.free][:, self.free]

    def static(self, damage, jacobian=False, softened=False):
        if softened:
            return splu(self.stiffness(damage, softened=True)).solve(self.force)[self.free]
        factor = self.factor0 if not np.any(damage) else splu(self.stiffness(damage))
        u = factor.solve(self.force[self.free])
        if not jacobian:
            return u
        flexibility = factor.solve(self.bf.T.toarray()) * self.k
        return u, flexibility[:, None, :] * (self.bf @ u).T[None, :, :]

    @cached_property
    def single_flexibility(self):
        b = self.bf.toarray()
        flexibility = self.factor0.solve(b.T)
        leverage = self.k * np.einsum("ij,ji->i", b, flexibility)
        response = flexibility[:, None, :] * (self.k[:, None] * (b @ self.u0)).T[None, :, :]
        return leverage, response

    def single_static(self, member, depth):
        leverage, response = self.single_flexibility
        return self.u0 + response[:, :, member] * (depth / (1 - depth * leverage[member]))

    @cached_property
    def healthy_modes(self):
        return eigh(self.k0.toarray(), self.mass(self.zero).toarray())

    def modes(self, damage, mechanism=AREA, jacobian=False, softened=False, shapes=True):
        if mechanism not in MECHANISMS:
            raise ValueError(mechanism)
        mass_damage = damage if mechanism == AREA else self.zero
        mass = self.mass(mass_damage, softened)
        if not np.any(damage) and not softened:
            values, phi = self.healthy_modes
        else:
            # The extra modes permit reassignment to the healthy modes after a crossing.
            high = None if jacobian and shapes else min(len(self.free) - 1, MODES + 3 if shapes else MODES - 1)
            values, phi = eigh(self.stiffness(damage, softened).toarray(), mass.toarray(),
                               subset_by_index=None if high is None else [0, high])
            if softened:
                phi = phi[self.free]
        if values.min() <= 0:
            raise ValueError("Non-positive constrained eigenvalue")
        if shapes:
            reference = self.healthy_modes[1][:, :MODES]
            cross = reference.T @ (self.mass(self.zero) @ phi)
            if not np.any(damage) and not softened:
                order = np.arange(MODES)
            else:
                order = linear_sum_assignment(-np.abs(cross))[1]
            signs = np.where(cross[np.arange(MODES), order] < 0, -1., 1.)
            signed = phi[:, order] * signs
        else:
            order = np.arange(MODES)
            signed = None
        lam = values[order]
        if not jacobian:
            return lam, signed
        target = phi[:, order]
        b_all, b_target = self.bf @ phi, self.bf @ target
        m_target = None
        if mechanism == AREA:
            full = np.zeros((self.coords.size, len(values)))
            full[self.free] = phi
            local_phi = full[self.dofs]
            local_target = local_phi[:, :, order]
            m_target = self.local_mass @ local_target
            mass_norm = np.einsum("edj,edj->je", local_target, m_target)
        else:
            mass_norm = np.zeros((MODES, self.n))
        d_lam = -(b_target.T ** 2) * self.k + lam[:, None] * mass_norm
        if not shapes:
            return lam, None, d_lam, None
        numerator = -np.einsum("ei,ej,e->ije", b_all, b_target, self.k)
        if m_target is not None:
            numerator += np.einsum("edi,edj,j->ije", local_phi, m_target, lam)
        gap = lam[None, :] - values[:, None]
        neighbors = np.abs(gap) <= 1e-9 * lam
        if not np.all(neighbors.sum(axis=0) == 1):
            raise ValueError("Repeated mode requires subspace rather than vector derivative")
        coefficient = np.divide(numerator, gap[:, :, None], out=np.zeros_like(numerator),
                                where=~neighbors[:, :, None])
        coefficient[order, np.arange(MODES)] = .5 * mass_norm
        d_phi = (phi @ coefficient.reshape(len(values), -1)).reshape(len(phi), MODES, self.n)
        return lam, signed, d_lam, d_phi * signs[None, :, None]


def planar(record):
    from usrp_inverse_dataset import _bc_from_entries, _loads_from_entries

    nodes = record["topology"]["nodes"]
    members = record["topology"]["members"]
    ids = [node["id"] for node in nodes]
    rows = {node: i for i, node in enumerate(ids)}
    coords = np.array([(node["x"], node["z"]) for node in nodes])
    pairs = np.array([[rows[node] for node in m["endpoints"]] for m in members])
    values = np.array([[m[key] for key in ("length", "nominal_area", "nominal_modulus", "density")]
                       for m in members]).T
    bc = _bc_from_entries(record["physics"]["boundary_conditions"]["entries"], len(nodes), rows)
    load = _loads_from_entries(record["physics"]["loads"]["entries"], len(nodes), rows)
    return AxialFE(coords, pairs, *values, bc, load[None, :, :], ids, [m["id"] for m in members])


def spatial_groups():
    phase2 = ROOT / "stage_3/3D_SpatialStructures/phase2"
    sys.path.insert(0, str(phase2))
    from pilot_models import groups

    return {g.id: g for g in groups() if g.id in ("gr1_01", "airport_roof")}


def spatial(model):
    ids = list(model.nodes)
    rows = {node: i for i, node in enumerate(ids)}
    coords = np.array(list(model.nodes.values()))
    pairs = np.array([[rows[node] for node in e.nodes] for e in model.elements])
    length = np.linalg.norm(coords[pairs[:, 1]] - coords[pairs[:, 0]], axis=1)
    area, young, density = np.array([(e.area, e.young, e.density) for e in model.elements]).T
    bc = np.zeros_like(coords, dtype=bool)
    for restraint in model.restraints:
        axes = np.flatnonzero(restraint.axis)
        assert len(axes) == 1
        bc[rows[restraint.node], axes] = True
    forces = np.zeros((len(model.loads), *coords.shape))
    for force, load in zip(forces, model.loads, strict=True):
        for action in load.actions:
            force[rows[action.node]] += action.force
    return AxialFE(coords, pairs, length, area, young, density, bc, forces, ids,
                   [e.member_id for e in model.elements])


def derivative_check(fe, mechanism):
    """Central FE solves with a cancellation-resistant modal difference."""
    base = np.full(fe.n, .13)
    direction = np.random.default_rng(130).uniform(-.4, 1, size=fe.n)
    h = 2e-5
    d_up, d_down = base + h * direction, base - h * direction
    _, du = fe.static(base, jacobian=True)
    numeric_u = (fe.static(d_up) - fe.static(d_down)) / (2 * h)
    lam, phi, dl, _ = fe.modes(base, mechanism, jacobian=True)
    lam_up, phi_up = fe.modes(d_up, mechanism)
    lam_down, phi_down = fe.modes(d_down, mechanism)
    d_k = -(fe.bf.T @ diags(fe.k * direction) @ fe.bf)
    mass0 = fe.mass(base if mechanism == AREA else fe.zero)
    d_m = fe.assemble_mass(-direction if mechanism == AREA else fe.zero)

    def scaled_eigenvalue_increment(mode, step):
        # Project the perturbed eigenproblem with the central eigenvector;
        # this yields (lambda_perturbed - lambda_center)/step without cancellation.
        projected = np.sum(phi * (d_k @ mode - (d_m @ mode) * lam), axis=0)
        overlap = np.sum(phi * ((mass0 + step * d_m) @ mode), axis=0)
        return projected / overlap

    stable = (scaled_eigenvalue_increment(phi_up, h) + scaled_eigenvalue_increment(phi_down, -h)) / 2
    direct = (lam_up - lam_down) / (2 * h)
    analytic = dl @ direction
    return {
        "damage_center": .13, "central_step": h, "direction_seed": 130,
        "minimum_neighbor_mode_relative_gap": float(np.min(np.diff(lam) / lam[:-1])),
        "static_relative_error": float(np.linalg.norm(du @ direction - numeric_u) / np.linalg.norm(numeric_u)),
        "modal_relative_errors": np.abs(analytic / stable - 1).tolist(),
        "modal_direct_subtraction_relative_errors": np.abs(analytic / direct - 1).tolist(),
    }
