"""Independent dense axial FE and a closed-form Timoshenko beam–bar benchmark."""
from __future__ import annotations

import numpy as np

def relative_error(actual, expected):
    return float(np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-30))


def generalized_modes(stiffness, mass):
    chol = np.linalg.cholesky(mass)
    reduced = np.linalg.solve(chol, np.linalg.solve(chol, stiffness).T).T
    eigenvalues, vectors = np.linalg.eigh((reduced + reduced.T) / 2)
    if np.any(eigenvalues <= 0):
        raise ValueError("Non-positive constrained eigenvalue")
    return np.sqrt(eigenvalues) / (2 * np.pi), np.linalg.solve(chol.T, vectors)


class AxialFE:
    def __init__(self, case):
        self.case = case
        model = case.model
        if model.beam_nodes:
            raise ValueError("AxialFE accepts only axial bars")
        self.nodes = list(model.nodes)
        self.rows = {node: index for index, node in enumerate(self.nodes)}
        self.n = len(self.nodes) * 3
        self.compatibility = np.zeros((len(model.elements), self.n))
        self.mass = np.zeros((self.n, self.n))
        self.axial_stiffness = np.empty(len(model.elements))
        for index, element in enumerate(model.elements):
            i, j = (self.rows[node] for node in element.nodes)
            delta = np.subtract(model.nodes[element.nodes[1]], model.nodes[element.nodes[0]])
            length = np.linalg.norm(delta)
            if length <= 0:
                raise ValueError(f"Element {element.id} has zero length")
            area = element.current_area(case.area_losses)
            self.compatibility[index, 3 * i:3 * i + 3] = -delta / length
            self.compatibility[index, 3 * j:3 * j + 3] = delta / length
            self.axial_stiffness[index] = element.young * area / length
            local_mass = element.density * area * length / 6 * np.kron([[2, 1], [1, 2]], np.eye(3))
            indices = [3 * row + axis for row in (i, j) for axis in range(3)]
            self.mass[np.ix_(indices, indices)] += local_mass
        self.stiffness = self.compatibility.T @ (self.axial_stiffness[:, None] * self.compatibility)
        constraints = np.zeros((len(model.restraints), self.n))
        for index, restraint in enumerate(model.restraints):
            i = self.rows[restraint.node]
            constraints[index, 3 * i:3 * i + 3] = restraint.axis
        _, _, basis = np.linalg.svd(constraints, full_matrices=True)
        n_constrained = np.linalg.matrix_rank(constraints)
        if n_constrained != len(model.restraints):
            raise ValueError("Duplicate or dependent support constraints")
        self.free = basis[n_constrained:].T
        self.reduced = self.free.T @ self.stiffness @ self.free
        matrix_rank = int(np.linalg.matrix_rank(self.compatibility @ self.free))
        self.mechanisms = self.free.shape[1] - matrix_rank
        self.redundancy = len(model.elements) - matrix_rank
        unsupported_rank = int(np.linalg.matrix_rank(self.compatibility))
        self.internal_self_stress = len(model.elements) - unsupported_rank
        if self.mechanisms:
            raise ValueError(f"{case.id} has {self.mechanisms} unconstrained mechanisms")

    def static(self, load):
        force = np.zeros((len(self.nodes), 3))
        for action in load.actions:
            force[self.rows[action.node]] += action.force
        load_vector = force.ravel()
        u = self.free @ np.linalg.solve(self.reduced, self.free.T @ load_vector)
        return (u.reshape(-1, 3), (self.stiffness @ u - load_vector).reshape(-1, 3),
                self.axial_stiffness * (self.compatibility @ u))

    def modal(self):
        mass = self.free.T @ self.mass @ self.free
        frequencies, vectors = generalized_modes(self.reduced, mass)
        return frequencies, self.free @ vectors


def mixed_static(case, load):
    """Exact tip compatibility for a uniform beam and the anchored inclined bar."""
    model = case.model
    beams = [element for element in model.elements if element.beam]
    beam = beams[0]
    bar, = [element for element in model.elements if not element.beam]
    fixed, tip, anchor = beam.nodes[0], beams[-1].nodes[1], bar.nodes[1]
    start = np.asarray(model.nodes[fixed])
    span = np.asarray(model.nodes[tip]) - start
    length = np.linalg.norm(span)
    x = span / length
    z = np.asarray(beam.orientation)
    z = z - x * (x @ z)
    z /= np.linalg.norm(z)
    basis = np.array([x, np.cross(z, x), z])
    delta = np.asarray(model.nodes[anchor]) - model.nodes[tip]
    bar_length = np.linalg.norm(delta)
    direction = basis @ (delta / bar_length)
    axial_stiffness = bar.young * bar.current_area(case.area_losses) / bar_length
    section = beam.beam
    ea = beam.young * beam.area
    ey, ez = beam.young * section.iy, beam.young * section.iz
    gj = beam.young / (2 * (1 + beam.poisson)) * section.torsion
    flexibility = np.diag([length / ea, length**3 / (3 * ez) + length / section.shear_y,
                           length**3 / (3 * ey) + length / section.shear_z, length / gj,
                           length / ey, length / ez])
    flexibility[1, 5] = flexibility[5, 1] = length**2 / (2 * ez)
    flexibility[2, 4] = flexibility[4, 2] = -length**2 / (2 * ey)
    action, = load.actions
    if action.node != tip or bar.nodes[0] != tip:
        raise ValueError("Analytical mixed benchmark requires the tip load and bar attachment at the beam tip")
    applied = np.r_[basis @ action.force, basis @ action.moment]
    stiffness = np.zeros((6, 6))
    stiffness[:3, :3] = axial_stiffness * np.outer(direction, direction)
    tip_response = np.linalg.solve(np.eye(6) + flexibility @ stiffness, flexibility @ applied)
    beam_load = applied - stiffness @ tip_response
    fx, fy, fz, mx, my, mz = beam_load
    translations = {anchor: np.zeros(3)}
    rotations = {}
    moments = {}
    axial_force = float(-axial_stiffness * (direction @ tip_response[:3]))
    for node in (fixed, *(piece.nodes[1] for piece in beams)):
        t = basis[0] @ (np.asarray(model.nodes[node]) - start)
        bending_shape = t**2 * (3 * length - t) / 6
        slope_shape = length * t - t**2 / 2
        u = np.array([fx * t / ea, fy * (bending_shape / ez + t / section.shear_y) + mz * t**2 / (2 * ez),
                      fz * (bending_shape / ey + t / section.shear_z) - my * t**2 / (2 * ey)])
        rotation = np.array([mx * t / gj, -fz * slope_shape / ey + my * t / ey,
                             fy * slope_shape / ez + mz * t / ez])
        translations[node] = basis.T @ u
        rotations[node] = basis.T @ rotation
        moments[node] = [my - (length - t) * fz, mz + (length - t) * fy, mx]
    return {
        "translations": translations, "rotations": rotations, "axial_force": axial_force,
        "beam_axial": float(fx), "beam_moments": moments,
    }


def mixed_ritz_frequencies(case, order):
    """Independent continuous-beam Ritz check with consistent axial-bar tip mass."""
    model = case.model
    beam = model.elements[0]
    bar, = [element for element in model.elements if not element.beam]
    base = np.asarray(model.nodes[beam.nodes[0]])
    tip, anchor = (np.asarray(model.nodes[node]) for node in bar.nodes)
    length = np.linalg.norm(tip - base)
    x = (tip - base) / length
    z = np.asarray(beam.orientation)
    z = z - x * (x @ z)
    z /= np.linalg.norm(z)
    axis = np.array([x, np.cross(z, x), z])
    brace_length = np.linalg.norm(anchor - tip)
    brace_direction = axis @ (anchor - tip) / brace_length
    area = bar.current_area(case.area_losses)
    section = beam.beam
    shear = beam.young / (2 * (1 + beam.poisson))
    t, w = np.polynomial.legendre.leggauss(order + 2)
    legendre = np.polynomial.legendre.legvander(t, order - 1)
    derivatives = np.column_stack([
        np.polynomial.legendre.Legendre.basis(i).deriv()(t) for i in range(order)])
    shape = (t[:, None] + 1) / 2 * legendre
    slope = (legendre + (t[:, None] + 1) * derivatives) / length
    weights = w[:, None] * length / 2
    gram_uu = shape.T @ (weights * shape)
    gram_du = slope.T @ (weights * shape)
    gram_dd = slope.T @ (weights * slope)
    stiffness = np.zeros((6 * order, 6 * order))
    mass = np.zeros_like(stiffness)
    blocks = [slice(d * order, (d + 1) * order) for d in range(6)]
    rigidities = (beam.young * beam.area, 0, 0, shear * section.torsion,
                  beam.young * section.iy, beam.young * section.iz)
    inertias = (beam.area, beam.area, beam.area, section.iy + section.iz, section.iy, section.iz)
    for block, rigidity, inertia in zip(blocks, rigidities, inertias):
        stiffness[block, block] = rigidity * gram_dd
        mass[block, block] = beam.density * inertia * gram_uu
    for displacement, rotation, rigidity, sign in (
        (1, 5, section.shear_y, -1), (2, 4, section.shear_z, 1)
    ):
        du, ro = blocks[displacement], blocks[rotation]
        stiffness[du, du] += rigidity * gram_dd
        stiffness[ro, ro] += rigidity * gram_uu
        stiffness[du, ro] += sign * rigidity * gram_du
        stiffness[ro, du] += sign * rigidity * gram_du.T
    tip_projection = np.kron(np.eye(3), np.ones((1, order)))
    brace_stiffness = bar.young * area / brace_length * np.outer(brace_direction, brace_direction)
    stiffness[:3 * order, :3 * order] += tip_projection.T @ brace_stiffness @ tip_projection
    tip_mass = area * bar.density * brace_length / 3
    mass[:3 * order, :3 * order] += tip_mass * (tip_projection.T @ tip_projection)
    return generalized_modes(stiffness, mass)[0]


def balance_errors(model, load, reactions, reaction_moments):
    points = np.asarray(list(model.nodes.values()))
    origin = points[0]
    force = np.zeros_like(points)
    moment = np.zeros_like(points)
    node_index = {node: i for i, node in enumerate(model.nodes)}
    for action in load.actions:
        i = node_index[action.node]
        force[i] += action.force
        moment[i] += action.moment
    net_force = force + reactions
    net_moment = moment + reaction_moments + np.cross(points - origin, net_force)
    length = np.linalg.norm(points - origin, axis=1).max()
    force_scale = max(np.linalg.norm(force, axis=1).sum(),
                      np.linalg.norm(moment, axis=1).sum() / length, 1e-30)
    moment_scale = force_scale * length
    return float(np.linalg.norm(net_force.sum(axis=0)) / force_scale), float(
        np.linalg.norm(net_moment.sum(axis=0)) / moment_scale)
