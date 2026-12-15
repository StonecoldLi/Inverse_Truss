"""Noise-weighted detection, conditional sparse separation, and effective rank."""
from functools import cached_property

import numpy as np

from axial_fe import AREA, MECHANISMS, MODES, planar, spatial, spatial_groups
from freeze_clean_splits_2d import record
from scipy.linalg import svdvals

SNR_THRESHOLD = 3.
REFERENCE_DEPTH = .15
STATIC_NOISE_2D = .005
LOG_FREQUENCY_NOISE_2D = .001


class Whitening:
    def __init__(self, sigma, nuisance):
        self.sigma = np.asarray(sigma)
        u, s, _ = np.linalg.svd(np.asarray(nuisance) / self.sigma[:, None], full_matrices=False)
        self.q = u[:, s > max(s.max(initial=0.) * 1e-9, 1e-12)]

    def apply(self, x):
        x = np.asarray(x)
        whitened = x / self.sigma.reshape((-1,) + (1,) * (x.ndim - 1))
        return whitened - self.q @ (self.q.T @ whitened)


def make_whitening(fe, static, modal, noise_static=STATIC_NOISE_2D):
    u = fe.u0[:, :static]
    support = fe.static(fe.zero, softened=True)[:, :static] - u
    sigma_u = np.broadcast_to(
        noise_static * np.maximum(np.sqrt(np.mean(u ** 2, axis=0)), 1e-12), u.shape).ravel()
    nuisance = np.column_stack((u.ravel(), support.ravel()))
    if modal:
        lam = fe.modes(fe.zero, shapes=False)[0]
        soft = fe.modes(fe.zero, softened=True, shapes=False)[0]
        sigma_u = np.r_[sigma_u, np.full(MODES, LOG_FREQUENCY_NOISE_2D)]
        nuisance = np.vstack((nuisance, np.column_stack((np.zeros(MODES), .5 * np.log(soft / lam)))))
    return Whitening(sigma_u, nuisance)


def response_2d(fe, damage, static=1, modal=False, jacobian=False):
    result = fe.static(damage, jacobian=jacobian)
    if jacobian:
        u, du = result
    else:
        u = result
    answer = u[:, :static].ravel()
    derivative = du[:, :static].reshape(len(answer), fe.n) if jacobian else None
    if modal:
        mode_results = fe.modes(damage, jacobian=jacobian, shapes=False)
        lam = mode_results[0]
        answer = np.r_[answer, .5 * np.log(lam) - np.log(2 * np.pi)]
        if jacobian:
            derivative = np.vstack((derivative, .5 * mode_results[2] / lam[:, None]))
    return (answer, derivative) if jacobian else answer


def archive_u(record):
    readings = {entry["node_id"]: (entry["ux"], entry["uz"])
                for entry in record["observations"]["static_displacements"]["entries"]}
    return np.array([readings[node["id"]] for node in record["topology"]["nodes"]])


def archive_logf(record):
    return np.log(record["observations"]["natural_frequencies"]["values"][:MODES])


def damage_vector(record, member_ids):
    labels = {entry["member_id"]: entry["ratio"]
              for entry in record["state"]["members"]}
    return np.array([labels.get(i, 0.) for i in member_ids])


def rank_summary(jacobian):
    s = svdvals(jacobian)
    return {"effective_rank": int(sum(s * REFERENCE_DEPTH >= 1.)), "members": jacobian.shape[1],
            "sigma_max": float(s[0]), "sigma_min_reported": float(s[-1]),
            "tested_singular_values": len(s), "projected_singular_values": s.tolist()}


def replacement_distances(competitor, signature, norm_sq, ceiling):
    numerator = competitor.T @ signature
    depths = np.clip(np.divide(numerator, norm_sq, out=np.zeros_like(numerator),
                               where=norm_sq > 1e-20), 0, ceiling)
    return np.linalg.norm(signature[:, None] - competitor * depths, axis=0)


def separation(jacobian, damage, regions, ceiling=.8, competitors=None):
    """Closest bounded one-member replacement, holding other damaged members fixed."""
    truth = np.flatnonzero(damage > 0)
    if not len(truth):
        return None, None
    eligible = damage == 0
    alternatives = (jacobian,) if competitors is None else competitors
    detectable_columns = [(a, np.einsum("ij,ij->j", a, a)) for a in alternatives]
    member_dist, region_dist = [], []
    for member in truth:
        signature = jacobian[:, member] * damage[member]
        distances = np.minimum.reduce([replacement_distances(a, signature, norm, ceiling)
                                       for a, norm in detectable_columns])
        member_dist.append(float(distances[eligible].min()))
        other = eligible & (regions != regions[member])
        if np.any(other):
            region_dist.append(float(distances[other].min()))
    return min(member_dist), min(region_dist) if region_dist else None


def classify(delta, jacobian, damage, regions, physical_u=None, ceiling=.8, competitors=None):
    detection = float(np.linalg.norm(delta))
    member, region = separation(jacobian, damage, regions, ceiling, competitors)
    if not np.any(damage):
        tier = "healthy"
    elif detection < SNR_THRESHOLD or (physical_u is not None and physical_u <= 1e-12):
        tier = "unobservable_reject"
    elif member < SNR_THRESHOLD:
        tier = "weakly_identifiable"
    else:
        tier = "observable"
    return {"T_det": detection, "delta_sep_member": member, "delta_sep_region": region,
            "offline_tier": tier, "detectable": tier not in ("healthy", "unobservable_reject"),
            "sparse_member": tier == "observable",
            "sparse_region": (tier not in ("healthy", "unobservable_reject")
                              and region is not None and region >= SNR_THRESHOLD)}


def planar_regions(fe):
    middle = fe.coords[fe.pairs].mean(axis=1)
    centered = (middle[:, 0] - fe.coords[:, 0].min()) / max(np.ptp(fe.coords[:, 0]), 1e-12)
    return np.minimum((3 * centered).astype(int), 2)


def history_recheck(old_ids):
    results = {}
    for case_id in old_ids:
        obs = record(case_id)
        ref = record(obs["observations"]["healthy_reference"]["case_id"])
        fe = planar(ref)
        truth = damage_vector(obs, fe.member_ids)
        static_delta = (archive_u(obs) - archive_u(ref)).ravel()[fe.free]
        rows = {}
        for name, num_loads, modal in (("original_static", 1, False), ("plus_modes", 1, True),
                                       ("plus_independent_load", 2, False)):
            if num_loads == 2 and case_id != 10680:
                continue
            if num_loads == 2:
                # Geometry-independent rule: spread an x-load over all free x DOFs.
                extra = np.zeros(fe.coords.size)
                horizontal = fe.free[fe.free % 2 == 0]
                extra[horizontal] = np.linspace(.5, 1.5, len(horizontal))
                extra *= np.linalg.norm(fe.force[:, 0]) / np.linalg.norm(extra)
                fe.force = np.column_stack((fe.force, extra))
                fe.u0 = fe.factor0.solve(fe.force[fe.free])
            base, jac = response_2d(fe, fe.zero, num_loads, modal, True)
            target = static_delta
            if modal:
                target = np.r_[target, archive_logf(obs) - archive_logf(ref)]
            if num_loads == 2:
                exact = (response_2d(fe, truth, 2) - base).reshape(-1, 2)
                target = np.column_stack((target, exact[:, 1])).ravel()
            weight = make_whitening(fe, num_loads, modal)
            result = classify(weight.apply(target), weight.apply(jac), truth, planar_regions(fe),
                              np.linalg.norm(static_delta) if name == "original_static" else None, .5)
            rows[name] = {**result, **rank_summary(weight.apply(jac)),
                          "raw_original_static_l2_m": float(np.linalg.norm(static_delta))}
            if num_loads == 2:
                rows[name]["extra_load"] = {
                    "free_x_node_ids": [fe.node_ids[i // 2] for i in horizontal],
                    "force_x_n": extra[horizontal].tolist(),
                    "second_static_delta_l2_m": float(np.linalg.norm(exact[:, 1])),
                }
        results[str(case_id)] = rows
    return results


class SpatialReadouts:
    """Reusable full FE responses, with layout-dependent modal scale and sign removal."""
    def __init__(self, fe):
        self.fe = fe

    @cached_property
    def baseline(self):
        return self.raw(self.fe.zero, AREA)

    @cached_property
    def softened(self):
        return self.raw(self.fe.zero, AREA, softened=True)

    @cached_property
    def tangents(self):
        return {kind: self.raw(self.fe.zero, kind, jacobian=True)[1] for kind in MECHANISMS}

    def raw(self, damage, mechanism, jacobian=False, softened=False, member=None):
        fe = self.fe
        u = (fe.single_static(member, damage[member]) if member is not None else
             fe.static(damage, jacobian, softened))
        eig = fe.modes(damage, mechanism, jacobian, softened)
        if jacobian:
            u, du = u
            lam, phi, dl, dp = eig
            return (u, .5 * np.log(lam), phi), (du, .5 * dl / lam[:, None], dp)
        lam, phi = eig
        return u, .5 * np.log(lam), phi

    def layout(self, sensors, axis, load_count, channel, relative_noise):
        return SpatialLayout(self, sensors, axis, load_count, channel, relative_noise)


class SpatialLayout:
    def __init__(self, readouts, sensors, axis, load_count, channel, relative_noise):
        self.readouts = readouts
        self.rows = np.flatnonzero(np.isin(readouts.fe.free // 3, sensors)
                                   & np.isin(readouts.fe.free % 3, axis))
        self.load_count = load_count
        self.use_static = channel in ("static", "joint")
        self.use_modes = channel in ("modal", "joint")
        self.relative_noise = relative_noise
        u, _, phi = readouts.baseline
        self.reference_phi = phi[self.rows]
        self.reference_norm = np.linalg.norm(self.reference_phi, axis=0)
        self.modal_shape_flags = self.reference_norm > 1e-8 * np.linalg.norm(phi, axis=0)
        self.base = self.select(readouts.baseline)
        support = self.select(readouts.softened) - self.base
        sigmas = []
        self.sigma_u = np.sqrt(np.mean(u[self.rows, :load_count] ** 2, axis=0))
        self.sigma_u = relative_noise * np.maximum(
            self.sigma_u, np.maximum(1e-12, .01 * np.sqrt(np.mean(u[:, :load_count] ** 2, axis=0))))
        self.sigma_shape = relative_noise / np.sqrt(len(self.rows))
        load_pattern = np.zeros_like(self.base)
        if self.use_static:
            n = len(self.rows) * load_count
            load_pattern[:n] = self.base[:n]
            sigmas.append(np.tile(self.sigma_u, len(self.rows)))
        if self.use_modes:
            sigmas.extend((np.full(MODES, relative_noise),
                           np.full(len(self.rows) * self.modal_shape_flags.sum(), self.sigma_shape)))
        self.whitening = Whitening(np.concatenate(sigmas), np.column_stack((load_pattern, support)))

    def select(self, raw, derivative=False):
        u, f, phi = raw
        parts = []
        if self.use_static:
            parts.append(u[self.rows, :self.load_count].reshape(-1, u.shape[-1])
                         if derivative else u[self.rows, :self.load_count].ravel())
        if self.use_modes:
            parts.append(f)
            selected = phi[self.rows][:, self.modal_shape_flags]
            ref = self.reference_phi[:, self.modal_shape_flags]
            if derivative:
                norm = self.reference_norm[self.modal_shape_flags]
                unit = ref / norm
                selected = (selected - unit[:, :, None] * np.einsum("ij,ije->je", unit, selected)) / norm[None, :, None]
                parts.append(selected.reshape(-1, phi.shape[-1]))
            else:
                signs = np.where(np.sum(selected * ref, axis=0) < 0, -1., 1.)
                norm = np.maximum(np.linalg.norm(selected, axis=0), 1e-30)
                parts.append((selected * signs / norm).ravel())
        return np.concatenate(parts, axis=0)

    def delta(self, raw):
        return self.whitening.apply(self.select(raw) - self.base)

    def jac(self, mechanism):
        return self.whitening.apply(self.select(self.readouts.tangents[mechanism], derivative=True))


def spatial_inputs():
    for name, group in spatial_groups().items():
        fe = spatial(group.cases[0].model)
        regions = np.array([group.regions[i] for i in fe.member_ids])
        yield name, group, fe, regions, SpatialReadouts(fe)
