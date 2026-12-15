"""Screen strain and support motion at equal static readout cost on new grids."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import zlib

import numpy as np

from run_observation_check import (
    LIMIT, StaticModel, bootstrap_group_mean, case_group, designs, grid_geometry,
    save_json, unit_columns, verify_archived_responses,
)


SEED = 20261126
PHYSICAL = ("projection", "joint_fit")
ARMS = ("z18", "strain18", "support18", "strain21", "support21")
SCENARIOS = ("nominal", "second_support", "alternate_support", "second_high_noise", "second_strain_drift")
GAIN_LIMIT = .08


def fixtures(seed=SEED, prefix="p3mixed"):
    allocations = (("development", 2), ("calibration", 4), ("standard", 6), ("heldout_size", 10))
    for variant in range(2):
        for cohort, (role, total) in enumerate(allocations):
            for index in range(total):
                rng = np.random.default_rng(np.random.SeedSequence([seed, variant, cohort, index]))
                template = f"gr{variant + 1}"
                name = f"{prefix}_{template}_{role}_{index + 1:02}"
                kwargs = {"shape": (6, 5)} if role == "heldout_size" else {}
                model, regions, geometry = grid_geometry(name, variant, rng, **kwargs)
                yield case_group(model, regions, geometry, template, role, rng)


@dataclass(frozen=True)
class Channel:
    kind: str
    identifier: int
    operator: np.ndarray
    sigma: np.ndarray
    unit: str
    direction: tuple
    reference: str

    def record(self):
        return {"quantity": self.kind, "object_id": self.identifier, "direction": self.direction,
                "unit": self.unit, "reference_endpoint": self.reference, "status": "observed",
                "standard_deviation_each_acquisition": self.sigma.tolist()}


class Pool:
    def __init__(self, group, *, observed_sensors=None):
        self.static = static = StaticModel(group, design_loads=observed_sensors is None)
        fe = static.fe
        self.stiffness = float(np.median(fe.axial_stiffness))
        reaction = fe.stiffness @ static.nominal[:, :3] - static.force[:, :3]
        self.supports = tuple(sorted(
            (3 * fe.rows[r.node] + 2 for r in static.model.restraints if r.axis == (0., 0., 1.)),
            key=lambda i: (-np.linalg.norm(reaction[i]), i)))
        support_deltas = tuple(static.solve({}, (row, 10 * self.stiffness)) - static.nominal for row in self.supports)
        if observed_sensors is None:
            base = designs(static, support_deltas=support_deltas)["joint"]
            self.loads = base.loads
            observed = [(fe.nodes[node], (0., 0., 1.)) for node in base.nodes]
        else:
            self.loads = tuple(range(len(static.model.loads)))
            observed = observed_sensors
        self.members_near = {
            row: [i for i, e in enumerate(static.model.elements) if fe.nodes[row // 3] in e.nodes]
            for row in self.supports
        }
        nearby = sorted({member for items in self.members_near.values() for member in items})
        self.near_indices = np.array(nearby)
        regions = np.array([static.region_index[group.regions[i]] for i in static.member_ids])
        self.other_region = regions[:, None] != regions[None, :]
        channels = []
        eye = np.eye(fe.n)
        for node, direction in observed:
            start = 3 * fe.rows[node]
            operator = np.asarray(direction) @ eye[start:start + 3]
            channels.append(Channel("static_displacement", node, operator, .01 * static.scale[list(self.loads)],
                                    "m", direction, "fixed_global_datum"))
        if observed_sensors is None:
            for i in nearby:
                element = static.model.elements[i]
                first, second = element.nodes
                vector = np.subtract(static.model.nodes[second], static.model.nodes[first])
                length = np.linalg.norm(vector)
                channels.append(Channel("axial_strain", element.member_id, fe.compatibility[i] / length,
                                        np.full(3, .5e-6), "m/m", tuple(vector / length), f"node:{first}"))
            for row in self.supports:
                channels.append(Channel("support_relative_displacement", fe.nodes[row // 3], eye[row],
                                        np.full(3, .5e-6), "m", (0., 0., 1.), "fixed_foundation"))
        self.channels = channels
        self.operator = np.stack([c.operator for c in channels])
        self.sigma = np.stack([c.sigma for c in channels])
        _, derivative, _ = static.templates[None]
        self.fingerprints = self.apply(derivative)
        self.nuisance = self.apply(np.stack((static.nominal, *support_deltas), axis=-1))

    def apply(self, displacement):
        return np.tensordot(self.operator, displacement[:, self.loads], axes=(1, 0))

    def noise(self, group, case_id, count):
        ref_key, current_key = (zlib.crc32(key.encode()) for key in (group.id, case_id))
        reference = np.random.default_rng(np.random.SeedSequence([SEED, ref_key, 0]))
        current = np.random.default_rng(np.random.SeedSequence([SEED, current_key, 1]))
        shape = (count, len(self.channels), 3)
        return (current.standard_normal(shape) - reference.standard_normal(shape)) / np.sqrt(2)


class Layout:
    def __init__(self, pool, channels, noise_factor=1, *, difference_cholesky=None):
        self.pool = pool
        self.channels = list(channels)
        self.scale = pool.sigma[self.channels].copy()
        self.scale[np.asarray(channels) >= 6] *= noise_factor
        self.scale *= np.sqrt(2)
        self._difference_whitener = None
        if difference_cholesky is not None:
            lower = np.asarray(difference_cholesky, dtype=float)
            size = self.scale.size
            if (lower.shape != (size, size) or not np.isfinite(lower).all()
                    or not np.array_equal(lower, np.tril(lower)) or (np.diag(lower) <= 0).any()):
                raise ValueError("Expected a finite lower Cholesky factor with a positive diagonal")
            self._difference_whitener = np.linalg.solve(lower, np.eye(size))
        nuisance = self.whiten(pool.nuisance)
        vectors, values, _ = np.linalg.svd(nuisance, full_matrices=False)
        span = vectors[:, values > values[0] * 1e-10]
        self.projector = np.eye(len(nuisance)) - span @ span.T
        self.raw = self.whiten(pool.fingerprints)
        self.projected = self.projector @ self.raw
        self.norm = np.linalg.norm(self.projected, axis=0)
        self.projected[:, self.norm <= 1e-10 * np.linalg.norm(self.raw, axis=0).max()] = 0.
        self.directions = unit_columns(self.projected)

    def whiten(self, values):
        selected = values[self.channels]
        if self._difference_whitener is not None:
            whitened = self._difference_whitener @ selected.reshape(self.scale.size, -1)
            return whitened.reshape((self.scale.size,) + selected.shape[2:])
        scale = self.scale.reshape(self.scale.shape + (1,) * (selected.ndim - 2))
        return (selected / scale).reshape((self.scale.size,) + selected.shape[2:])

    def whiten_selected(self, values):
        """Whiten responses with trailing dimensions ordered by sensor, then load."""
        shape = values.shape[:-2] + (self.scale.size,)
        if self._difference_whitener is None:
            return (values / self.scale).reshape(shape)
        return values.reshape(shape) @ self._difference_whitener.T

    def criteria(self):
        nearby_directions = self.directions[:, self.pool.near_indices]
        cosine = nearby_directions.T @ self.directions
        other = self.pool.other_region[self.pool.near_indices]
        closest = np.clip(np.max(np.where(other, cosine, 0.), axis=1), 0., 1.)
        signal = self.norm[self.pool.near_indices]
        distance = signal * np.sqrt(1 - closest**2)
        return float(np.quantile(distance, .25)), float(np.quantile(signal, .25))

    def score(self):
        distance, signal = self.criteria()
        return distance + .25 * signal

    def draws(self, signal, noise, drift=0.):
        measured = signal.copy()
        if drift:
            strain = [i for i, c in enumerate(self.pool.channels) if c.kind == "axial_strain"]
            measured[strain] += drift
        return self.whiten(measured) + noise[:, self.channels, :].reshape(len(noise), -1)

    def record(self):
        distance, snr = self.criteria()
        return {"channels": [self.pool.channels[index].record() for index in self.channels],
                "load_ids": [self.pool.static.model.loads[i].id for i in self.pool.loads],
                "measurements": self.scale.size, "loadings": len(self.pool.loads),
                "nuisance_rank": round(len(self.projector) - np.trace(self.projector)),
                "neighbor_lower_quartile_separation": distance, "neighbor_lower_quartile_snr": snr}


def choose_layouts(pool):
    original = tuple(range(6))
    variants = {"z18": Layout(pool, original)}
    for name, quantity in (("strain", "axial_strain"), ("support", "support_relative_displacement")):
        eligible = [i for i, channel in enumerate(pool.channels) if channel.kind == quantity]
        variants[name + "18"] = max((Layout(pool, (*original[:j], i, *original[j + 1:]))
                                     for i in eligible for j in original), key=Layout.score)
        variants[name + "21"] = max((Layout(pool, (*original, i)) for i in eligible), key=Layout.score)
    return variants


def templates(pool, spring=None):
    base, _, singles = pool.static.templates[None] if spring is None else pool.static.dictionary(spring)
    return pool.apply(np.concatenate((base[:, :, None], singles), axis=2))


def spring_profile_adjustment(a, c, cross, linear_g, linear_h, best):
    """Minimize the quadratic adjustment over bounded gain g and 0 <= h <= 1 + g."""
    low, high = -GAIN_LIMIT, GAIN_LIMIT

    def objective(g, h):
        return g * (a * g - 2 * linear_g) + h * (c * h + 2 * cross * g - 2 * linear_h)

    # The caller evaluated h=0. Check the other three boundaries and any interior optimum.
    for bound in (low, high):
        h = np.clip((linear_h - cross * bound) / np.maximum(c, 1e-30), 0., 1 + bound)
        best = np.minimum(best, objective(bound, h))
    g = np.clip((linear_g + linear_h - cross - c) / np.maximum(a + 2 * cross + c, 1e-30), low, high)
    best = np.minimum(best, objective(g, 1 + g))
    determinant = a * c - cross**2
    usable = determinant > 1e-12 * a * c
    divisor = np.where(usable, determinant, 1.)
    g = (c * linear_g - cross * linear_h) / divisor
    h = (a * linear_h - cross * linear_g) / divisor
    interior = usable & (g >= low) & (g <= high) & (h >= 0) & (h <= 1 + g)
    return np.minimum(best, np.where(interior, objective(g, h), np.inf))


class SupportFit:
    """Exact single-spring flexibility profile over a bounded two-parameter domain."""
    def __init__(self, layout, rigid, softened):
        self.nominal = layout.whiten(rigid[..., 0])[:, None]
        self.rigid = layout.whiten(rigid)
        self.shift = self.rigid - self.nominal
        self.springs = [layout.whiten(template - rigid) for template in softened]
        self.a = np.sum(self.rigid**2, axis=0)

    def residuals(self, samples):
        low, high = -GAIN_LIMIT, GAIN_LIMIT
        offset = (np.sum(samples**2, axis=1)[:, None] + np.sum(self.shift**2, axis=0)
                  - 2 * samples @ self.shift)
        linear_g = samples @ self.rigid - np.sum(self.shift * self.rigid, axis=0)
        gain = np.clip(linear_g / np.maximum(self.a, 1e-30), low, high)
        best = gain * (self.a * gain - 2 * linear_g)
        for direction in self.springs:
            linear_h = samples @ direction - np.sum(self.shift * direction, axis=0)
            cross = np.sum(self.rigid * direction, axis=0)
            c = np.sum(direction**2, axis=0)
            best = spring_profile_adjustment(self.a, c, cross, linear_g, linear_h, best)
        return np.maximum(0., offset + best)

    def evidence(self, samples):
        residual = self.residuals(samples)
        return residual[:, :1] - residual[:, 1:]


def prepare(group):
    pool = Pool(group)
    layouts = choose_layouts(pool)
    rigid = templates(pool)
    softened = [templates(pool, (row, 4 * pool.stiffness)) for row in pool.supports]
    profiles = {name: (layout, SupportFit(layout, rigid, softened)) for name, layout in layouts.items()}
    noisier = {name: Layout(pool, layout.channels, noise_factor=4) for name, layout in layouts.items()}
    high_noise = {name: (layout, SupportFit(layout, rigid, softened)) for name, layout in noisier.items()}
    return pool, profiles, high_noise


def score_arrays(layout, fit, signal, noise, drift=0.):
    draws = layout.draws(signal, noise, drift)
    return {"projection": draws @ layout.directions, "joint_fit": fit.evidence(draws)}


def thresholds_for(groups):
    scores = {}
    for group in groups:
        pool, primary, noisier = prepare(group)
        noise = pool.noise(group, group.cases[0].id, 128)
        signal = pool.apply(np.zeros_like(pool.static.nominal))
        for level, configurations in (("primary", primary), ("noisier", noisier)):
            for name, (layout, fit) in configurations.items():
                for method, evidence in score_arrays(layout, fit, signal, noise).items():
                    scores.setdefault((level, name, method), []).append(evidence.max(axis=1))
    return {key: float(np.quantile(np.concatenate(values), .95)) for key, values in scores.items()}


def damage_states(group, pool):
    for case in group.cases:
        yield case.id, case.area_losses, None
    for row in (pool.supports[1], pool.supports[-1]):
        support = pool.static.fe.nodes[row // 3]
        by_role = {}
        for index in pool.members_near[row]:
            member = int(pool.static.member_ids[index])
            role = pool.static.model.member_roles[member]
            by_role.setdefault(role, []).append(member)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, zlib.crc32(group.id.encode()), support]))
        for role, members in sorted(by_role.items()):
            member = int(rng.choice(members))
            yield f"{group.id}_support{support}_{role}", {member: .20}, (row, role)


def evaluate(group, pool, primary, noisier, thresholds):
    static = pool.static
    second, alternate = pool.supports[1], pool.supports[-1]
    ratio = 6. if group.subtype == "gr1" else 14.
    configurations = (
        (None, 1., "primary", primary, 0.),
        ((second, 7.5 * pool.stiffness), 1.05, "primary", primary, 0.),
        ((alternate, ratio * pool.stiffness), 1.05, "primary", primary, 0.),
        ((second, 7.5 * pool.stiffness), 1.05, "noisier", noisier, 0.),
        ((second, 7.5 * pool.stiffness), 1.05, "primary", primary, 5e-6),
    )
    for state, losses, diagnostic in damage_states(group, pool):
        truth = [static.region_index[region] for region in sorted({group.regions[m] for m in losses})]
        noise = pool.noise(group, state, 48)
        signals = {}
        for scenario, (spring, gain, level, layouts, drift) in zip(SCENARIOS, configurations):
            if diagnostic is not None and (spring is None or spring[0] != diagnostic[0]):
                continue
            key = (spring, gain)
            if key not in signals:
                signals[key] = pool.apply(gain * static.solve(losses, spring) - static.nominal)
            for name, (layout, fit) in layouts.items():
                for method, evidence in score_arrays(layout, fit, signals[key], noise, drift).items():
                    accepted = evidence.max(axis=1) > thresholds[level, name, method]
                    regional = np.column_stack([evidence[:, idx].max(axis=1) for idx in static.region_members])
                    ranked = np.argsort(-regional, axis=1, kind="stable")[:, :LIMIT]
                    covered = np.all([np.any(ranked == region, axis=1) for region in truth], axis=0) if truth else False
                    yield {"state": state, "scenario": scenario, "layout": name, "method": method,
                           "damaged": bool(losses), "role": diagnostic[1] if diagnostic else None,
                           "trials": len(accepted), "accepted": int(accepted.sum()),
                           "hits": int(np.count_nonzero(covered & accepted))}


def rate(rows, numerator):
    count = sum(row["trials"] for row in rows)
    return sum(row[numerator] for row in rows) / count if count else None


def group_metrics(rows):
    health = [r for r in rows if not r["damaged"]]
    damage = [r for r in rows if r["damaged"] and r["role"] is None]
    diagnostic = [r for r in rows if r["role"] is not None]
    accepted = sum(r["accepted"] for r in damage)
    return {"health_false_alarm": rate(health, "accepted"), "damage_alarm": rate(damage, "accepted"),
            "region_effective_coverage": rate(damage, "hits"),
            "region_coverage_given_alarm": sum(r["hits"] for r in damage) / accepted if accepted else None,
            "near_support_coverage": rate(diagnostic, "hits"),
            **{f"near_{role}": rate([r for r in diagnostic if r["role"] == role], "hits")
               for role in ("upper_chord", "lower_chord", "web")}}


def summarize(raw, metadata):
    arranged = {}
    for geometry, records in raw.items():
        lookup = {}
        for row in records:
            lookup.setdefault((row["scenario"], row["layout"], row["method"]), []).append(row)
        arranged[geometry] = {key: group_metrics(rows) for key, rows in lookup.items()}
    summary = {}
    for cohort in ("standard", "heldout_size"):
        selected = [measure for key, measure in arranged.items() if metadata[key]["cohort"] == cohort]
        summary[cohort] = {}
        for scenario in SCENARIOS:
            summary[cohort][scenario] = {}
            for name in ARMS:
                methods = summary[cohort][scenario][name] = {}
                for method in PHYSICAL:
                    measures = [g[scenario, name, method] for g in selected]
                    estimates = {}
                    for key in measures[0]:
                        values = [m[key] for m in measures if m[key] is not None]
                        estimates[key] = bootstrap_group_mean(values, 726) if values else None
                    delta = [g[scenario, name, method]["region_effective_coverage"]
                             - g[scenario, "z18", method]["region_effective_coverage"]
                             for g in selected]
                    estimates["coverage_gain_vs_z18"] = bootstrap_group_mean(delta, 727)
                    methods[method] = estimates
    return summary


def verify_fit(pool, profiles):
    member = int(pool.static.member_ids[0])
    errors = []
    for row in pool.supports:
        for hypothesis, losses in enumerate(({}, {member: .20})):
            signal = pool.apply(1.05 * pool.static.solve(losses, (row, 8.35 * pool.stiffness)) - pool.static.nominal)
            for layout, fit in profiles.values():
                exact = fit.residuals(layout.whiten(signal)[None, :])[0, hypothesis]
                errors.append(float(exact))
    if max(errors) > 1e-8:
        raise ValueError(f"Noiseless profile is inconsistent with FE: {max(errors)}")
    return max(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    groups = list(fixtures())
    verification = verify_archived_responses()
    thresholds = thresholds_for(group for group in groups if group.role == "calibration")
    metadata, raw = {}, {}
    for group in groups:
        pool, primary, noisier = prepare(group)
        metadata[group.id] = {"cohort": group.role, "template": group.subtype, "geometry": group.geometry,
                              "layouts": {name: layout.record() for name, (layout, _) in primary.items()},
                              "ranked_vertical_supports": [pool.static.fe.nodes[row // 3] for row in pool.supports],
                              "health_reference": {"source": "paired_nominal_FE", "reuse": "same_per_geometry_and_draw",
                                                   "error_model": "independent_across_load_and_physical_channel"}}
        if group.role == "development":
            verification[group.id] = verify_fit(pool, primary)
        if group.role in ("standard", "heldout_size"):
            raw[group.id] = list(evaluate(group, pool, primary, noisier, thresholds))
    summary = summarize(raw, metadata)
    end = summary["heldout_size"]["second_support"]
    passing = []
    for name in ("strain18", "support18"):
        for method, results in end[name].items():
            paired = results["coverage_gain_vs_z18"]
            if (results["health_false_alarm"]["mean"] <= .075
                    and results["region_effective_coverage"]["mean"] >= .20
                    and paired["mean"] >= .03 and paired["interval_95"][0] > 0):
                passing.append(f"{name}/{method}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, {"seed": SEED, "groups": metadata, "verification": verification,
                            "thresholds": {"/".join(key): value for key, value in thresholds.items()},
                            "summary": summary, "primary_passing_arms": passing, "test_rows": raw})
    print(f"{len(groups)} geometries, {len(raw)} scored test groups, passing 18-readout upgrades: {passing}")


if __name__ == "__main__":
    main()
