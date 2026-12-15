"""Evaluate frozen measurement and interference controls on new mother geometries."""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import sys
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
from analyze_pilot import bootstrap_group_mean, load_record, response_vector, spatial_nodes
from pilot_models import case_group, grid_geometry, groups, truss_geometry
from benchmarks import LoadCase, NodalLoad
from physics import AxialFE, relative_error
from run_phase1 import save_json


SEED = 20261122
METHODS = ("energy", "projection", "joint_fe")
SCENARIOS = ("nominal", "load", "support", "combined", "unmodeled_support")
LAYOUTS = ("original", "repeat", "joint")
LIMIT = 3
SIGMA = .01


def new_groups(seed=SEED, experiment="p3", splits=(("development", 2), ("calibration", 3), ("test", 6))):
    roles = [role for role, count in splits for _ in range(count)]
    for family, builder in enumerate((truss_geometry, grid_geometry)):
        for variant in range(2):
            for number, role in enumerate(roles):
                prefix = ("tr", "gr")[family]
                name = f"{experiment}_{prefix}{variant + 1}_{number + 1:02}"
                rng = np.random.default_rng(np.random.SeedSequence([seed, family, variant, number]))
                model, regions, geometry = builder(name, variant, rng)
                yield case_group(model, regions, geometry, f"{prefix}{variant + 1}", role, rng)


def extra_loads(model):
    used = {model.loads[0].actions[0].node}
    constrained = {r.node for r in model.restraints if r.axis == (0., 0., 1.)}
    height = np.array(list(model.nodes.values()))[:, 2]
    eligible = [node for node, xyz in model.nodes.items()
                if xyz[2] > (height.max() + height.min()) / 2 and node not in constrained]
    xy = np.array([model.nodes[node][:2] for node in eligible])
    xy = (xy - xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1e-9)
    loads = []
    for location in ((.25, .25), (.75, .25), (.70, .80)):
        index = min((i for i, node in enumerate(eligible) if node not in used),
                    key=lambda i: np.linalg.norm(xy[i] - location))
        node = eligible[index]
        used.add(node)
        loads.append(LoadCase(f"vertical_{len(loads) + 1}", (NodalLoad(node, (0., 0., -2000.)),)))
    return tuple(loads)


class StaticModel:
    def __init__(self, group, *, additional_loads=(), design_loads=True):
        healthy = group.cases[0]
        extra = extra_loads(healthy.model) if design_loads else ()
        loads = healthy.model.loads + extra + tuple(additional_loads)
        self.model = model = replace(healthy.model, loads=loads)
        self.fe = fe = AxialFE(replace(healthy, model=model))
        self.force = np.zeros((fe.n, len(model.loads)))
        for index, load in enumerate(model.loads):
            for action in load.actions:
                row = 3 * fe.rows[action.node]
                self.force[row:row + 3, index] += action.force
        self.nominal = self.solve({})
        self.scale = np.sqrt(np.mean(self.nominal**2, axis=0))
        reactions = fe.stiffness @ self.nominal[:, :3] - self.force[:, :3]
        vertical = [3 * fe.rows[r.node] + 2 for r in model.restraints if r.axis == (0., 0., 1.)]
        self.sites = sorted(vertical, key=lambda i: -np.linalg.norm(reactions[i]))[:2]
        stiffness = float(np.median(fe.axial_stiffness))
        self.spring = (self.sites[0], 10 * stiffness)
        self.other_spring = (self.sites[1], 5 * stiffness)
        self.member_ids = np.array([e.member_id for e in model.elements])
        self.regions = sorted(set(group.regions.values()))
        self.region_members = [np.flatnonzero([group.regions[i] == name for i in self.member_ids])
                               for name in self.regions]
        self.region_index = {name: i for i, name in enumerate(self.regions)}
        self.support_members = [{e.member_id for e in model.elements if fe.nodes[i // 3] in e.nodes}
                                for i in self.sites]
        self.templates = {spring: self.dictionary(spring) for spring in (None, self.spring)}
        member = int(self.member_ids[0])
        self.dictionary_error = max(relative_error(single[:, :, 0], self.solve({member: .20}, spring))
                                    for spring, (_, _, single) in self.templates.items())
        if self.dictionary_error >= 1e-9:
            raise ValueError(f"{group.id}: exact dictionary mismatch")

    def system(self, spring):
        fe = self.fe
        if spring is None:
            return fe.free, fe.reduced
        row, stiffness = spring
        basis = np.column_stack((fe.free, np.eye(fe.n)[:, row]))
        reduced = basis.T @ fe.stiffness @ basis
        reduced[-1, -1] += stiffness
        return basis, reduced

    def solve(self, losses, spring=None):
        basis, reduced = self.system(spring)
        if losses:
            fe = self.fe
            indices = [i for i, e in enumerate(self.model.elements) if e.member_id in losses]
            compatible = fe.compatibility[indices] @ basis
            drop = fe.axial_stiffness[indices] * [losses[self.model.elements[i].member_id] for i in indices]
            reduced = reduced - compatible.T @ (drop[:, None] * compatible)
        return basis @ np.linalg.solve(reduced, basis.T @ self.force)

    def dictionary(self, spring, loss_fraction=.20):
        basis, reduced = self.system(spring)
        fe = self.fe
        base = basis @ np.linalg.solve(reduced, basis.T @ self.force)
        gain = basis @ np.linalg.solve(reduced, (fe.compatibility @ basis).T)
        stretch = (fe.compatibility @ base).T
        drop = loss_fraction * fe.axial_stiffness
        derivative = gain[:, None, :] * (stretch * drop)[None, :, :]
        leverage = np.einsum("ij,ji->i", fe.compatibility, gain)
        return base, derivative, base[:, :, None] + derivative / (1 - drop * leverage)


def unit_columns(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=0), 1e-30)


class Readouts:
    def __init__(self, static, nodes, loads, repeated=False, *, support_deltas=None):
        self.static = static
        self.nodes, self.loads = np.asarray(nodes), tuple(loads)
        self.load_rows = np.repeat(loads, len(nodes))
        self.node_rows = np.tile(nodes, 3)
        self.rows = 3 * self.node_rows + 2
        self.repetitions = np.repeat(np.arange(3) if repeated else np.zeros(3, dtype=int), len(nodes))
        same_channel = (self.load_rows[:, None] == self.load_rows) & (self.rows[:, None] == self.rows)
        covariance = SIGMA**2 * (np.eye(len(self.rows)) + same_channel)
        eigen, basis = np.linalg.eigh(covariance)
        self.whiten = (basis / np.sqrt(eigen)) @ basis.T
        self.scale = static.scale[self.load_rows]
        nominal, derivative, _ = static.templates[None]
        if support_deltas is None:
            softened, _, _ = static.templates[static.spring]
            support_deltas = (softened - nominal,)
        nuisance = self.read(np.stack((nominal, *support_deltas), axis=-1))
        vectors, values, _ = np.linalg.svd(nuisance, full_matrices=False)
        span = vectors[:, values > values[0] * 1e-10]
        self.projector = np.eye(len(self.rows)) - span @ span.T
        self.fingerprints = self.read(derivative)
        self.projected = self.projector @ self.fingerprints

    def read(self, displacement):
        channels = displacement[self.rows, self.load_rows]
        return self.whiten @ (channels / self.scale.reshape((-1,) + (1,) * (channels.ndim - 1)))

    def diagnostics(self):
        regions = np.column_stack([self.projected[:, idx].mean(axis=1) for idx in self.static.region_members])
        usable = np.linalg.norm(regions, axis=0) > 1e-10
        directions = unit_columns(regions[:, usable])
        similarity = directions.T @ directions
        pairs = similarity[np.triu_indices(len(similarity), 1)]
        norms = np.linalg.norm(self.fingerprints, axis=0)
        active = norms > 1e-10
        return (int(np.count_nonzero(np.linalg.svd(regions, compute_uv=False) >= 1)),
                float(np.quantile(pairs, .95)) if len(pairs) else 1.,
                float(np.median(np.linalg.norm(self.projected[:, active], axis=0) / norms[active])))

    def draw(self, delta, reference, current):
        noise = current[:, self.repetitions, self.load_rows, self.node_rows]
        noise -= reference[:, self.load_rows, self.node_rows]
        return self.read(delta) + SIGMA * noise @ self.whiten.T

    def rank(self, observations):
        raw = observations @ unit_columns(self.fingerprints)
        projected = observations @ unit_columns(self.projected)
        joint, joint_evidence = self.fit(observations)
        for method, alarm, evidence in (
            ("energy", np.sum(observations**2, axis=1), raw),
            ("projection", projected.max(axis=1), projected),
            ("joint_fe", joint, joint_evidence),
        ):
            regional = np.column_stack([evidence[:, idx].max(axis=1) for idx in self.static.region_members])
            yield method, alarm, np.argsort(-regional, axis=1, kind="stable")[:, :LIMIT]

    def fit(self, observations):
        nominal = self.read(self.static.nominal)[:, None]
        reference = np.concatenate(
            [self.read(np.concatenate((base[:, :, None], singles), axis=2))
             for base, _, singles in self.static.templates.values()], axis=1)
        residual = observations[:, :, None] - (reference - nominal)
        energy = np.sum(reference**2, axis=0)
        cross = np.einsum("nri,ri->ni", residual, reference)
        amplitude = np.clip(cross / np.maximum(energy, 1e-30), -.08, .08)
        fit = (np.sum(residual**2, axis=1) - 2 * amplitude * cross + amplitude**2 * energy)
        best = fit.reshape(len(observations), 2, -1).min(axis=1)
        evidence = best[:, :1] - best[:, 1:]
        return evidence.max(axis=1), evidence


def guided_layout(static, loads, eligible):
    _, derivative, _ = static.templates[None]
    region_means = np.stack([derivative[:, :, idx].mean(axis=2) for idx in static.region_members], axis=-1)
    matrix = region_means[3 * eligible[:, None] + 2, np.asarray(loads)[None, :]]
    matrix /= (np.sqrt(2) * SIGMA * static.scale[list(loads)])[None, :, None]
    gram = np.einsum("nlr,nls->nrs", matrix, matrix)
    information = np.eye(len(static.regions))
    remaining = list(range(len(eligible)))
    selected = []
    for _ in range(6):
        best = max(remaining, key=lambda i: np.linalg.slogdet(information + gram[i])[1])
        information += gram[best]
        selected.append(best)
        remaining.remove(best)
    return eligible[selected]


def designs(static, *, support_deltas=None):
    distributed = spatial_nodes(static, 6)
    fixed = {r.node for r in static.model.restraints}
    eligible = np.array([i for i, node in enumerate(static.model.nodes) if node not in fixed])
    original = Readouts(static, distributed, (0, 1, 2))
    repeated = Readouts(static, distributed, (0, 0, 0), repeated=True)
    best, best_key = None, (-1, -np.inf, -np.inf)
    for loads in combinations(range(len(static.model.loads)), 3):
        for nodes in (distributed, guided_layout(static, loads, eligible)):
            readouts = Readouts(static, nodes, loads, support_deltas=support_deltas)
            rank, similarity, retention = readouts.diagnostics()
            key = (rank, -round(similarity, 12), round(retention, 12))
            if key > best_key:
                best, best_key = readouts, key
    return dict(zip(LAYOUTS, (original, repeated, best)))


def innovations(group, state, static, count):
    key = zlib.crc32(f"{group.id}/{state}".encode())
    rng_reference = np.random.default_rng(np.random.SeedSequence([SEED, zlib.crc32(group.id.encode())]))
    rng_current = np.random.default_rng(np.random.SeedSequence([SEED, key]))
    shape = (len(static.model.loads), len(static.model.nodes))
    return rng_reference.standard_normal((count, *shape)), rng_current.standard_normal((count, 3, *shape))


def group_design_record(group, readouts):
    static = next(iter(readouts.values())).static
    records = {}
    for name, arm in readouts.items():
        rank, similarity, retention = arm.diagnostics()
        records[name] = {"sensor_nodes": [list(static.model.nodes)[i] for i in arm.nodes],
                         "load_case_ids": [static.model.loads[i].id for i in arm.loads],
                         "load_nodes": [static.model.loads[i].actions[0].node for i in arm.loads],
                         "effective_rank": rank, "region_cosine_p95": similarity,
                         "member_signal_retention": retention}
    return {"role": group.role, "template": group.subtype, "family": static.model.family,
            "geometry": group.geometry, "layout": records,
            "perturbed_support_nodes": [static.fe.nodes[i // 3] for i in static.sites],
            "max_dictionary_error": static.dictionary_error}


def evaluate(group, readouts, thresholds):
    static = next(iter(readouts.values())).static
    scenarios = dict(zip(SCENARIOS, ((None, 1.), (None, 1.05), (static.spring, 1.),
                                     (static.spring, 1.05), (static.other_spring, 1.))))
    rows = []
    for case in group.cases:
        noise = innovations(group, case.id, static, 48)
        truth = [static.region_index[r] for r in sorted({group.regions[i] for i in case.area_losses})]
        for scenario, (spring, gain) in scenarios.items():
            support_members = static.support_members[int(scenario == "unmodeled_support")]
            delta = gain * static.solve(case.area_losses, spring) - static.nominal
            for layout, arm in readouts.items():
                for method, alarm, ranking in arm.rank(arm.draw(delta, *noise)):
                    accepted = alarm > thresholds[layout][method]
                    hit = np.all([np.any(ranking == r, axis=1) for r in truth], axis=0) if truth else False
                    rows.append({"scenario": scenario, "layout": layout, "method": method, "case": case.id,
                                 "damaged": bool(truth), "near_support": bool(support_members & case.area_losses.keys()),
                                 "trials": len(alarm), "alarms": int(accepted.sum()),
                                 "hits": int(np.count_nonzero(hit & accepted)),
                                 "candidate_count": int(accepted.sum()) * ranking.shape[1]})
    return rows


def group_metrics(group_rows, layout, method, scenario):
    rows = [r for r in group_rows if (r["layout"], r["method"], r["scenario"]) == (layout, method, scenario)]
    healthy = next(r for r in rows if not r["damaged"])
    damage = [r for r in rows if r["damaged"]]
    trials = sum(r["trials"] for r in damage)
    alarms = sum(r["alarms"] for r in damage)
    hits = sum(r["hits"] for r in damage)
    near = [r for r in damage if r["near_support"]]
    return {"health_false_alarm": healthy["alarms"] / healthy["trials"],
            "damage_alarm": alarms / trials, "not_alarmed": 1 - alarms / trials,
            "effective_region_coverage": hits / trials,
            "coverage_given_alarm": hits / alarms if alarms else None,
            "candidates_given_alarm": sum(r["candidate_count"] for r in damage) / alarms if alarms else None,
            "near_support_coverage": sum(r["hits"] for r in near) / sum(r["trials"] for r in near) if near else None}


def summarize(results, metadata):
    families = {}
    for family in sorted({metadata[key]["family"] for key in results}):
        selected = [rows for key, rows in results.items() if metadata[key]["family"] == family]
        summary = {}
        for layout in LAYOUTS:
            summary[layout] = {}
            for method in METHODS:
                summary[layout][method] = {}
                for scenario in SCENARIOS:
                    measures = [group_metrics(rows, layout, method, scenario) for rows in selected]
                    stats = {}
                    for name in measures[0]:
                        values = [m[name] for m in measures if m[name] is not None]
                        stats[name] = bootstrap_group_mean(values, 311) if values else None
                    summary[layout][method][scenario] = stats
        improvements = [group_metrics(rows, "joint", "projection", "combined")["effective_region_coverage"]
                        - group_metrics(rows, "original", "projection", "combined")["effective_region_coverage"]
                        for rows in selected]
        families[family] = {"groups": len(selected), "conditions": summary,
                            "paired_joint_minus_original_combined_projection": bootstrap_group_mean(improvements, 400)}
    return families


def verify_archived_responses():
    base = Path(__file__).resolve().parents[1] / "phase2" / "results" / "pilot"
    errors = {}
    for group in groups():
        if group.id not in {"tr1_01", "gr1_01"}:
            continue
        case = group.cases[0]
        static = StaticModel(group)
        values = response_vector(load_record(base / group.id, case.id), case.model)
        estimate = static.nominal[:, :3].T.ravel()
        errors[group.id] = relative_error(estimate, values[:len(estimate)])
    if set(errors) != {"tr1_01", "gr1_01"} or max(errors.values()) >= 1e-9:
        raise ValueError(f"Phase 2 APDL comparison failed: {errors}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    apdl_errors = verify_archived_responses()
    metadata, calibration, test = {}, {}, {}
    fixtures = list(new_groups())
    for group in fixtures:
        if group.role == "test":
            continue
        static = StaticModel(group)
        readouts = designs(static)
        metadata[group.id] = group_design_record(group, readouts)
        if group.role == "calibration":
            noise = innovations(group, group.cases[0].id, static, 128)
            for layout, arm in readouts.items():
                for method, scores, _ in arm.rank(arm.draw(np.zeros_like(static.nominal), *noise)):
                    calibration.setdefault((static.model.family, layout, method), []).extend(scores)
    thresholds = {
        family: {layout: {method: float(np.quantile(calibration[family, layout, method], .95))
                          for method in METHODS} for layout in LAYOUTS}
        for family in sorted({key[0] for key in calibration})
    }
    for group in fixtures:
        if group.role != "test":
            continue
        static = StaticModel(group)
        readouts = designs(static)
        metadata[group.id] = group_design_record(group, readouts)
        test[group.id] = evaluate(group, readouts, thresholds[static.model.family])
    families = summarize(test, metadata)
    passes = [f"{layout}/{method}" for layout in LAYOUTS for method in METHODS
              if all(f["conditions"][layout][method][scenario]["health_false_alarm"]["mean"] <= .075
                     and f["conditions"][layout][method][scenario]["effective_region_coverage"]["mean"] >= .20
                     for f in families.values() for scenario in SCENARIOS[:4])]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, {"seed": SEED, "apdl_relative_errors": apdl_errors, "groups": metadata,
                            "thresholds": thresholds, "families": families,
                            "passing_physical_baselines": passes, "test_rows_by_geometry": test})
    print(f"{len(metadata)} mother geometries, {len(test)} evaluation groups, passes: {passes}")


if __name__ == "__main__":
    main()
