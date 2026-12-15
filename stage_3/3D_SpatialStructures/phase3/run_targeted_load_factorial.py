"""Separate load-design and shortlist-depth effects at the same FE search budget."""
from __future__ import annotations

import argparse
from copy import copy
from itertools import combinations
from pathlib import Path

import numpy as np

from run_fixed_observation_inversion import (
    BOUNDS, COMBINATION_PENALTY, CONDITIONS, Inverse, REFINED_SETS, SHORTLIST,
    confidence, damage_rates, subsets, verify_forward,
)
from run_mixed_static_readouts import Pool, damage_states, fixtures
from run_observation_check import LIMIT, StaticModel, relative_error, save_json, unit_columns
from benchmarks import LoadCase, NodalLoad


SEED = 20261128
DEPTHS = (8, 16)
LOAD_DESIGNS = ("original", "targeted")
ARMS = tuple(f"{name}{depth}" for name in LOAD_DESIGNS for depth in DEPTHS)
ORDER_BUDGET = {2: 28, 3: 56}
EXPECTED_EVALUATIONS = 504
DESIGN_TOLERANCE = 1e-10


def additional_loads(pool):
    fe = pool.static.fe
    model = pool.static.model
    constrained = {restraint.node for restraint in model.restraints}
    xyz = np.asarray(list(model.nodes.values()))
    upper = np.flatnonzero(xyz[:, 2] > (xyz[:, 2].max() + xyz[:, 2].min()) / 2)
    eligible = [i for i in upper if fe.nodes[i] not in constrained]
    center = (xyz[:, :2].min(axis=0) + xyz[:, :2].max(axis=0)) / 2
    nodes = sorted({int(i) for row in pool.supports for i in sorted(
        eligible, key=lambda j: (np.linalg.norm(xyz[j, :2] - xyz[row // 3, :2]), j))[:2]})
    output = []
    for i in nodes:
        sx, sy = np.where(center - xyz[i, :2] >= 0, 1., -1.)
        directions = ((0., 0., -1.), (.8 * sx, 0., -.6), (0., .8 * sy, -.6))
        for label, direction in zip(("z", "xz", "yz"), directions):
            force = tuple(float(x * 2000) for x in direction)
            output.append(LoadCase(f"target_{fe.nodes[i]}_{label}", (NodalLoad(fe.nodes[i], force),)))
    return tuple(output)


class LoadDesign:
    def __init__(self, group, original):
        self.original = original
        self.static = static = StaticModel(group, additional_loads=additional_loads(original))
        self.sensor_positions = np.argmax(original.operator[:6], axis=1)
        self.pair_sd = np.sqrt(2) * original.sigma[:6]
        self.nominal = static.nominal[self.sensor_positions]
        self.regions = np.array([static.region_index[group.regions[int(i)]] for i in static.member_ids])
        self.target_members = {row: np.array([i for i in indices
                                             if static.model.member_roles[int(static.member_ids[i])] == "upper_chord"])
                               for row, indices in original.members_near.items()}
        self.snapshots = {}
        healthy_directions = [self.nominal]
        for row in original.supports:
            for ratio in (10., 20.):
                healthy, _, damaged = static.dictionary((row, ratio * original.stiffness))
                self.snapshots[row, ratio] = (damaged - healthy[..., None])[self.sensor_positions]
                if ratio == 10.:
                    healthy_directions.append(healthy[self.sensor_positions] - self.nominal)
        self.nuisance = np.stack(healthy_directions, axis=-1)
        self.rigid = (static.templates[None][2] - static.nominal[..., None])[self.sensor_positions]

    def whiten(self, values, loads):
        return (values[:, loads, :] / self.pair_sd[..., None]).reshape(18, -1)

    def metrics(self, loads):
        basis, singular, _ = np.linalg.svd(self.whiten(self.nuisance, loads), full_matrices=False)
        active = basis[:, singular > 1e-10 * singular[0]]
        projection = np.eye(18) - active @ active.T
        signal_sizes, wrong_separations = [], []
        for (row, _), snapshot in self.snapshots.items():
            projected = projection @ self.whiten(snapshot, loads)
            upper = self.target_members[row]
            if not len(upper):
                continue
            norms = np.linalg.norm(projected, axis=0)
            projected[:, norms <= DESIGN_TOLERANCE * max(1., float(norms.max()))] = 0.
            directions = unit_columns(projected)
            similarity = directions[:, upper].T @ directions
            other_region = self.regions[upper, None] != self.regions
            nearest = np.clip(np.max(np.where(other_region, similarity, 0.), axis=1), 0., 1.)
            signal = np.linalg.norm(projected[:, upper], axis=0)
            signal_sizes.extend(signal)
            wrong_separations.extend(signal * np.sqrt(1 - nearest**2))
        general = np.linalg.norm(projection @ self.whiten(self.rigid, loads), axis=0)
        return {"upper_health_separation_q25": float(np.quantile(signal_sizes, .25)),
                "upper_wrong_separation_q25": float(np.quantile(wrong_separations, .25)),
                "all_member_norm_q25": float(np.quantile(general, .25))}

    def optimize(self):
        old = self.original.loads
        baseline = self.metrics(old)
        selected_loads, best_metrics = old, baseline
        best_score = baseline["upper_health_separation_q25"] + baseline["upper_wrong_separation_q25"]
        rejected = None
        for extra in range(len(self.original.static.model.loads), len(self.static.model.loads)):
            for slot in range(len(old)):
                loads = (*old[:slot], extra, *old[slot + 1:])
                metric = self.metrics(loads)
                score = metric["upper_health_separation_q25"] + metric["upper_wrong_separation_q25"]
                if (score > best_score + DESIGN_TOLERANCE
                        and metric["all_member_norm_q25"] >= .9 * baseline["all_member_norm_q25"]):
                    rejected = selected_loads
                    selected_loads, best_metrics, best_score = loads, metric, score
                else:
                    rejected = loads
        return selected_loads, rejected, baseline, best_metrics

    def target_pool(self, loads):
        # Only the load slots and their response fields change; channels and noise remain paired.
        target = copy(self.original)
        target.static = self.static
        target.loads = loads
        target.fingerprints = target.apply(self.static.templates[None][1])
        directions = (self.static.nominal,
                      *(self.static.solve({}, (row, 10 * target.stiffness)) - self.static.nominal
                        for row in target.supports))
        target.nuisance = target.apply(np.stack(directions, axis=-1))
        return target

    def verify(self, layout, rejected):
        row = self.original.supports[1]
        stiffness = 10 * self.original.stiffness
        member = int(self.target_members[row][0])
        identifier = int(self.static.member_ids[member])
        full = self.static.solve({identifier: .20}, (row, stiffness))
        expected = self.static.dictionary((row, stiffness))[2][..., member]
        errors = [relative_error(expected[self.sensor_positions][:, loads], full[self.sensor_positions][:, loads])
                  for loads in (layout.loads, rejected)]
        old = self.original.static.nominal
        errors.append(relative_error(self.static.nominal[:, :old.shape[1]], old))
        if max(errors) > 1e-9:
            raise ValueError(f"Load library solve mismatch: {errors}")
        return max(errors)


class BudgetSearch(Inverse):
    def __init__(self, pool, group):
        super().__init__(pool, group)
        self.candidate_positions = {
            (depth, order): np.array(list(combinations(range(depth), order)))
            for depth in DEPTHS for order in ORDER_BUDGET
        }

    def combinations_at_depth(self, samples, shortlist, refined, depth):
        amplitudes = np.full(shortlist[:, :depth].shape, .20)
        amplitudes[:, :SHORTLIST] = refined[..., 0]
        projected_data = samples @ self.layout.projector
        for order, limit in ORDER_BUDGET.items():
            positions = self.candidate_positions[depth, order]
            members = shortlist[:, positions]
            initial = np.clip(amplitudes[:, positions] * (2 / (order + 1)), *BOUNDS)
            proxy = np.einsum("...km,...k->...m", self.layout.projected.T[members], initial / .20)
            proxy_loss = np.sum((projected_data[:, None, :] - proxy)**2, axis=-1)
            exact_set = np.argsort(proxy_loss, axis=1, kind="stable")[:, :limit]
            members = np.take_along_axis(members, exact_set[..., None], axis=1)
            initial = np.take_along_axis(initial, exact_set[..., None], axis=1)
            coarse = self.residuals(samples, members, initial)
            refine_idx = np.argsort(coarse, axis=1, kind="stable")[:, :REFINED_SETS]
            _, improved = self.refine(samples, np.take_along_axis(members, refine_idx[..., None], axis=1),
                                      np.take_along_axis(initial, refine_idx[..., None], axis=1))
            np.put_along_axis(coarse, refine_idx, improved, axis=1)
            yield members, coarse + (order - 1) * COMBINATION_PENALTY

    def predict_depths(self, samples):
        before = self.evaluations
        fixed = self.fixed.residuals(samples)
        shortlist = np.argsort(fixed[:, 1:], axis=1, kind="stable")[:, :max(DEPTHS)]
        singles = shortlist[:, :SHORTLIST, None]
        refined, errors = self.refine(samples, singles, np.full(singles.shape, .20))
        singleton_cost = self.evaluations - before
        baseline_regions = self.regional_residuals(singles, errors)
        results = {}
        for depth in DEPTHS:
            before = self.evaluations
            residual = baseline_regions.copy()
            for members, errors in self.combinations_at_depth(samples, shortlist, refined, depth):
                residual = np.minimum(residual, self.regional_residuals(members, errors))
            order = np.argsort(residual, axis=1, kind="stable")[:, :LIMIT]
            best = np.take_along_axis(residual, order, axis=1)
            ranking = np.where(np.isfinite(best), order, -1)
            cost = self.evaluations - before + singleton_cost
            if cost != EXPECTED_EVALUATIONS * len(samples):
                raise ValueError(f"Depth {depth} exceeded the paired exact budget: {cost}")
            results[depth] = {"scores": fixed[:, 0] - best[:, 0], "ranking": ranking,
                              "shortlist": self.regions[shortlist[:, :depth]], "visited": np.isfinite(residual),
                              "proxy_evaluations": sum(len(self.candidate_positions[depth, order])
                                                       for order in ORDER_BUDGET) * len(samples),
                              "exact_evaluations": cost}
        return results


def prepare(group):
    base = Pool(group)
    load_design = LoadDesign(group, base)
    selected, rejected, original_metrics, target_metrics = load_design.optimize()
    target = load_design.target_pool(selected)
    pools = dict(zip(LOAD_DESIGNS, (base, target)))
    metadata = {}
    for name, pool, metric in zip(LOAD_DESIGNS, pools.values(), (original_metrics, target_metrics)):
        actions = [pool.static.model.loads[i].actions[0] for i in pool.loads]
        metadata[name] = {"load_ids": [pool.static.model.loads[i].id for i in pool.loads],
                          "positions_and_forces": [{"node": x.node, "force_n": x.force} for x in actions],
                          "design_metrics": metric}
    metadata["selected_replacement_count"] = sum(a != b for a, b in zip(selected, base.loads))
    metadata["sensor_nodes"] = [x.identifier for x in base.channels[:6]]
    metadata["slot_sigma_each_readout_m"] = base.sigma[0].tolist()
    if group.role == "development":
        metadata["library_error"] = load_design.verify(target, rejected)
    return {name: BudgetSearch(pool, group) for name, pool in pools.items()}, metadata


def run_comparison(inverses, whitened):
    for name, inverse in inverses.items():
        for depth, result in inverse.predict_depths(whitened[name]).items():
            yield f"{name}{depth}", result


def calibrate(groups):
    samples = {arm: [] for arm in ARMS}
    metadata = {}
    for group in groups:
        inverses, metadata[group.id] = prepare(group)
        base = inverses["original"].pool
        noise = base.noise(group, group.cases[0].id, 64)
        healthy = np.zeros_like(base.apply(base.static.nominal))
        whitened = {name: inv.layout.draws(healthy, noise) for name, inv in inverses.items()}
        for arm, result in run_comparison(inverses, whitened):
            samples[arm].append(result["scores"])
    return {arm: float(np.quantile(np.concatenate(scores), .95)) for arm, scores in samples.items()}, metadata


def evaluate(group, inverses, thresholds):
    base = inverses["original"].pool
    scenarios = ((base.supports[1], 7.5), (base.supports[-1], 6. if group.subtype == "gr1" else 14.))
    for state, losses, diagnostic in damage_states(group, base):
        noise = base.noise(group, state, 8)
        truth = sorted({base.static.region_index[group.regions[member]] for member in losses})
        for scenario, (site, ratio) in zip(CONDITIONS, scenarios):
            if diagnostic and site != diagnostic[0]:
                continue
            signals, whitened = {}, {}
            for name, inverse in inverses.items():
                pool = inverse.pool
                static = pool.static
                signal = 1.05 * static.solve(losses, (site, ratio * pool.stiffness)) - static.nominal
                signals[name] = pool.apply(signal)
                whitened[name] = inverse.layout.draws(signals[name], noise)
            methods = {}
            for arm, run in run_comparison(inverses, whitened):
                accepted = run["scores"] > thresholds[arm]
                ranks = run["ranking"]
                covered = np.all([np.any(ranks == region, axis=1) for region in truth], axis=0) if truth else False
                retained = np.all([np.any(run["shortlist"] == region, axis=1) for region in truth], axis=0) if truth else None
                visited = np.all(run["visited"][:, truth], axis=1) if truth else None
                methods[arm] = {"trials": len(accepted), "alarms": int(accepted.sum()),
                                "covers": int(np.count_nonzero(accepted & covered)),
                                "full_region_shortlist_recall": float(retained.mean()) if truth else None,
                                "full_region_exact_visit": float(visited.mean()) if truth else None,
                                "exact_evaluations": run["exact_evaluations"],
                                "proxy_evaluations": run["proxy_evaluations"]}
            diagnostic_distances = None
            if diagnostic:
                diagnostic_distances = {}
                for name, inverse in inverses.items():
                    detection, confusion, _ = inverse.diagnose(inverse.layout.whiten(signals[name]), losses, truth, True)
                    diagnostic_distances[name] = {"health": detection, "wrong_region": confusion}
            yield {"scenario": scenario, "state": state, "count": len(losses), "true_region_indices": truth,
                   "role_diagnostic": diagnostic[1] if diagnostic else None, "methods": methods,
                   "distances": diagnostic_distances}


def summarize(raw, metadata):
    effects = {"load_at_8": ("targeted8", "original8"), "load_at_16": ("targeted16", "original16"),
               "depth_original": ("original16", "original8"), "depth_targeted": ("targeted16", "targeted8"),
               "combined": ("targeted16", "original8")}
    output = {}
    for cohort in ("standard", "heldout_size"):
        results = output[cohort] = {}
        for scenario in CONDITIONS:
            groups = [subsets([row for row in rows if row["scenario"] == scenario])
                      for name, rows in raw.items() if metadata[name]["cohort"] == cohort]
            conditions = results[scenario] = {}
            for target in groups[0]:
                rows = [group[target] for group in groups if group[target]]
                if not rows:
                    continue
                raw_rates = {arm: [damage_rates(group, arm) for group in rows] for arm in ARMS}
                metric = conditions[target] = {
                    arm: {field: confidence([entry[field] for entry in raw_rates[arm]])
                          for field in raw_rates[arm][0]} for arm in ARMS}
                if target == "healthy":
                    continue
                for arm in ARMS:
                    for field in ("full_region_shortlist_recall", "full_region_exact_visit"):
                        metric[arm][field] = confidence(
                            [float(np.mean([r["methods"][arm][field] for r in group])) for group in rows])
                coverage = {arm: np.asarray([x["coverage"] for x in values])
                            for arm, values in raw_rates.items()}
                differences = {key: coverage[a] - coverage[b] for key, (a, b) in effects.items()}
                differences["interaction"] = differences["depth_targeted"] - differences["depth_original"]
                metric["paired_gain"] = {key: confidence(values) for key, values in differences.items()}
                if rows[0][0]["distances"] is not None:
                    metric["distances"] = {name: {key: confidence([
                        float(np.mean([r["distances"][name][key] for r in group])) for group in rows])
                        for key in ("health", "wrong_region")} for name in LOAD_DESIGNS}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = list(fixtures(SEED, "p3target"))
    thresholds, metadata = calibrate(group for group in groups if group.role == "calibration")
    raw = {}
    for group in groups:
        if group.role == "calibration":
            continue
        inverses, metadata[group.id] = prepare(group)
        if group.role == "development":
            metadata[group.id]["low_rank_error"] = max(verify_forward(group, inv) for inv in inverses.values())
        else:
            raw[group.id] = list(evaluate(group, inverses, thresholds))
        print(f"{group.id}: {group.role} complete", flush=True)
    for group in groups:
        metadata[group.id].update(cohort=group.role, template=group.subtype, geometry=group.geometry)
    summary = summarize(raw, metadata)
    primary = summary["heldout_size"]["second_support"]
    passing = []
    for arm, effect in (("targeted8", "load_at_8"), ("original16", "depth_original"), ("targeted16", "combined")):
        arm_gain = primary["random"]["paired_gain"][effect]
        if (primary["healthy"][arm]["alarm"]["mean"] <= .075
                and primary["random"][arm]["coverage"]["mean"] >= .20
                and arm_gain["mean"] >= .03 and arm_gain["interval_95"][0] > 0):
            passing.append(arm)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, {"seed": SEED, "groups": metadata, "thresholds": thresholds,
                            "passing": passing, "summary": summary, "test_rows": raw})
    print(f"{len(raw)} scored geometries; passing arms: {passing}", flush=True)


if __name__ == "__main__":
    main()
