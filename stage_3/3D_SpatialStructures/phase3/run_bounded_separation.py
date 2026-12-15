"""Screen static measurements using independently fitted healthy and wrong-region models."""
from __future__ import annotations

import argparse
from copy import copy
from dataclasses import dataclass, replace
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from run_fixed_observation_inversion import CONDITIONS, Inverse, confidence, damage_rates, subsets, verify_forward
from run_mixed_static_readouts import GAIN_LIMIT, Pool, SupportFit, damage_states, spring_profile_adjustment
from run_observation_check import StaticModel, case_group, grid_geometry, save_json
from run_targeted_load_factorial import additional_loads


SEED = 20261129
CLASSES = ("one_load", "two_loads", "direction")
LEVELS = (.025, .10, .20, .35, .55)
GUARD_ROLES = ("web", "remote")
MIN_GAIN = .25
TOLERANCE = 1e-9


def fixtures(seed=SEED, prefix="p3bound", development_per_template=2):
    for variant in range(2):
        for cohort, (phase, count) in enumerate(
            (("development", development_per_template), ("calibration", 4), ("test", 10))
        ):
            for index in range(count):
                rng = np.random.default_rng(np.random.SeedSequence([seed, variant, cohort, index]))
                template = f"gr{variant + 1}"
                name = f"{prefix}_{template}_{phase}_{index + 1:02}"
                model, regions, geometry = grid_geometry(name, variant, rng, shape=(6, 5))
                yield case_group(model, regions, geometry, template, phase, rng)


@dataclass(frozen=True)
class Plan:
    loads: tuple
    sensors: tuple


@dataclass(frozen=True)
class Probe:
    site: int
    ratio: float
    member: int
    region: int
    role: str


class Design:
    def __init__(self, group, *, include_load_alternatives=True):
        self.group = group
        self.base = base = Pool(group)
        self.static = static = (StaticModel(group, additional_loads=additional_loads(base))
                                if include_load_alternatives else base.static)
        node_rows = np.argmax(base.operator[:6], axis=1) // 3 * 3
        self.dofs = np.r_[node_rows + 2, np.column_stack((node_rows, node_rows + 1)).ravel()]
        self.original = Plan(base.loads, tuple(range(6)))
        self.pair_noise = np.sqrt(2) * base.sigma[:6]
        self.reference = static.nominal[self.dofs]
        self.regions = np.array([static.region_index[group.regions[int(member)]] for member in static.member_ids])
        self.springs = [(row, 4 * base.stiffness) for row in base.supports]
        self.model_regions = np.tile(self.regions, len(LEVELS))
        self.model_members = np.tile(np.arange(len(self.regions)), len(LEVELS))
        self.model_losses = np.repeat(LEVELS, len(self.regions))
        self.bank = []
        for spring in (None, *self.springs):
            healthy, _, _ = static.templates[None] if spring is None else static.dictionary(spring)
            variants = [static.dictionary(spring, loss)[2][self.dofs] for loss in LEVELS]
            self.bank.append(np.concatenate((healthy[self.dofs, :, None], *variants), axis=2))
        healthy_10 = [static.dictionary((row, 10 * base.stiffness))[0] for row in base.supports]
        self.nuisance = np.stack((static.nominal, *(u - static.nominal for u in healthy_10)), axis=-1)
        self.probes, self.true_deltas = self.make_probes()
        self.upper_by_site = [
            np.array([i for i, p in enumerate(self.probes) if p.site == row and p.role == "upper_chord"])
            for row in base.supports
        ]
        self.guard_indices = {role: np.array([i for i, p in enumerate(self.probes) if p.role == role])
                              for role in GUARD_ROLES}

    def make_probes(self):
        base = self.base
        static = self.static
        roles = static.model.member_roles
        all_near = set(base.near_indices)
        remote_by_region = [[i for i in indices if i not in all_near] for indices in static.region_members]
        remote_by_region = [indices for indices in remote_by_region if indices]
        probes, signals = [], []
        for position, row in enumerate(base.supports):
            near = base.members_near[row]
            upper = [i for i in near if roles[int(static.member_ids[i])] == "upper_chord"]
            web = [i for i in near if roles[int(static.member_ids[i])] == "web"]
            remote = remote_by_region[position % len(remote_by_region)]
            targets = [(member, "upper_chord") for member in upper]
            targets += [(web[len(web) // 2], "web"), (remote[len(remote) // 2], "remote")]
            for ratio in (10., 20.):
                _, _, injured = static.dictionary((row, ratio * base.stiffness))
                for member, role in targets:
                    probes.append(Probe(row, ratio, member, int(self.regions[member]), role))
                    signals.append(1.05 * injured[self.dofs, :, member] - self.reference)
        return probes, np.stack(signals, axis=-1)

    def alternatives(self, category):
        plan = self.original
        if category == "direction":
            for sensor in range(6):
                for component in (0, 1):
                    index = 6 + 2 * sensor + component
                    yield Plan(plan.loads, (*plan.sensors[:sensor], index, *plan.sensors[sensor + 1:]))
            return
        count = 1 if category == "one_load" else 2
        reserved = range(len(self.base.static.model.loads), len(self.static.model.loads))
        actions = [load.actions[0] for load in self.static.model.loads]
        for positions in combinations(range(3), count):
            for replacements in permutations(reserved, count):
                loads = list(plan.loads)
                for position, index in zip(positions, replacements):
                    loads[position] = index
                if len({(actions[i].node, actions[i].force) for i in loads}) == 3:
                    yield Plan(tuple(loads), plan.sensors)

    def select(self, field, plan):
        return field[np.asarray(plan.sensors)[:, None], np.asarray(plan.loads)[None, :]]

    @staticmethod
    def noise_multiplier(sensors, horizontal_sd_ratio):
        return np.where(np.asarray(sensors) >= 6, horizontal_sd_ratio, 1.)

    def healthy_distances(self, plans, *, horizontal_sd_ratio=1.):
        sensors = np.asarray([p.sensors for p in plans])
        loads = np.asarray([p.loads for p in plans])
        pair_noise = self.pair_noise[None, ...] * self.noise_multiplier(sensors, horizontal_sd_ratio)[..., None]

        def white(field):
            selected = field[sensors[:, :, None], loads[:, None, :]]
            return (selected / pair_noise[..., None]).reshape(len(plans), 18, -1)

        difference = white(self.true_deltas)
        rigid = white(self.bank[0][..., :1])
        a = np.sum(rigid**2, axis=1)
        linear_g = np.sum(difference * rigid, axis=1)
        gain = np.clip(linear_g / np.maximum(a, 1e-30), -GAIN_LIMIT, GAIN_LIMIT)
        best = gain * (a * gain - 2 * linear_g)
        for bank in self.bank[1:]:
            direction = white(bank[..., :1]) - rigid
            c = np.sum(direction**2, axis=1)
            cross = np.sum(rigid * direction, axis=1)
            linear_h = np.sum(difference * direction, axis=1)
            best = spring_profile_adjustment(a, c, cross, linear_g, linear_h, best)
        return np.sqrt(np.maximum(0., np.sum(difference**2, axis=1) + best))

    def replacement_pool(self, plan, *, horizontal_sd_ratio=1.):
        pool = copy(self.base)
        pool.static = self.static
        pool.loads = plan.loads
        rows = self.dofs[list(plan.sensors)]
        pool.operator = self.base.operator.copy()
        pool.operator[:6] = np.eye(self.static.fe.n)[rows]
        pool.sigma = self.base.sigma.copy()
        pool.sigma[:6] *= self.noise_multiplier(plan.sensors, horizontal_sd_ratio)[:, None]
        pool.channels = self.base.channels.copy()
        for slot, row in enumerate(rows):
            pool.channels[slot] = replace(pool.channels[slot], operator=pool.operator[slot],
                                         direction=tuple(float(x) for x in np.eye(3)[row % 3]),
                                         sigma=pool.sigma[slot])
        pool.fingerprints = pool.apply(self.static.templates[None][1])
        pool.nuisance = pool.apply(self.nuisance)
        return pool

    def inverse(self, plan, *, horizontal_sd_ratio=1., calibration=None):
        return Inverse(self.replacement_pool(plan, horizontal_sd_ratio=horizontal_sd_ratio), self.group,
                       calibration=calibration)

    def full_distances(self, plan, healthy, *, horizontal_sd_ratio=1.):
        inverse = self.inverse(plan, horizontal_sd_ratio=horizontal_sd_ratio)
        bank = [self.select(profile, plan) for profile in self.bank]
        samples = self.select(self.true_deltas, plan)
        samples = (samples / inverse.layout.scale[..., None]).reshape(18, -1).T
        profile = SupportFit(inverse.layout, bank[0], bank[1:])
        residuals = profile.residuals(samples)
        if not np.allclose(residuals[:, 0], healthy**2, atol=1e-8, rtol=1e-9):
            raise ValueError("Batched and individual healthy fits disagree")
        true_columns = 1 + LEVELS.index(.20) * len(self.regions) + np.array([p.member for p in self.probes])
        if residuals[np.arange(len(true_columns)), true_columns].max() > 1e-8:
            raise ValueError("Known probe response did not fit its admitted physical hypothesis")
        allowed = np.array([self.model_regions != p.region for p in self.probes])
        wrong = np.where(allowed, residuals[:, 1:], np.inf)
        best = np.argsort(wrong, axis=1, kind="stable")[:, :2]
        _, refined = inverse.refine(samples, self.model_members[best, None], self.model_losses[best, None])
        return np.sqrt(np.minimum(np.min(wrong, axis=1), refined.min(axis=1)))

    def lower_tail(self, distances):
        return np.mean([np.quantile(distances[..., indices], .25, axis=-1)
                        for indices in self.upper_by_site], axis=0)

    def metrics(self, healthy, wrong):
        result = {}
        for name, values in (("healthy", healthy), ("wrong_region", wrong)):
            upper = np.concatenate(self.upper_by_site)
            result[name] = {"upper_site_mean_q25": float(self.lower_tail(values)),
                            "upper_pooled_q25": float(np.quantile(values[upper], .25)),
                            "upper_below_one": float(np.mean(values[upper] < 1.)),
                            "upper_near_zero": float(np.mean(values[upper] < 1e-6)),
                            "upper_site_q25": [float(np.quantile(values[ix], .25)) for ix in self.upper_by_site],
                            "guard_medians": {role: float(np.median(values[ix])) for role, ix in self.guard_indices.items()}}
        return result

    def shortlist(self, category, baseline):
        plans = list(self.alternatives(category))
        distances = np.concatenate([self.healthy_distances(plans[start:start + 96])
                                    for start in range(0, len(plans), 96)], axis=0)
        guards = np.logical_and.reduce([
            np.median(distances[:, ix], axis=1) >= .9 * baseline["healthy"]["guard_medians"][role] - TOLERANCE
            for role, ix in self.guard_indices.items()
        ])
        order = np.argsort(-self.lower_tail(distances), kind="stable")
        selected = [i for i in order if guards[i]][:12]
        rejected = next((i for i in reversed(order) if i not in selected), None)
        return len(plans), int(guards.sum()), [(plans[i], distances[i]) for i in selected], (
            (plans[rejected], distances[rejected]) if rejected is not None else None)

    def record(self, plan, healthy, wrong, *, horizontal_sd_ratio=1.):
        loads = [self.static.model.loads[i] for i in plan.loads]
        sigma = self.base.sigma[:6] * self.noise_multiplier(plan.sensors, horizontal_sd_ratio)[:, None]
        return {"plan": {"slots": list(plan.loads), "sensor_rows": list(plan.sensors)},
                "load_ids": [load.id for load in loads],
                "load_actions": [{"node": load.actions[0].node, "force_n": load.actions[0].force} for load in loads],
                "channels": [{"node": self.static.fe.nodes[row // 3], "axis": "XYZ"[row % 3],
                              "sd_m_each_acquisition": sigma[i].tolist()}
                             for i, row in enumerate(self.dofs[list(plan.sensors)])],
                "metrics": self.metrics(healthy, wrong), "probe_healthy_distances": healthy.tolist(),
                "probe_wrong_distances": wrong.tolist()}

    def run(self, categories=CLASSES):
        health = self.healthy_distances([self.original])[0]
        original = self.record(self.original, health, self.full_distances(self.original, health))
        probes = [{"support_node": int(self.static.fe.nodes[p.site // 3]), "spring_ratio": p.ratio,
                   "physical_member_id": int(self.static.member_ids[p.member]),
                   "region": self.static.regions[p.region], "role": p.role} for p in self.probes]
        output = {"original": original, "probes": probes, "alternatives": {}}
        for category in categories:
            total, guarded, finalists, rejected = self.shortlist(category, original["metrics"])
            tested = [self.record(plan, healthy, self.full_distances(plan, healthy)) for plan, healthy in finalists]
            for candidate in tested:
                candidate["gate"] = gate(original["metrics"], candidate["metrics"])
            admitted = [c for c in tested if c["gate"]["admitted"]]
            best = max(admitted, key=lambda c: c["gate"]["min_gain"], default=None)
            output["alternatives"][category] = {
                "candidates": total, "passed_healthy_guard": guarded,
                "directly_compared": tested, "admitted": len(admitted), "selected": best,
                "best_separation_tradeoff": max(tested, key=lambda c: c["gate"]["min_gain"], default=None),
                "rejected_check": self.record(rejected[0], rejected[1], self.full_distances(*rejected)) if rejected else None,
            }
        return output


def gate(original, candidate):
    gains = {name: entry["upper_site_mean_q25"] - original[name]["upper_site_mean_q25"]
             for name, entry in candidate.items()}
    preserved = all(entry["guard_medians"][role] >= .9 * original[name]["guard_medians"][role] - TOLERANCE
                    for name, entry in candidate.items() for role in GUARD_ROLES)
    minimum = min(gains.values())
    return {"gains": gains, "min_gain": minimum, "guards_preserved": preserved,
            "admitted": preserved and minimum + TOLERANCE >= MIN_GAIN}


def prepare_blind(group, category):
    design = Design(group)
    checked = design.run((category,))
    selected = checked["alternatives"][category]["selected"]
    plan = Plan(tuple(selected["plan"]["slots"]), tuple(selected["plan"]["sensor_rows"])) if selected else design.original
    return (design.inverse(design.original), design.inverse(plan)), checked


def calibrate(groups, category, plans):
    counters = {"original": [], "changed": []}
    for group in groups:
        inverses, plans[group.id] = prepare_blind(group, category)
        first = inverses[0]
        noise = first.pool.noise(group, group.cases[0].id, 64)
        zero = np.zeros_like(first.pool.apply(first.pool.static.nominal))
        for name, inv in zip(counters, inverses):
            predicted, _, _ = inv.predict(inv.layout.draws(zero, noise))
            counters[name].extend(predicted["up_to_three"][0])
    return {arm: float(np.quantile(scores, .95)) for arm, scores in counters.items()}


def evaluate(group, inverses, thresholds):
    pool = inverses[0].pool
    scenarios = ((pool.supports[1], 7.5), (pool.supports[-1], 6. if group.subtype == "gr1" else 14.))
    for state, losses, diagnostic in damage_states(group, pool):
        noise = pool.noise(group, state, 8)
        truth = sorted({pool.static.region_index[group.regions[member]] for member in losses})
        for scenario, (row, ratio) in zip(CONDITIONS, scenarios):
            if diagnostic and row != diagnostic[0]:
                continue
            methods = {}
            for arm, inv in zip(thresholds, inverses):
                arm_pool = inv.pool
                forward = arm_pool.static
                difference = 1.05 * forward.solve(losses, (row, ratio * pool.stiffness)) - forward.nominal
                observation = inv.layout.draws(arm_pool.apply(difference), noise)
                prediction, shortlist, cost = inv.predict(observation)
                scores, ranks = prediction["up_to_three"]
                accepted = scores > thresholds[arm]
                covered = np.all([np.any(ranks == region, axis=1) for region in truth], axis=0) if truth else False
                retained = np.all([np.any(inv.regions[shortlist] == region, axis=1)
                                   for region in truth], axis=0) if truth else None
                if cost != 504 * len(scores):
                    raise ValueError("Paired inverse did not have the registered search budget")
                methods[arm] = {"trials": len(scores), "alarms": int(accepted.sum()),
                                "covers": int(np.count_nonzero(accepted & covered)),
                                "shortlist_recall": float(retained.mean()) if truth else None,
                                "exact_cost": cost}
            yield {"scenario": scenario, "state": state, "count": len(losses), "true_region_indices": truth,
                   "role_diagnostic": diagnostic[1] if diagnostic else None, "methods": methods}


def summarize(tests):
    result = {}
    for condition in CONDITIONS:
        groups = [subsets([row for row in rows if row["scenario"] == condition]) for rows in tests.values()]
        report = result[condition] = {}
        for target in groups[0]:
            selected = [group[target] for group in groups if group[target]]
            if not selected:
                continue
            arm_rates = {arm: [damage_rates(group, arm) for group in selected] for arm in ("original", "changed")}
            evaluated = report[target] = {
                arm: {field: confidence([r[field] for r in rates]) for field in rates[0]}
                for arm, rates in arm_rates.items()}
            if target != "healthy":
                evaluated["paired_coverage_gain"] = confidence([
                    a["coverage"] - b["coverage"] for a, b in zip(arm_rates["changed"], arm_rates["original"])])
                for arm in ("original", "changed"):
                    evaluated[arm]["shortlist_recall"] = confidence([
                        float(np.mean([row["methods"][arm]["shortlist_recall"] for row in group])) for group in selected])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    groups = list(fixtures())
    development = {}
    for group in (g for g in groups if g.role == "development"):
        design = Design(group)
        output = development[group.id] = design.run()
        output["geometry"] = group.geometry
        output["low_rank_check"] = verify_forward(group, design.inverse(design.original))
        print(f"{group.id}: {[(name, a['admitted']) for name, a in output['alternatives'].items()]}", flush=True)
    category_counts = {category: sum(data["alternatives"][category]["selected"] is not None
                                     for data in development.values()) for category in CLASSES}
    category = next((name for name, count in category_counts.items() if count >= 3), None)
    result = {"seed": SEED, "development": development, "qualified_groups_by_category": category_counts,
              "selected_category": category, "blind": None}
    if category:
        plans, rows = {}, {}
        thresholds = calibrate((g for g in groups if g.role == "calibration"), category, plans)
        for group in (g for g in groups if g.role == "test"):
            inverses, plans[group.id] = prepare_blind(group, category)
            rows[group.id] = list(evaluate(group, inverses, thresholds))
            print(f"{group.id}: blind test complete", flush=True)
        summary = summarize(rows)
        primary = summary["second_support"]
        improvement = primary["random"]["paired_coverage_gain"]
        passes = (primary["healthy"]["changed"]["alarm"]["mean"] <= .075
                  and primary["random"]["changed"]["coverage"]["mean"] >= .20
                  and improvement["mean"] >= .03 and improvement["interval_95"][0] > 0)
        result["blind"] = {"thresholds": thresholds, "plans": plans, "summary": summary, "rows": rows,
                           "actual_changes": sum(plans[key]["alternatives"][category]["selected"] is not None for key in rows),
                           "passes": bool(passes)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, result)
    print(f"Development pass counts: {category_counts}; eligible category: {category}", flush=True)


if __name__ == "__main__":
    main()
