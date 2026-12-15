"""Compare finite-element inverse searches at the same 18 static readouts."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from run_mixed_static_readouts import (
    GAIN_LIMIT, Layout, Pool, SupportFit, damage_states, fixtures, spring_profile_adjustment, templates,
)
from run_observation_check import LIMIT, bootstrap_group_mean, relative_error, save_json


SEED = 20261127
SHORTLIST = 8
REFINED_SETS = 5
BOUNDS = (.025, .55)
STEPS = (.16, .08, .04, .02, .01)
METHODS = ("fixed20", "continuous_single", "up_to_three")
CONDITIONS = ("second_support", "alternate_support")
COMBINATION_PENALTY = np.log(18)


class LowRankResponse:
    def __init__(self, pool, spring):
        static = pool.static
        basis, reduced = static.system(spring)
        compatibility = static.fe.compatibility @ basis
        load = np.linalg.solve(reduced, basis.T @ static.force[:, pool.loads])
        influence = np.linalg.solve(reduced, compatibility.T)
        sensors = pool.operator[:6] @ basis
        self.baseline = sensors @ load
        self.gain = sensors @ influence
        self.flexibility = compatibility @ influence
        self.extension = compatibility @ load
        self.stiffness = static.fe.axial_stiffness

    def predict(self, members, losses):
        # K' = K - B.T diag(k * loss) B. Solve only the selected-member block.
        drop = losses * self.stiffness[members]
        submatrix = self.flexibility[members[..., :, None], members[..., None, :]]
        block = np.eye(members.shape[-1]) - drop[..., :, None] * submatrix
        rhs = drop[..., :, None] * self.extension[members]
        coefficients = np.linalg.solve(block, rhs)
        return self.baseline + np.einsum("...is,...it->...st", self.gain.T[members], coefficients)


class Inverse:
    def __init__(self, pool, group, *, calibration=None):
        self.pool = pool
        lower = None
        if calibration is not None:
            axes = {(1., 0., 0.): "X", (0., 0., 1.): "Z"}
            expected = [(str(channel.identifier), axes.get(channel.direction), str(pool.static.model.loads[load].id))
                        for channel in pool.channels[:6] for load in pool.loads]
            received = [(str(row["node"]), row["axis"], str(row["load"])) for row in calibration["channels"]]
            if received != expected:
                raise ValueError("Calibration channels must match the FE node, axis and load order")
            lower = calibration["difference_cholesky_m"]
        self.layout = Layout(pool, tuple(range(6)), difference_cholesky=lower)
        self.springs = [(row, 4 * pool.stiffness) for row in pool.supports]
        self.rigid = LowRankResponse(pool, None)
        self.released = [LowRankResponse(pool, spring) for spring in self.springs]
        self.fixed = SupportFit(self.layout, templates(pool), [templates(pool, spring) for spring in self.springs])
        self.nominal = self.layout.whiten(pool.apply(pool.static.nominal))
        self.regions = np.array([pool.static.region_index[group.regions[int(i)]] for i in pool.static.member_ids])
        self.region_count = len(pool.static.regions)
        self.combinations = {order: np.array(list(combinations(range(SHORTLIST), order))) for order in (2, 3)}
        self.evaluations = 0

    def residuals(self, samples, members, losses):
        self.evaluations += int(np.prod(members.shape[:-1]))
        rigid = self.layout.whiten_selected(self.rigid.predict(members, losses))
        difference = samples[:, None, :] - (rigid - self.nominal)
        offset = np.sum(difference**2, axis=-1)
        a = np.sum(rigid**2, axis=-1)
        linear_g = np.sum(rigid * difference, axis=-1)
        gain = np.clip(linear_g / np.maximum(a, 1e-30), -GAIN_LIMIT, GAIN_LIMIT)
        best = gain * (a * gain - 2 * linear_g)
        for response in self.released:
            moved = self.layout.whiten_selected(response.predict(members, losses))
            direction = moved - rigid
            c = np.sum(direction**2, axis=-1)
            cross = np.sum(rigid * direction, axis=-1)
            linear_h = np.sum(direction * difference, axis=-1)
            best = spring_profile_adjustment(a, c, cross, linear_g, linear_h, best)
        return np.maximum(0., offset + best)

    def refine(self, samples, members, initial):
        order = members.shape[-1]
        offsets = np.concatenate((np.zeros((1, order)), np.eye(order), -np.eye(order)), axis=0)
        count = len(offsets)
        expanded = np.repeat(members, count, axis=1)
        current = initial
        for step in STEPS:
            trials = np.clip(current[..., None, :] + step * offsets, *BOUNDS)
            errors = self.residuals(samples, expanded, trials.reshape(expanded.shape)).reshape(trials.shape[:-1])
            best = errors.argmin(axis=2)
            current = np.take_along_axis(trials, best[..., None, None], axis=2).squeeze(2)
        return current, np.take_along_axis(errors, best[..., None], axis=2).squeeze(2)

    def candidate_sets(self, samples, shortlist):
        singles = shortlist[..., None]
        losses, single_errors = self.refine(samples, singles, np.full(singles.shape, .20))
        yield singles, single_errors
        losses = losses[..., 0]
        for order, index_sets in self.combinations.items():
            members = shortlist[:, index_sets]
            initial = np.clip(losses[:, index_sets] * (2 / (order + 1)), *BOUNDS)
            coarse = self.residuals(samples, members, initial)
            refine_idx = np.argsort(coarse, axis=1, kind="stable")[:, :REFINED_SETS]
            _, improved = self.refine(samples, np.take_along_axis(members, refine_idx[..., None], axis=1),
                                      np.take_along_axis(initial, refine_idx[..., None], axis=1))
            np.put_along_axis(coarse, refine_idx, improved, axis=1)
            yield members, coarse

    def regional_residuals(self, members, errors):
        assigned = self.regions[members]
        return np.column_stack([
            np.min(np.where(np.any(assigned == region, axis=-1), errors, np.inf), axis=1)
            for region in range(self.region_count)
        ])

    def predict(self, samples):
        initial_evaluations = self.evaluations
        fixed = self.fixed.residuals(samples)
        fixed_errors = fixed[:, 1:]
        count = len(samples)
        all_members = np.broadcast_to(np.arange(len(self.regions))[None, :, None], (count, len(self.regions), 1))
        initial = self.regional_residuals(all_members, fixed_errors)
        shortlist = np.argsort(fixed_errors, axis=1, kind="stable")[:, :SHORTLIST]
        stages = list(self.candidate_sets(samples, shortlist))
        single = self.regional_residuals(*stages[0])
        multi = single.copy()
        for order, (members, errors) in enumerate(stages[1:], start=2):
            regional = self.regional_residuals(members, errors + (order - 1) * COMBINATION_PENALTY)
            multi = np.minimum(multi, regional)
        predictions = {}
        for method, residual in zip(METHODS, (initial, single, multi)):
            ranking = np.argsort(residual, axis=1, kind="stable")[:, :LIMIT]
            ranking = np.where(np.isfinite(np.take_along_axis(residual, ranking, axis=1)), ranking, -1)
            predictions[method] = (fixed[:, 0] - np.min(residual, axis=1), ranking)
        cost = self.evaluations - initial_evaluations
        return predictions, shortlist, cost

    def predict_measured(self, differences_m):
        """Score healthy-to-current differences in the commissioned layout's order and in metres."""
        readings = np.asarray(differences_m, dtype=float)
        if readings.ndim != 2 or readings.shape[1] != 18 or not len(readings) or not np.isfinite(readings).all():
            raise ValueError("Measured differences must be a finite nonempty array with 18 columns")
        return self.predict(self.layout.whiten_selected(readings.reshape(-1, 6, 3)))

    def diagnose(self, clean_signal, losses, truth, near):
        samples = clean_signal[None, :]
        fixed = self.fixed.residuals(samples)[0]
        native = [self.pool.static.fe.case.model.elements[index].member_id for index in range(len(self.regions))]
        indices = np.array([native.index(member) for member in losses])[None, None, :]
        values = np.array(list(losses.values()))[None, None, :]
        known_residual = float(self.residuals(samples, indices, values)[0, 0])
        if known_residual > 1e-8:
            raise ValueError(f"Exact truth does not fit the registered FE model: {known_residual}")
        shortlist = np.argsort(fixed[None, 1:], axis=1, kind="stable")[:, :SHORTLIST]
        if near:
            all_members = np.arange(len(self.regions))[None, :, None]
            _, optimal = self.refine(samples, all_members, np.full(all_members.shape, .20))
            competing = optimal[0, ~np.isin(self.regions, truth)]
        else:
            competing = [fixed[1:][~np.isin(self.regions, truth)]] if len(truth) == 1 else [fixed[1:]]
            for members, errors in self.candidate_sets(samples, shortlist):
                given = self.regions[members[0]]
                miss = ~np.all([np.any(given == region, axis=1) for region in truth], axis=0)
                competing.append(errors[0, miss])
            competing = np.concatenate(competing)
        return float(np.sqrt(fixed[0])), float(np.sqrt(np.min(competing))), known_residual


def calibrate(groups):
    scores = {method: [] for method in METHODS}
    for group in groups:
        pool = Pool(group)
        inverse = Inverse(pool, group)
        noise = pool.noise(group, group.cases[0].id, 96)
        signal = np.zeros_like(pool.apply(pool.static.nominal))
        predicted, _, _ = inverse.predict(inverse.layout.draws(signal, noise))
        for name, (score, _) in predicted.items():
            scores[name].append(score)
    return {method: float(np.quantile(np.concatenate(values), .95)) for method, values in scores.items()}


def assess(group, inverse, thresholds):
    pool, static = inverse.pool, inverse.pool.static
    site_pairs = ((pool.supports[1], 7.5), (pool.supports[-1], 6. if group.subtype == "gr1" else 14.))
    for state, losses, diagnostic in damage_states(group, pool):
        noise = pool.noise(group, state, 16)
        member_idx = np.flatnonzero(np.isin(static.member_ids, list(losses)))
        truth = np.unique(inverse.regions[member_idx]).tolist()
        for scenario, (site, ratio) in zip(CONDITIONS, site_pairs):
            if diagnostic and site != diagnostic[0]:
                continue
            delta = 1.05 * static.solve(losses, (site, ratio * pool.stiffness)) - static.nominal
            signal = pool.apply(delta)
            prediction, shortlist, evaluations = inverse.predict(inverse.layout.draws(signal, noise))
            distances = inverse.diagnose(inverse.layout.whiten(signal), losses, truth, bool(diagnostic)) if losses else None
            shortlist_regions = inverse.regions[shortlist]
            member_recall = np.all([np.any(shortlist == index, axis=1) for index in member_idx], axis=0) if losses else None
            region_recall = np.all([np.any(shortlist_regions == region, axis=1) for region in truth], axis=0) if losses else None
            methods = {}
            for method, (score, ranking) in prediction.items():
                accepted = score > thresholds[method]
                found = np.all([np.any(ranking == region, axis=1) for region in truth], axis=0) if losses else False
                methods[method] = {"trials": len(score), "alarms": int(accepted.sum()),
                                   "covers": int(np.count_nonzero(accepted & found)),
                                   "emitted_region_indices": ranking[accepted].tolist()}
            yield {"scenario": scenario, "state": state, "count": len(losses), "true_region_indices": truth,
                   "role_diagnostic": diagnostic[1] if diagnostic else None, "methods": methods,
                   "shortlist_all_members": float(member_recall.mean()) if losses else None,
                   "shortlist_all_regions": float(region_recall.mean()) if losses else None,
                   "distance_to_healthy": distances[0] if losses else None,
                   "distance_to_wrong_location": distances[1] if losses else None,
                   "true_hypothesis_residual_squared": distances[2] if losses else None,
                   "low_rank_profile_evaluations": evaluations}


def damage_rates(rows, method):
    selected = [row["methods"][method] for row in rows]
    total = sum(row["trials"] for row in selected)
    alarms = sum(row["alarms"] for row in selected)
    covers = sum(row["covers"] for row in selected)
    return {"alarm": alarms / total if total else None, "coverage": covers / total if total else None,
            "coverage_given_alarm": covers / alarms if alarms else None}


def subsets(rows):
    random = [row for row in rows if row["count"] and not row["role_diagnostic"]]
    result = {"random": random, "healthy": [row for row in rows if not row["count"]]}
    for count in (1, 2, 3):
        result[f"damage_{count}"] = [row for row in random if row["count"] == count]
    for role in ("upper_chord", "lower_chord", "web"):
        result[role] = [row for row in rows if row["role_diagnostic"] == role]
    return result


def confidence(values):
    values = [value for value in values if value is not None]
    return bootstrap_group_mean(values, 943) if values else None


def summarize(rows, groups):
    report = {}
    for cohort in ("standard", "heldout_size"):
        report[cohort] = {}
        for scenario in CONDITIONS:
            blocks = [subsets([row for row in values if row["scenario"] == scenario])
                      for name, values in rows.items() if groups[name]["cohort"] == cohort]
            result = report[cohort][scenario] = {}
            for target in blocks[0]:
                selected = [b[target] for b in blocks if b[target]]
                if not selected:
                    continue
                rates = {method: [damage_rates(s, method) for s in selected] for method in METHODS}
                entry = result[target] = {
                    method: {metric: confidence([r[metric] for r in values])
                             for metric in rates[method][0]}
                    for method, values in rates.items()
                }
                if target == "healthy":
                    continue
                entry["gains_in_coverage_vs_fixed"] = {
                    method: confidence([r["coverage"] - base["coverage"]
                                        for r, base in zip(rates[method], rates["fixed20"])])
                    for method in METHODS[1:]
                }
                entry["diagnostics"] = {
                    field: confidence([float(np.mean([r[field] for r in block])) for block in selected])
                    for field in ("shortlist_all_members", "shortlist_all_regions",
                                  "distance_to_healthy", "distance_to_wrong_location")
                }
                for field in ("distance_to_healthy", "distance_to_wrong_location"):
                    entry["diagnostics"][field + "_below_one"] = confidence(
                        [float(np.mean([r[field] < 1 for r in block])) for block in selected])
    return report


def verify_forward(group, inverse):
    static = inverse.pool.static
    indices = np.array([0, 2, len(static.member_ids) - 1])
    losses = np.array([.05, .17, .44])
    values = {int(static.member_ids[i]): value for i, value in zip(indices, losses)}
    errors = []
    for spring, compiled in zip([None, *inverse.springs], [inverse.rigid, *inverse.released]):
        predicted = compiled.predict(indices, losses)
        direct = inverse.pool.apply(static.solve(values, spring))[:6]
        errors.append(relative_error(predicted, direct))
    if max(errors) > 1e-9:
        raise ValueError(f"{group.id}: low-rank verification failed: {errors}")
    return max(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    groups = list(fixtures(SEED, "p3fixed"))
    thresholds = calibrate(group for group in groups if group.role == "calibration")
    metadata, rows, checks = {}, {}, {}
    for group in groups:
        pool = Pool(group)
        inverse = Inverse(pool, group)
        metadata[group.id] = {"cohort": group.role, "template": group.subtype, "geometry": group.geometry,
                              "layout": inverse.layout.record(),
                              "regions": [{"name": name, "member_count": len(members)} for name, members in
                                          zip(pool.static.regions, pool.static.region_members)]}
        if group.role == "development":
            checks[group.id] = verify_forward(group, inverse)
        if group.role in ("standard", "heldout_size"):
            rows[group.id] = list(assess(group, inverse, thresholds))
    summary = summarize(rows, metadata)
    primary = summary["heldout_size"]["second_support"]
    passing = []
    for method in METHODS[1:]:
        gain = primary["random"]["gains_in_coverage_vs_fixed"][method]
        if (primary["healthy"][method]["alarm"]["mean"] <= .075
                and primary["random"][method]["coverage"]["mean"] >= .20
                and gain["mean"] >= .03 and gain["interval_95"][0] > 0):
            passing.append(method)
    total_evaluations = sum(row["low_rank_profile_evaluations"] for states in rows.values() for row in states)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, {"seed": SEED, "groups": metadata, "thresholds": thresholds,
                            "low_rank_direct_solve_relative_errors": checks, "passing": passing,
                            "total_test_low_rank_profile_evaluations": total_evaluations,
                            "summary": summary, "test_rows": rows})
    print(f"{len(rows)} scored mother geometries and {total_evaluations:,} profile evaluations; passing: {passing}")


if __name__ == "__main__":
    main()
