"""Compare frozen inverse rankings at independent nominal and matched alarm targets."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from run_bounded_separation import CONDITIONS, damage_states, fixtures, summarize
from run_direction_noise import prepare_blind
from run_observation_check import save_json


SEED = 20261201
ARMS = ("original", "changed")
ALARM_TARGET = .05
MODES = ("nominal", "conditioned")


def perturbations(group, pool):
    return {
        "nominal": (None, 1.),
        "second_support": ((pool.supports[1], 7.5 * pool.stiffness), 1.05),
        "alternate_support": ((pool.supports[-1], (6. if group.subtype == "gr1" else 14.) * pool.stiffness), 1.05),
    }


def predict(inv, losses, spring, gain, noise):
    pool = inv.pool
    observation = gain * pool.static.solve(losses, spring) - pool.static.nominal
    observation = inv.layout.draws(pool.apply(observation), noise)
    prediction, shortlist, cost = inv.predict(observation)
    scores, ranking = prediction["up_to_three"]
    if cost != 504 * len(scores):
        raise ValueError(f"Unequal inverse evaluation budget: {cost}")
    return scores, ranking, inv.regions[shortlist]


def calibrate(groups, metadata):
    scores = {name: {arm: [] for arm in ARMS} for name in ("nominal", *CONDITIONS)}
    for group in groups:
        inverses, metadata[group.id] = prepare_blind(group, .5)
        pool = inverses[0].pool
        noise = pool.noise(group, group.cases[0].id, 64)
        for name, (spring, gain) in perturbations(group, pool).items():
            for arm, inv in zip(ARMS, inverses):
                assessment, _, _ = predict(inv, {}, spring, gain, noise)
                scores[name][arm].extend(assessment)
        print(f"{group.id}: healthy calibration complete", flush=True)
    return {scenario: {
        arm: {"threshold": float(np.quantile(values, 1 - ALARM_TARGET)),
              "repeats": len(values),
              "empirical_rate": float(np.mean(np.asarray(values) > np.quantile(values, 1 - ALARM_TARGET)))}
        for arm, values in arms.items()} for scenario, arms in scores.items()}


def paired_scores(group, inverses):
    pool = inverses[0].pool
    conditions = perturbations(group, pool)
    for state, losses, diagnostic in damage_states(group, pool):
        truth = sorted({pool.static.region_index[group.regions[member]] for member in losses})
        noise = pool.noise(group, state, 8)
        for name in CONDITIONS:
            spring, gain = conditions[name]
            if diagnostic and spring[0] != diagnostic[0]:
                continue
            methods = {}
            for arm, inv in zip(ARMS, inverses):
                scores, ranks, shortlist = predict(inv, losses, spring, gain, noise)
                included = np.ones(len(scores), dtype=bool)
                recalled = np.ones(len(scores), dtype=bool)
                for region in truth:
                    included &= (ranks == region).any(axis=1)
                    recalled &= (shortlist == region).any(axis=1)
                methods[arm] = {"score": scores.tolist(), "includes_truth": included.tolist() if truth else None,
                                "shortlist_recall": float(recalled.mean()) if truth else None}
            yield {"scenario": name, "state": state, "count": len(losses), "true_region_indices": truth,
                   "role_diagnostic": diagnostic[1] if diagnostic else None, "methods": methods}


def apply_thresholds(scored, calibration, mode):
    result = {}
    for key, rows in scored.items():
        cases = []
        for row in rows:
            scope = "nominal" if mode == "nominal" else row["scenario"]
            methods = {}
            for arm, measurement in row["methods"].items():
                scores = np.asarray(measurement["score"])
                alarm = scores > calibration[scope][arm]["threshold"]
                covered = np.count_nonzero(alarm & measurement["includes_truth"]) if row["count"] else 0
                methods[arm] = {"trials": len(scores), "alarms": int(alarm.sum()), "covers": int(covered),
                                "shortlist_recall": measurement["shortlist_recall"]}
            cases.append({**row, "methods": methods})
        result[key] = cases
    return result


def mechanism(rows, condition):
    trials = []
    for per_geometry in rows.values():
        random = [r["methods"] for r in per_geometry if r["scenario"] == condition and r["count"]
                  and r["role_diagnostic"] is None]
        trials.append([[sum(row[arm][key] for row in random) for key in ("trials", "alarms", "covers")] for arm in ARMS])
    trials = np.asarray(trials)
    if not np.all(trials[..., 0] == trials[0, 0, 0]):
        raise ValueError("Effective coverage decomposition requires equal trials per arm and geometry")

    def paired_components(total):
        cases, alarms, cover = np.moveaxis(total, -1, 0)
        alarm_rate = alarms / cases
        conditional = np.divide(cover, alarms, where=alarms > 0, out=np.zeros_like(cover, dtype=float))
        alarm_component = (alarm_rate[..., 1] - alarm_rate[..., 0]) * conditional.mean(axis=-1)
        conditional_component = (conditional[..., 1] - conditional[..., 0]) * alarm_rate.mean(axis=-1)
        change = cover[..., 1] / cases[..., 1] - cover[..., 0] / cases[..., 0]
        if not np.allclose(change, alarm_component + conditional_component, atol=1e-12, rtol=0.):
            raise ValueError("Alarm/coverage decomposition failed")
        return np.stack((change, alarm_component, conditional_component), axis=-1)

    rng = np.random.default_rng(SEED + 77)
    indices = rng.integers(len(trials), size=(2000, len(trials)))
    estimate = paired_components(trials.sum(axis=0))
    replicate = paired_components(trials[indices].sum(axis=1))
    interval = np.quantile(replicate, (.025, .975), axis=0)
    return {name: {"mean": float(estimate[i]), "interval_95": interval[:, i].tolist()}
            for i, name in enumerate(("effective_coverage", "alarm_rate_component", "conditional_coverage_component"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    groups = list(fixtures(SEED, "p3match"))
    metadata = {}
    calibration = calibrate((g for g in groups if g.role == "calibration"), metadata)
    raw = {}
    for group in (g for g in groups if g.role == "test"):
        inverses, metadata[group.id] = prepare_blind(group, .5)
        raw[group.id] = list(paired_scores(group, inverses))
        print(f"{group.id}: independent test complete", flush=True)
    summary = {}
    for mode in MODES:
        rows = apply_thresholds(raw, calibration, mode)
        summary[mode] = {"by_scenario": summarize(rows),
                         "decomposition": {name: mechanism(rows, name) for name in CONDITIONS}}
    primary = summary["conditioned"]["by_scenario"]["second_support"]
    gain = primary["random"]["paired_coverage_gain"]
    passing = (primary["healthy"]["changed"]["alarm"]["mean"] <= .075
               and primary["random"]["changed"]["coverage"]["mean"] >= .20
               and gain["mean"] >= .03 and gain["interval_95"][0] > 0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, {"seed": SEED, "alarm_target": ALARM_TARGET, "horizontal_to_vertical_sd": .5,
                            "actual_changes": sum(metadata[key]["actual_x_substitution"] for key in raw),
                            "primary_passed": bool(passing), "healthy_calibration": calibration,
                            "geometry_metadata": metadata, "summary": summary, "test_scores": raw})
    print(f"Finished {len(raw)} independent numerical tests, primary acceptance: {passing}", flush=True)


if __name__ == "__main__":
    main()
