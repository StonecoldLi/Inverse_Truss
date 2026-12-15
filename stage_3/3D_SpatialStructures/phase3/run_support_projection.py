"""Validate all-vertical-support projection with the original 18-readout budget."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from run_observation_check import LIMIT, Readouts, StaticModel, designs, innovations, save_json, unit_columns
from run_support_holdout import (
    ModalModel, fixtures, register_geometry, states_with_diagnostics, summarize, support_scenarios,
)


SEED = 20261125
ARMS = ("single_support", "all_supports", "all_supports_redesigned")


def matching_directions(arm):
    projected = arm.projected.copy()
    scale = np.linalg.norm(arm.fingerprints, axis=0).max()
    projected[:, np.linalg.norm(projected, axis=0) <= 1e-10 * scale] = 0.
    return unit_columns(projected)


def prepare(group, metadata):
    static = StaticModel(group)
    forward = ModalModel(static)
    deltas = tuple(static.solve({}, (row, 10 * forward.stiffness_scale)) - static.nominal
                   for row in forward.vertical)
    existing = designs(static)["joint"]
    same = Readouts(static, existing.nodes, existing.loads, support_deltas=deltas)
    new = designs(static, support_deltas=deltas)["joint"]
    arms = {name: (arm, matching_directions(arm)) for name, arm in zip(ARMS, (existing, same, new))}
    worst = max(
        np.linalg.norm(arm.projector @ arm.read(1.05 * static.solve({}, (row, ratio * forward.stiffness_scale))
                                                - static.nominal))
        for arm in (same, new) for row in forward.vertical for ratio in (7.5, 12.5)
    )
    worst_score = max(
        np.max(np.abs(arm.read(1.05 * static.solve({}, (row, ratio * forward.stiffness_scale))
                              - static.nominal) @ directions))
        for name, (arm, directions) in arms.items() if name != "single_support"
        for row in forward.vertical for ratio in (7.5, 12.5)
    )
    if max(worst, worst_score) > 1e-7:
        raise ValueError(f"{group.id}: healthy nuisance leakage in readout={worst}, score={worst_score}")
    register_geometry(group, (static, new, forward, None), metadata)
    metadata[group.id].update({
        "max_projected_healthy_bias_whitened_norm": float(worst),
        "max_healthy_bias_in_matching_score": float(worst_score),
        "layout_by_arm": {
            name: {"sensor_nodes": [static.fe.nodes[i] for i in arm.nodes],
                   "loads": [static.model.loads[i].id for i in arm.loads],
                   "nuisance_rank": round(len(arm.rows) - float(np.trace(arm.projector))),
                   "regional_effective_rank": arm.diagnostics()[0]}
            for name, (arm, _) in arms.items()
        },
    })
    return static, forward, arms


def evidence(arm, directions, delta, noise):
    return arm.draw(delta, *noise) @ directions


def assess(group, built, thresholds):
    static, forward, arms = built
    for state in states_with_diagnostics(group, static):
        noise = innovations(group, state.id, static, 48)
        truth = sorted({static.region_index[group.regions[member]] for member in state.losses})
        for scenario, (springs, gain) in support_scenarios(static).items():
            affected = set().union(*(static.support_members[static.sites.index(row)] for row, _ in springs))
            adjacent = bool(affected & state.losses.keys())
            if state.diagnostic and not adjacent:
                continue
            delta = gain * forward.displacements(state.losses, springs) - static.nominal
            for name, (arm, directions) in arms.items():
                scores = evidence(arm, directions, delta, noise)
                accepted = scores.max(axis=1) > thresholds[name]
                regions = np.column_stack([scores[:, idx].max(axis=1) for idx in static.region_members])
                ranking = np.argsort(-regions, axis=1, kind="stable")[:, :LIMIT]
                hit = np.all([np.any(ranking == target, axis=1) for target in truth], axis=0) if truth else False
                yield {"scenario": scenario, "arm": name, "state": state.id, "damaged": bool(truth),
                       "diagnostic": state.diagnostic, "adjacent_to_affected_support": adjacent,
                       "trials": len(scores), "accepted": int(accepted.sum()), "refused": 0,
                       "hits": int(np.count_nonzero(accepted & hit)), "candidates": int(accepted.sum()) * ranking.shape[1],
                       "mean_squared_fit_per_readout": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = list(fixtures(SEED, "p3proj"))
    metadata, raw, samples = {}, {}, {}
    for group in groups:
        if group.role != "calibration":
            continue
        static, _, arms = prepare(group, metadata)
        noise = innovations(group, group.cases[0].id, static, 128)
        delta = np.zeros_like(static.nominal)
        for name, (arm, directions) in arms.items():
            scores = evidence(arm, directions, delta, noise).max(axis=1)
            samples.setdefault(static.model.family, {}).setdefault(name, []).append(scores)
    thresholds = {family: {name: float(np.quantile(np.concatenate(values), .95)) for name, values in arms.items()}
                  for family, arms in samples.items()}
    for group in groups:
        if group.role == "calibration":
            continue
        built = prepare(group, metadata)
        raw[group.id] = list(assess(group, built, thresholds[built[0].model.family]))
    summary = summarize(metadata, raw, ARMS, ("redesign_gain", ARMS[2], ARMS[1]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, {"seed": SEED, "groups": metadata, "thresholds": thresholds,
                            "families": summary, "test_rows_by_geometry": raw})
    print(f"Calibrated on {len(groups) - len(raw)} and scored {len(raw)} test geometries")


if __name__ == "__main__":
    main()
