"""Verify frozen source models and support-projection controls on new geometries."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from run_observation_check import LIMIT, bootstrap_group_mean, case_group, grid_geometry, save_json, truss_geometry
from run_transfer_baselines import (
    CONDITIONS, SEED as SOURCE_SEED, SPLITS, TRAIN_SEEDS, average_seeds, build_batch, new_groups, predict, train,
)

SEED = 202611281
TEST_CONDITIONS = (*CONDITIONS, "new_support_and_load")
FAMILIES = ("space_truss", "double_layer_grid")
ARMS = ("physical", "mlp", "gnn")
COVERAGE = "effective_region_coverage"
FALSE_ALARM = "health_false_alarm"


def test_groups():
    for family, builder in enumerate((truss_geometry, grid_geometry)):
        for variant in range(2):
            for cohort in ("standard", "heldout_size"):
                for index in range(8):
                    name = f"p3close_{family}_{variant}_{cohort}_{index + 1:02d}"
                    rng = np.random.default_rng(np.random.SeedSequence([SEED, family, variant, int(cohort != "standard"), index]))
                    size = ({"bays": 5} if family == 0 else {"shape": (6, 5)}) if cohort == "heldout_size" else {}
                    model, regions, geometry = builder(name, variant, rng, **size)
                    group = case_group(model, regions, geometry, f"template_{variant + 1}", "test", rng)
                    yield cohort, group


def calibration_threshold(model, groups):
    return float(np.quantile(np.concatenate([predict(model, batch).max(axis=-1).ravel() for batch in groups]), .95))


def scores_to_metrics(scores, truth, threshold):
    accepted = scores.max(axis=-1) > threshold
    candidates = np.argsort(-scores, axis=-1, kind="stable")[..., :LIMIT]
    covered = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(covered, candidates, True, axis=-1)
    hit = np.all(covered | ~truth[:, None, None, :], axis=-1) & accepted
    result = {}
    for index, name in enumerate(TEST_CONDITIONS):
        damage = accepted[1:, index]
        successful = hit[1:, index]
        alarm_rate = float(damage.mean())
        result[name] = {
            FALSE_ALARM: float(accepted[0, index].mean()),
            "damage_alarm": alarm_rate, "damage_not_alarmed": 1 - alarm_rate,
            COVERAGE: float(successful.mean()),
            "coverage_given_alarm": float(successful.sum() / damage.sum()) if damage.any() else None,
            "candidate_count_given_alarm": candidates.shape[-1] if damage.any() else None,
        }
    return result


def summarize(geometries):
    summary = {}
    for condition in TEST_CONDITIONS:
        series = [row[condition] for row in geometries.values()]
        summary[condition] = {}
        for key in series[0]:
            values = [row[key] for row in series if row[key] is not None]
            summary[condition][key] = bootstrap_group_mean(values, 992) if values else None
        row = summary[condition]
        row["point_screen"] = row[FALSE_ALARM]["mean"] <= .075 and row[COVERAGE]["mean"] >= .2
    return summary


def size_change(standard, heldout):
    traces = {}
    pairs = np.random.default_rng(SEED)
    for condition in TEST_CONDITIONS:
        means, draws = [], []
        for rows in (standard, heldout):
            values = np.asarray([row[condition][COVERAGE] for row in rows.values()])
            means.append(values.mean())
            draws.append(pairs.choice(values, (2000, len(values)), replace=True).mean(axis=1))
        traces[condition] = {"mean": float(means[1] - means[0]),
                             "interval_95": np.quantile(draws[1] - draws[0], [.025, .975]).tolist()}
    return traces


def evaluate(projection, sources, test, checkpoint):
    all_supports = projection == "all_vertical"
    batches = {}
    for group in sources:
        family = group.cases[0].model.family
        batches.setdefault((family, group.role), []).append(build_batch(group, all_supports=all_supports))
    held = {}
    for cohort, group in test:
        family = group.cases[0].model.family
        held.setdefault((family, cohort), []).append(build_batch(group, all_supports=all_supports, include_new_support=True))
    registry, results = {}, {}
    for source in FAMILIES:
        for arm in ARMS:
            all_runs = {}
            seeds = (None,) if arm == "physical" else TRAIN_SEEDS
            for seed in seeds:
                model = None if seed is None else train(batches[source, "train"], arm == "gnn", seed, 24)
                if model is not None:
                    checkpoint[f"{projection}/{source}/{arm}/{seed}"] = model.state_dict()
                cutoffs = {family: calibration_threshold(model, batches[family, "calibration"]) for family in FAMILIES}
                registry[source, arm, seed] = cutoffs
                for (target, cohort), groups in held.items():
                    records = [(batch, predict(model, batch)) for batch in groups]
                    permissions = (("source", source),) if target == source else (("source", source), ("target_health", target))
                    for permission, calibration_family in permissions:
                        threshold = cutoffs[calibration_family]
                        all_runs.setdefault((target, cohort, permission), []).append({
                            "seed": seed, "threshold": threshold,
                            "geometries": {batch.group.id: scores_to_metrics(scores, batch.true_regions, threshold)
                                           for batch, scores in records},
                        })
            for (target, cohort, permission), records in all_runs.items():
                average = average_seeds(records, TEST_CONDITIONS)
                key = (source, target, cohort, permission, arm)
                results[key] = {"summary": summarize(average), "per_seed": records, "average_by_geometry": average}
    comparisons = {}
    for (source, target, cohort, permission, arm), entry in results.items():
        if arm != "gnn":
            continue
        tag = "/".join((source, target, cohort, permission))
        matched = comparisons[tag] = {}
        by_geometry = entry["average_by_geometry"]
        for baseline in ("physical", "mlp"):
            other = results[source, target, cohort, permission, baseline]["average_by_geometry"]
            matched[f"gnn_minus_{baseline}"] = {
                condition: bootstrap_group_mean([row[condition][COVERAGE] - other[key][condition][COVERAGE]
                                                 for key, row in by_geometry.items()], 993)
                for condition in TEST_CONDITIONS
            }
        if cohort == "heldout_size":
            original = results[source, target, "standard", permission, arm]["average_by_geometry"]
            matched["size_gap"] = size_change(original, by_geometry)
            matched["size_screen"] = all(entry["summary"][c]["point_screen"]
                                         and matched["size_gap"][c]["interval_95"][0] >= -.10
                                         for c in CONDITIONS)
    return {"results": {"/".join(key): value for key, value in results.items()}, "comparisons": comparisons,
            "calibration": {"/".join(map(str, key)): row for key, row in registry.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sources = [g for g in new_groups(SOURCE_SEED, "p3m", SPLITS) if g.role in ("train", "calibration")]
    test = list(test_groups())
    if len({g.id for g in sources + [g for _, g in test]}) != len(sources) + len(test):
        raise ValueError("Repeated mother geometry ID")
    output = {"test_seed": SEED, "source_seed": SOURCE_SEED, "conditions": TEST_CONDITIONS,
              "source_groups": [{"id": g.id, "role": g.role, "family": g.cases[0].model.family} for g in sources],
              "test_groups": [{"id": g.id, "cohort": c, "family": g.cases[0].model.family,
                               "template": g.subtype, "geometry": g.geometry} for c, g in test],
              "projections": {}}
    checkpoints = {}
    for projection in ("single", "all_vertical"):
        output["projections"][projection] = evaluate(projection, sources, test, checkpoints)
        print(f"{projection} projection: completed {len(test)} independent test geometries", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, output)
    torch.save({"format": "phase3-edge-ranker-1", "networks": checkpoints,
                "calibration": {key: value["calibration"] for key, value in output["projections"].items()},
                "feature_count": 9}, args.checkpoint)


if __name__ == "__main__":
    main()
