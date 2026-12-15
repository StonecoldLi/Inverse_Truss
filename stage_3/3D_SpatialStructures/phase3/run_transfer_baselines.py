"""Compare matched-budget edge MLP, graph and physical regional baselines."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from run_observation_check import (
    LIMIT, SCENARIOS, Readouts, StaticModel, bootstrap_group_mean, designs, innovations, new_groups,
    save_json, unit_columns,
)


SEED = 20261123
TRAIN_SEEDS = (71, 113, 151)
CONDITIONS = SCENARIOS[:4]
SPLITS = (("train", 8), ("support", 2), ("calibration", 3), ("test", 6))


@dataclass
class Batch:
    group: object
    static: StaticModel
    features: torch.Tensor
    adjacency: torch.Tensor
    labels: torch.Tensor
    true_regions: np.ndarray


def edge_encoding(static, projected):
    elements, model = static.model.elements, static.model
    coords = np.array([[model.nodes[e.nodes[0]], model.nodes[e.nodes[1]]] for e in elements])
    delta = coords[:, 1] - coords[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    bounds = np.linalg.norm(np.ptp(np.array(list(model.nodes.values())), axis=0))
    supports = np.array([model.nodes[r.node] for r in model.restraints])
    distance = np.linalg.norm(coords.mean(axis=1)[:, None] - supports[None, :], axis=2).min(axis=1)
    norm = np.linalg.norm(projected, axis=0)
    geometry = np.column_stack((np.abs(delta) / lengths[:, None], lengths / bounds, distance / bounds,
                                np.log(static.fe.axial_stiffness / np.median(static.fe.axial_stiffness)),
                                np.log1p(norm)))
    incidence = np.zeros((len(elements), len(model.nodes)))
    for i, element in enumerate(elements):
        incidence[i, [static.fe.rows[node] for node in element.nodes]] = 1
    adjacency = incidence @ incidence.T - 2 * np.eye(len(elements))
    adjacency /= np.maximum(adjacency.sum(axis=1, keepdims=True), 1.)
    return geometry, adjacency


def observation_features(observed, geometry, directions):
    matched = observed @ directions
    energy = np.log1p(np.linalg.norm(observed, axis=-1))
    repeated_geometry = np.broadcast_to(geometry, (*matched.shape, geometry.shape[-1]))
    repeated_energy = np.broadcast_to(energy[..., None, None], (*matched.shape, 1))
    return np.concatenate((matched[..., None], repeated_energy, repeated_geometry), axis=-1)


def build_batch(group, *, all_supports=False, include_new_support=False):
    static = StaticModel(group)
    arm = designs(static)["joint"]
    if all_supports:
        fe = static.fe
        support_rows = [3 * fe.rows[r.node] + 2 for r in static.model.restraints if r.axis == (0., 0., 1.)]
        stiffness = static.spring[1]
        deltas = tuple(static.solve({}, (row, stiffness)) - static.nominal for row in support_rows)
        arm = Readouts(static, arm.nodes, arm.loads, support_deltas=deltas)
        arm.projected[:, np.linalg.norm(arm.projected, axis=0)
                      <= 1e-10 * np.linalg.norm(arm.fingerprints, axis=0).max()] = 0.
    elements = static.model.elements
    geometry, adjacency = edge_encoding(static, arm.projected)
    directions = unit_columns(arm.projected)
    count = {"train": 2, "support": 2, "calibration": 128, "test": 32}[group.role]
    cases = group.cases[:1] if group.role == "calibration" else group.cases
    adjustments = ((None, 1.), (None, 1.05), (static.spring, 1.), (static.spring, 1.05))
    if group.role == "calibration":
        adjustments = adjustments[:1]
    elif include_new_support:
        adjustments += (((static.sites[1], .75 * static.spring[1]), 1.05),)
    features, labels, true_regions = [], [], []
    for case in cases:
        noise = innovations(group, case.id, static, count)
        labels.append([e.member_id in case.area_losses for e in elements])
        regions = {group.regions[i] for i in case.area_losses}
        true_regions.append([region in regions for region in static.regions])
        daily = []
        for spring, scale in adjustments:
            delta = scale * static.solve(case.area_losses, spring) - static.nominal
            observed = arm.draw(delta, *noise) @ arm.projector
            daily.append(observation_features(observed, geometry, directions))
        features.append(daily)
    return Batch(group, static, torch.tensor(np.asarray(features), dtype=torch.float32),
                 torch.tensor(adjacency, dtype=torch.float32),
                 torch.tensor(labels, dtype=torch.float32), np.asarray(true_regions))


class EdgeRanker(nn.Module):
    def __init__(self, features, graph):
        super().__init__()
        self.graph = graph
        self.encode = nn.Linear(features, 24)
        self.hidden = nn.Linear(48 if graph else 24, 24)
        self.output = nn.Linear(24, 1)

    def forward(self, features, adjacency):
        local = self.encode(features).relu()
        if self.graph:
            local = torch.cat((local, adjacency @ local), dim=-1)
        return self.output(self.hidden(local).relu()).squeeze(-1)


def train(batches, graph, seed, epochs, initial=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = (deepcopy(initial) if initial is not None
             else EdgeRanker(batches[0].features.shape[-1], graph))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    for _ in range(epochs):
        for index in rng.permutation(len(batches)):
            batch = batches[index]
            prediction = model(batch.features, batch.adjacency)
            labels = batch.labels[:, None, None, :].expand_as(prediction)
            positive = labels.bool()
            loss = .5 * (nn.functional.softplus(-prediction[positive]).mean()
                         + nn.functional.softplus(prediction[~positive]).mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(model, batch):
    edge = (batch.features[..., 0] if model is None else model(batch.features, batch.adjacency)).numpy()
    return np.stack([edge[..., indices].max(axis=-1) for indices in batch.static.region_members], axis=-1)


def assess(model, calibration, test):
    threshold = float(np.quantile(np.concatenate([
        predict(model, batch).max(axis=-1).ravel() for batch in calibration
    ]), .95))
    summary = {}
    for batch in test:
        predicted = predict(model, batch)
        accepted = predicted.max(axis=-1) > threshold
        candidates = np.argsort(-predicted, axis=-1, kind="stable")[..., :LIMIT]
        covered = np.zeros(predicted.shape, dtype=bool)
        np.put_along_axis(covered, candidates, True, axis=-1)
        hits = np.all(covered | ~batch.true_regions[:, None, None, :], axis=-1) & accepted
        summary[batch.group.id] = {}
        for column, condition in enumerate(CONDITIONS):
            damage_accepted = accepted[1:, column]
            region_hits = hits[1:, column]
            summary[batch.group.id][condition] = {
                "health_false_alarm": float(accepted[0, column].mean()),
                "damage_alarm": float(damage_accepted.mean()),
                "effective_region_coverage": float(region_hits.mean()),
                "coverage_given_alarm": float(region_hits.sum() / damage_accepted.sum())
                if damage_accepted.any() else None,
            }
    return {"threshold": threshold, "geometries": summary}


def average_seeds(arguments, conditions=CONDITIONS):
    averaged = {}
    for geometry in arguments[0]["geometries"]:
        averaged[geometry] = {}
        for condition in conditions:
            metrics = [a["geometries"][geometry][condition] for a in arguments]
            estimates = {}
            for key in metrics[0]:
                estimates[key] = [m[key] for m in metrics if m[key] is not None]
            averaged[geometry][condition] = {
                key: float(np.mean(values)) if values else None for key, values in estimates.items()
            }
    return averaged


def summarize(results):
    aggregate = {name: average_seeds(estimates) for name, estimates in results.items()}
    output = {}
    for name, geometries in aggregate.items():
        output[name] = {}
        for condition in CONDITIONS:
            rows = [conditions[condition] for conditions in geometries.values()]
            for_metric = {}
            for key in rows[0]:
                values = [r[key] for r in rows if r[key] is not None]
                for_metric[key] = bootstrap_group_mean(values, 802) if values else None
            output[name][condition] = for_metric
    comparisons = {}
    for label, first, second in (
        ("fewshot_transfer_minus_scratch", "fewshot_transfer", "fewshot_scratch"),
        ("fewshot_transfer_minus_physical", "fewshot_transfer", "physical"),
        ("zero_shot_minus_source_cutoff_physical", "zero_shot", "physical_source_cutoff"),
        ("shared_minus_target_full", "shared_matched", "target_full"),
    ):
        values = [
            row["combined"]["effective_region_coverage"]
            - aggregate[second][key]["combined"]["effective_region_coverage"]
            for key, row in aggregate[first].items()
        ]
        comparisons[label] = bootstrap_group_mean(values, 803)
    return output, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    fixtures = list(new_groups(SEED, "p3m", SPLITS))
    by_role = {}
    for fixture in fixtures:
        batch = build_batch(fixture)
        by_role.setdefault((batch.static.model.family, fixture.role), []).append(batch)
    families = tuple(sorted({key[0] for key in by_role}))
    outcomes = {}
    for architecture in ("mlp", "gnn"):
        raw = {family: {} for family in families}
        graph = architecture == "gnn"
        for seed in TRAIN_SEEDS:
            source_model = {f: train(by_role[f, "train"], graph, seed, 24) for f in families}
            balanced = [batch for f in families for batch in by_role[f, "train"][::2]]
            shared = train(balanced, graph, seed, 24)
            for source, target in (families, families[::-1]):
                support = by_role[target, "support"]
                calibrated = by_role[target, "calibration"]
                source_calibration = by_role[source, "calibration"]
                test = by_role[target, "test"]
                fine_tuned = train(support, graph, seed, 12, source_model[source])
                scratch = train(support, graph, seed, 12)
                arms = {
                    "physical": (None, calibrated),
                    "physical_source_cutoff": (None, source_calibration),
                    "zero_shot": (source_model[source], source_calibration),
                    "target_health_calibration": (source_model[source], calibrated),
                    "fewshot_transfer": (fine_tuned, calibrated),
                    "fewshot_scratch": (scratch, calibrated),
                    "target_full": (source_model[target], calibrated),
                    "shared_matched": (shared, calibrated),
                }
                for name, (model, calibration) in arms.items():
                    raw[target].setdefault(name, []).append(assess(model, calibration, test))
        outcomes[architecture] = {}
        for family, metrics in raw.items():
            summary, comparisons = summarize(metrics)
            rate = summary["fewshot_transfer"]["combined"]
            passed = (rate["health_false_alarm"]["mean"] <= .075
                      and rate["effective_region_coverage"]["mean"] >= .20
                      and comparisons["fewshot_transfer_minus_scratch"]["interval_95"][0] > 0)
            outcomes[architecture][family] = {"metrics": summary, "comparisons": comparisons,
                                               "fewshot_passed": bool(passed), "per_seed": metrics}
            print(f"{architecture} to {family}: few-shot criterion {passed}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, {"geometry_seed": SEED, "train_seeds": TRAIN_SEEDS,
                            "geometry_splits": [{"id": g.id, "role": g.role, "template": g.subtype,
                                                 "geometry": g.geometry} for g in fixtures],
                            "outcomes": outcomes})


if __name__ == "__main__":
    main()
