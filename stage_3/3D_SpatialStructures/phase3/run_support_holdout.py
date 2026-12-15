"""Compare support-aware inversions at fixed and augmented observation budgets."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import zlib

import numpy as np
from scipy.linalg import eigvalsh

from run_observation_check import (
    LIMIT, StaticModel, bootstrap_group_mean, case_group, designs, grid_geometry,
    groups, innovations, load_record, relative_error, response_vector, save_json,
    truss_geometry, unit_columns, verify_archived_responses,
)
from physics import AxialFE


SEED = 20261124
ARMS = {"projection18": None, "profile18": None, "profile26": .002, "profile26_noisier": .005}
SCENARIOS = ("nominal", "registered_support", "new_support", "two_supports")


def fixtures(seed=SEED, prefix="p3hold"):
    for family, builder in enumerate((truss_geometry, grid_geometry)):
        for variant in range(2):
            for cohort, (role, count) in enumerate((("calibration", 3), ("standard", 6), ("heldout_size", 6))):
                for number in range(count):
                    rng = np.random.default_rng(np.random.SeedSequence([seed, family, variant, cohort, number]))
                    template = f"{('tr', 'gr')[family]}{variant + 1}"
                    name = f"{prefix}_{template}_{role}_{number + 1:02}"
                    expanded = ({"bays": 5} if family == 0 else {"shape": (6, 5)})
                    model, regions, geometry = builder(name, variant, rng, **(expanded if cohort == 2 else {}))
                    yield case_group(model, regions, geometry, template, role, rng)


class ModalModel:
    def __init__(self, static):
        self.static = static
        self.count = static.model.n_modes
        fe = static.fe
        self.vertical = [3 * fe.rows[r.node] + 2 for r in static.model.restraints if r.axis == (0., 0., 1.)]
        self.stiffness_scale = float(np.median(fe.axial_stiffness))
        self.elements = {}
        for index, element in enumerate(static.model.elements):
            i, j = (fe.rows[node] for node in element.nodes)
            indices = [3 * node + axis for node in (i, j) for axis in range(3)]
            start, end = (static.model.nodes[node] for node in element.nodes)
            length = np.linalg.norm(np.subtract(end, start))
            mass = element.density * element.area * length / 6 * np.kron([[2, 1], [1, 2]], np.eye(3))
            self.elements[element.member_id] = (index, indices, mass)
        self.nominal = self.modes()

    def system(self, springs):
        fe = self.static.fe
        releases = np.eye(fe.n)[:, [row for row, _ in springs]]
        basis = np.column_stack((fe.free, releases))
        stiffness = basis.T @ fe.stiffness @ basis
        for index, (_, ratio) in enumerate(springs, fe.free.shape[1]):
            stiffness[index, index] += self.stiffness_scale * ratio
        return basis, stiffness, basis.T @ fe.mass @ basis

    def reductions(self, basis, member):
        fe = self.static.fe
        index, indices, local_mass = self.elements[member]
        row = fe.compatibility[index] @ basis
        mapping = basis[indices]
        return fe.axial_stiffness[index] * np.outer(row, row), mapping.T @ local_mass @ mapping

    def frequencies(self, stiffness, mass):
        eigen = eigvalsh(stiffness, mass, subset_by_index=(0, self.count - 1), check_finite=False)
        if np.any(eigen <= 0):
            raise ValueError("Nonpositive eigenvalue in released-support model")
        return np.sqrt(eigen) / (2 * np.pi)

    def modes(self, losses=None, springs=()):
        basis, stiffness, mass = self.system(springs)
        for member, loss in (losses or {}).items():
            delta_k, delta_m = self.reductions(basis, member)
            stiffness -= loss * delta_k
            mass -= loss * delta_m
        return self.frequencies(stiffness, mass)

    def dictionary(self, springs):
        basis, stiffness, mass = self.system(springs)
        single = [self.frequencies(stiffness - .20 * dk, mass - .20 * dm)
                  for dk, dm in (self.reductions(basis, int(member)) for member in self.static.member_ids)]
        return np.column_stack((self.frequencies(stiffness, mass), np.asarray(single).T))

    def displacements(self, losses, springs):
        basis, stiffness, _ = self.system(springs)
        for member, loss in losses.items():
            stiffness -= loss * self.reductions(basis, member)[0]
        return basis @ np.linalg.solve(stiffness, basis.T @ self.static.force)


class Profile:
    def __init__(self, static, nominal, frequency, members):
        self.nominal = nominal
        self.gain_norm = np.sum(static**2, axis=0)
        self.gain_basis = static
        self.static_delta = static - nominal[:, None]
        self.frequency_delta = frequency
        self.members = members

    def fit(self, observations, frequencies, sigma):
        static_fit = (np.sum(observations**2, axis=1)[:, None] + np.sum(self.static_delta**2, axis=0)
                      - 2 * observations @ self.static_delta)
        cross = observations @ self.gain_basis - np.sum(self.static_delta * self.gain_basis, axis=0)
        gain = np.clip(cross / np.maximum(self.gain_norm, 1e-30), -.08, .08)
        fit = static_fit - 2 * gain * cross + gain**2 * self.gain_norm
        count = len(self.nominal)
        if sigma is not None:
            scale = np.sqrt(2) * sigma
            fit += (np.sum(frequencies**2, axis=1)[:, None] + np.sum(self.frequency_delta**2, axis=0)
                    - 2 * frequencies @ self.frequency_delta) / scale**2
            count += frequencies.shape[1]
        ranked = fit.reshape(len(observations), -1, self.members + 1).min(axis=1)
        evidence = ranked[:, :1] - ranked[:, 1:]
        return evidence.max(axis=1), evidence, np.maximum(ranked.min(axis=1), 0.) / count


def model_for(group):
    static = StaticModel(group)
    arm = designs(static)["joint"]
    modal = ModalModel(static)
    supports = [()] + [((row, ratio),) for row in modal.vertical for ratio in (5., 10., 20.)]
    static_blocks = []
    modal_blocks = []
    for condition in supports:
        spring = (condition[0][0], condition[0][1] * modal.stiffness_scale) if condition else None
        base, _, singles = static.dictionary(spring)
        static_blocks.append(arm.read(np.concatenate((base[:, :, None], singles), axis=2)))
        modal_blocks.append(modal.dictionary(condition))
    nominal = modal.nominal[:, None]
    profile = Profile(np.concatenate(static_blocks, axis=1), arm.read(static.nominal),
                      np.concatenate(modal_blocks, axis=1) / nominal - 1, len(static.member_ids))
    return static, arm, modal, profile


def frequency_noise(group, case_id, count, modes):
    ref_key = zlib.crc32(group.id.encode())
    cur_key = zlib.crc32(case_id.encode())
    reference = np.random.default_rng(np.random.SeedSequence([SEED, ref_key, 1]))
    current = np.random.default_rng(np.random.SeedSequence([SEED, cur_key, 2]))
    return current.standard_normal((count, modes)) - reference.standard_normal((count, modes))


def scores(arm, profile, static_obs, modal_delta, modal_noise):
    evidence = static_obs @ unit_columns(arm.projected)
    yield "projection18", evidence.max(axis=1), evidence, np.zeros(len(evidence))
    for name, sigma in ARMS.items():
        if name == "projection18":
            continue
        frequencies = modal_delta + (0. if sigma is None else sigma) * modal_noise
        yield name, *profile.fit(static_obs, frequencies, sigma)


@dataclass(frozen=True)
class State:
    id: str
    losses: dict
    diagnostic: bool = False


def support_scenarios(static):
    first, second = static.sites
    return {
        "nominal": ((), 1.),
        "registered_support": (((first, 10.),), 1.05),
        "new_support": (((second, 7.5),), 1.05),
        "two_supports": (((first, 12.5), (second, 7.5)), 1.05),
    }


def states_with_diagnostics(group, static):
    states = [State(case.id, case.area_losses) for case in group.cases]
    for index, adjacent in enumerate(static.support_members):
        states.append(State(f"{group.id}_near_{index}", {min(adjacent): .20}, True))
    return states


def assess(group, built, thresholds):
    static, arm, modal, profile = built
    scenarios = support_scenarios(static)
    for state in states_with_diagnostics(group, static):
        noise = innovations(group, state.id, static, 48)
        modal_noise = frequency_noise(group, state.id, 48, modal.count)
        truth = sorted({static.region_index[group.regions[member]] for member in state.losses})
        for scenario, (springs, gain) in scenarios.items():
            displacement = gain * modal.displacements(state.losses, springs) - static.nominal
            static_obs = arm.draw(displacement, *noise)
            modal_delta = modal.modes(state.losses, springs) / modal.nominal - 1
            affected = set().union(*(static.support_members[static.sites.index(row)] for row, _ in springs))
            adjacent = bool(affected & state.losses.keys())
            if state.diagnostic and not adjacent:
                continue
            for name, alarm, evidence, residual in scores(arm, profile, static_obs, modal_delta, modal_noise):
                gate = thresholds[name]
                refused = residual > gate["residual"] if gate["residual"] is not None else np.zeros(len(alarm), bool)
                accepted = (alarm > gate["alarm"]) & ~refused
                regional = np.column_stack([evidence[:, idx].max(axis=1) for idx in static.region_members])
                ranked = np.argsort(-regional, axis=1, kind="stable")[:, :LIMIT]
                hit = np.all([np.any(ranked == target, axis=1) for target in truth], axis=0) if truth else False
                yield {"scenario": scenario, "arm": name, "state": state.id, "damaged": bool(truth),
                       "diagnostic": state.diagnostic, "adjacent_to_affected_support": adjacent,
                       "trials": len(alarm), "accepted": int(accepted.sum()), "refused": int(refused.sum()),
                       "hits": int(np.count_nonzero(accepted & hit)),
                       "candidates": int(accepted.sum()) * ranked.shape[1],
                       "mean_squared_fit_per_readout": float(residual.mean()) if gate["residual"] is not None else None}


def calibrate(groups, metadata):
    scores_by_family = {}
    for group in groups:
        built = model_for(group)
        static, arm, modal, profile = built
        family = static.model.family
        register_geometry(group, built, metadata)
        reference = arm.draw(np.zeros_like(static.nominal), *innovations(group, group.cases[0].id, static, 128))
        modal_noise = frequency_noise(group, group.cases[0].id, 128, modal.count)
        for name, alarm, _, residual in scores(arm, profile, reference, 0., modal_noise):
            scores_by_family.setdefault(family, {}).setdefault(name, []).append((alarm, residual))
    return {family: {name: {"alarm": float(np.quantile(np.concatenate([a for a, _ in samples]), .95)),
                            "residual": float(np.quantile(np.concatenate([r for _, r in samples]), .99))
                            if name != "projection18" else None}
                     for name, samples in arms.items()} for family, arms in scores_by_family.items()}


def register_geometry(group, built, metadata):
    static, arm, modal, _ = built
    metadata[group.id] = {
        "family": static.model.family, "cohort": group.role, "geometry": group.geometry, "template": group.subtype,
        "nodes": len(static.model.nodes), "members": len(static.member_ids), "regions": static.regions,
        "sensors": [static.fe.nodes[i] for i in arm.nodes], "loads": [static.model.loads[i].id for i in arm.loads],
        "support_nodes": [static.fe.nodes[row // 3] for row in modal.vertical],
        "ranked_sites": [static.fe.nodes[row // 3] for row in static.sites],
    }


def measures(rows):
    health = next(row for row in rows if not row["damaged"])
    damage = [row for row in rows if row["damaged"] and not row["diagnostic"]]
    nearby = [row for row in rows if row["adjacent_to_affected_support"] and row["diagnostic"]]
    trials = sum(row["trials"] for row in damage)
    accepted = sum(row["accepted"] for row in damage)
    refused = sum(row["refused"] for row in damage)
    hits = sum(row["hits"] for row in damage)
    residual = [row["mean_squared_fit_per_readout"] for row in damage
                if row["mean_squared_fit_per_readout"] is not None]
    return {
        "health_false_alarm": health["accepted"] / health["trials"],
        "health_refusal": health["refused"] / health["trials"],
        "damage_alarm": accepted / trials, "damage_refusal": refused / trials,
        "damage_below_alarm_and_not_refused": 1 - (accepted + refused) / trials,
        "effective_region_coverage": hits / trials, "coverage_given_alarm": hits / accepted if accepted else None,
        "candidate_count_given_alarm": sum(row["candidates"] for row in damage) / accepted if accepted else None,
        "near_support_effective_coverage": sum(row["hits"] for row in nearby) / sum(row["trials"] for row in nearby)
        if nearby else None,
        "health_squared_fit_per_readout": health["mean_squared_fit_per_readout"],
        "damage_squared_fit_per_readout": float(np.mean(residual)) if residual else None,
    }


def summarize(metadata, raw, arms=ARMS, comparison=("frequency_gain", "profile26", "profile18")):
    difference_name, preferred, baseline = comparison
    by_group = {
        group: {scenario: {name: measures([row for row in rows if (row["scenario"], row["arm"]) == (scenario, name)])
                           for name in arms} for scenario in SCENARIOS}
        for group, rows in raw.items()
    }
    summary = {}
    target = "effective_region_coverage"
    for family in sorted({row["family"] for row in metadata.values()}):
        cohorts = {}
        summary[family] = cohorts
        for cohort in ("standard", "heldout_size"):
            selected = [values for group, values in by_group.items()
                        if metadata[group]["family"] == family and metadata[group]["cohort"] == cohort]
            cohorts[cohort] = {}
            for scenario in SCENARIOS:
                methods = cohorts[cohort][scenario] = {}
                for name in arms:
                    results = [entry[scenario][name] for entry in selected]
                    methods[name] = {
                        key: bootstrap_group_mean(values, 540) if values else None
                        for key in results[0]
                        for values in [[row[key] for row in results if row[key] is not None]]
                    }
                differences = [r[scenario][preferred][target] - r[scenario][baseline][target] for r in selected]
                methods[difference_name] = bootstrap_group_mean(differences, 541)
        cohorts["size_gap"] = {}
        rng = np.random.default_rng(SEED)
        for scenario in SCENARIOS:
            draws, means = [], []
            for cohort in ("standard", "heldout_size"):
                values = np.asarray([v[scenario][preferred][target] for k, v in by_group.items()
                                     if metadata[k]["family"] == family and metadata[k]["cohort"] == cohort])
                draws.append(rng.choice(values, (2000, len(values)), replace=True).mean(axis=1))
                means.append(values.mean())
            cohorts["size_gap"][scenario] = {
                "mean": float(means[1] - means[0]),
                "interval_95": np.quantile(draws[1] - draws[0], [.025, .975]).tolist(),
            }
    return summary


def verify_models():
    checks = {"archived_apdl_displacement": verify_archived_responses(), "modes": {}}
    archive = Path(__file__).resolve().parents[1] / "phase2" / "results" / "pilot"
    for group in groups():
        if group.id not in ("tr1_01", "gr1_01"):
            continue
        static = StaticModel(group)
        modal = ModalModel(static)
        archived = response_vector(load_record(archive / group.id, group.cases[0].id), group.cases[0].model)
        damaged = group.cases[4]
        independent = AxialFE(damaged).modal()[0][:modal.count]
        first = int(static.member_ids[0])
        spring = ((static.sites[1], 10.),)
        dictionary = modal.dictionary(spring)
        errors = {
            "archived_apdl": relative_error(modal.nominal, archived[-modal.count:]),
            "independent_damaged": relative_error(modal.modes(damaged.area_losses), independent),
            "spring_dictionary": relative_error(dictionary[:, 1], modal.modes({first: .20}, spring)),
            "spring_displacement": relative_error(modal.displacements({first: .20}, spring),
                                                  static.solve({first: .20}, (spring[0][0], 10 * modal.stiffness_scale))),
        }
        if max(errors.values()) >= 1e-9:
            raise ValueError(f"{group.id} finite-element mismatch: {errors}")
        checks["modes"][group.id] = errors
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = verify_models()
    split = list(fixtures())
    metadata, raw = {}, {}
    thresholds = calibrate([g for g in split if g.role == "calibration"], metadata)
    print(f"Calibrated on {len(metadata)} geometries", flush=True)
    for group in split:
        if group.role == "calibration":
            continue
        built = model_for(group)
        register_geometry(group, built, metadata)
        raw[group.id] = list(assess(group, built, thresholds[built[0].model.family]))
        if len(raw) % 12 == 0:
            print(f"Scored {len(raw)} test geometries", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, {"seed": SEED, "groups": metadata, "checks": checks, "thresholds": thresholds,
                            "families": summarize(metadata, raw), "test_rows_by_geometry": raw})


if __name__ == "__main__":
    main()
