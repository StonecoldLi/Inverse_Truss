"""Stage 3 USRP paired static observation entry point for registered axial models."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from run_fixed_observation_inversion import Inverse, SHORTLIST
from run_mixed_static_readouts import Pool
from run_observation_check import LIMIT, save_json
from benchmarks import Case
from pilot_models import Group
from usrp import VERSION as BENCHMARK_VERSION, decode_model, direction, direction_is_fixed

VERSION = "usrp-spatial-paired-static-0.1"
TASK = "axial_section_loss_regions"
SOURCES = ("simulation", "field_measured")


class InputOutsideScope(ValueError):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


@dataclass(frozen=True)
class PairedInput:
    group: Group
    sensors: tuple
    difference: np.ndarray
    noise: dict
    signature: str
    source: str


def from_benchmark_pair(reference, current, regions, channels, calibration):
    """Select the registered readouts from two archived spatial USRP benchmark inputs."""
    records = reference, current
    if any(r["schema_version"] != BENCHMARK_VERSION for r in records):
        raise ValueError("Expected phase 1 benchmark USRP records")
    reference_view, current_view = (r["input_view"] for r in records)
    first, second = (v["observations"] for v in (reference_view, current_view))
    if (reference_view["model"] != current_view["model"] or first["reference"] != {"relation": "none", "case_id": None}
            or second["reference"] != {"relation": "paired", "case_id": reference["case_id"]}):
        raise ValueError("Benchmark records must share a nominal model and declare the same healthy reference")
    model = reference_view["model"]
    acquisitions = []
    for record, observation in zip(records, (first, second)):
        lookup = {(load["load_case_id"], c["node"], c["quantity"], tuple(c["axis"])): c
                  for load in observation["static"] for c in load["channels"]}
        selected = [lookup.get((c["load"], c["node"], c["quantity"], tuple(c["axis"]))) for c in channels]
        if any(value is not None and value["unit"] != spec["unit"] for value, spec in zip(selected, channels)):
            raise ValueError("Archive readout and requested channel units do not match")
        acquisitions.append({"id": record["case_id"], "model_id": model["model_id"],
                             "source": observation["source"],
                             "values_m": [c["value"] if c else None for c in selected],
                             "status": [c["status"] if c else "missing" for c in selected]})
    acquisitions[1]["reference_id"] = reference["case_id"]
    return {"schema_version": VERSION, "input_view": {
        "task": TASK, "model": model, "reference": acquisitions[0], "current": acquisitions[1],
        "regions": [{"member_id": member, "region": region} for member, region in regions.items()],
        "channels": channels, "difference_calibration": calibration,
    }}


def observations(state):
    expected = 18
    values, statuses = state["values_m"], state["status"]
    if len(values) != expected or len(statuses) != expected:
        raise ValueError("Each acquisition must describe all 18 ordered channels")
    if any(status not in ("observed", "missing", "constrained") for status in statuses):
        raise ValueError("Unknown readout status")
    if any((status == "missing") != (value is None) for value, status in zip(values, statuses)):
        raise ValueError("Only missing readings have a null value")
    if "missing" in statuses:
        raise InputOutsideScope("insufficient_observations", "missing_readout")
    if "constrained" in statuses:
        raise InputOutsideScope("not_applicable", "constrained_or_support_motion_readout")
    values = np.asarray(values, dtype=float)
    if values.shape != (expected,) or not np.isfinite(values).all():
        raise ValueError("Expected finite scalar displacement readings in metres")
    return values


def prepare_input(record):
    if record["schema_version"] != VERSION:
        raise InputOutsideScope("not_applicable", "unsupported_input_version")
    view = record["input_view"]
    if view["task"] != TASK:
        raise InputOutsideScope("not_applicable", "unsupported_inverse_parameter")
    nominal = view["model"]
    if any(row["kind"] != "axial_bar" for row in nominal["elements"]):
        raise InputOutsideScope("not_applicable", "requires_axial_bar_mechanics")
    model = decode_model(nominal)
    if len(model.elements) < SHORTLIST or len(model.elements) != len(nominal["members"]):
        raise InputOutsideScope("not_applicable", "requires_one_element_per_member_and_eight_members")
    if sum(r.axis == (0., 0., 1.) for r in model.restraints) < 2:
        raise InputOutsideScope("not_applicable", "requires_registered_vertical_support_axes")
    loads = tuple(load.id for load in model.loads)
    if len(loads) != 3 or any(not any(any(action.force) for action in load.actions) for load in model.loads):
        raise InputOutsideScope("insufficient_observations", "requires_three_nonzero_load_cases")
    reference = view.get("reference")
    if reference is None:
        raise InputOutsideScope("insufficient_observations", "no_paired_reference")
    current = view["current"]
    source = current["source"]
    if source not in SOURCES:
        raise InputOutsideScope("not_applicable", "unsupported_observation_source")
    if (reference["source"] != source or not reference["id"] or not current["id"]
            or current["id"] == reference["id"] or current["reference_id"] != reference["id"]
            or any(a["model_id"] != model.id for a in (current, reference))):
        raise ValueError("Acquisitions must be distinct and linked to the same reference and model")
    channels = view["channels"]
    if len(channels) != 18:
        raise InputOutsideScope("insufficient_observations", "requires_six_channels_at_three_loads")
    ordering = [(c["node"], direction(c["axis"]), c["load"]) for c in channels]
    sensors = tuple((node, axis) for node, axis, _ in ordering[::3])
    if (len(set(sensors)) != 6 or ordering != [(n, a, load) for n, a in sensors for load in loads]
            or any(c["unit"] != "m" or c["quantity"] != "translation" for c in channels)):
        raise ValueError("Readouts must describe six unique node-directions in node/direction then load order")
    axis_names = {(1., 0., 0.): "X", (0., 0., 1.): "Z"}
    if any(node not in model.nodes for node, _ in sensors):
        raise ValueError("Readout refers to an unknown model node")
    if any(axis not in axis_names for _, axis in sensors):
        raise InputOutsideScope("not_applicable", "requires_registered_x_or_z_direction")
    if any(direction_is_fixed(model.restraints, node, "translation", axis) for node, axis in sensors):
        raise InputOutsideScope("not_applicable", "constrained_or_support_motion_readout")
    difference = observations(current) - observations(reference)
    regions = {row["member_id"]: row["region"] for row in view["regions"]}
    if (len(regions) != len(view["regions"]) or regions.keys() != {e.member_id for e in model.elements}
            or any(not isinstance(name, str) or not name.strip() for name in regions.values())):
        raise ValueError("Every physical member must belong to exactly one named nominal region")
    covariance = view.get("difference_calibration")
    if covariance is None:
        raise InputOutsideScope("insufficient_observations", "difference_covariance_missing")
    expected = [{"node": str(node), "axis": axis_names[axis], "load": load} for node, axis, load in ordering]
    received = [{"node": str(c["node"]), "axis": c["axis"], "load": c["load"]} for c in covariance["channels"]]
    if received != expected or not covariance["id"]:
        raise ValueError("Difference covariance requires a calibration ID and identical ordered channels")
    lower = np.asarray(covariance["difference_cholesky_m"], dtype=float)
    if (lower.shape != (18, 18) or not np.isfinite(lower).all() or not np.array_equal(lower, np.tril(lower))
            or (np.diag(lower) <= 0).any()):
        raise ValueError("Difference covariance requires an 18x18 lower Cholesky factor in metres")
    identity = (VERSION, TASK, nominal, view["regions"], channels, covariance, source)
    signature = sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    healthy = Case(reference["id"], model)
    group = Group(model.id, "paired_input", "infer", (healthy,), regions, {})
    return PairedInput(group, sensors, difference, covariance, signature, source)


def graph_ranker(checkpoint, key):
    import torch
    from run_transfer_baselines import EdgeRanker

    sections = key.split("/")
    if len(sections) != 4 or sections[0] != "all_vertical" or sections[2] != "gnn":
        raise ValueError("This input entry point expects an all_vertical GNN checkpoint")
    archive = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if archive["format"] != "phase3-edge-ranker-1" or archive["feature_count"] != 9:
        raise ValueError("Unsupported checkpoint")
    model = EdgeRanker(9, graph=True)
    model.load_state_dict(archive["networks"][key])
    return model.eval()


def scores_for(data, model=None):
    pool = Pool(data.group, observed_sensors=data.sensors)
    inverse = Inverse(pool, data.group, calibration=data.noise)
    layout = inverse.layout
    if not np.any(layout.directions):
        raise InputOutsideScope("insufficient_observations", "no_projected_member_sensitivity")
    readings = data.difference[None, :]
    fits, _, cost = inverse.predict_measured(readings)
    scores = {f"fe_{name}": (float(score[0]), indices[0]) for name, (score, indices) in fits.items()}
    white = layout.whiten_selected(readings.reshape(1, 6, 3))
    projected = white @ layout.projector
    matched = projected @ layout.directions
    members = pool.static.region_members
    methods = {"projection_all_vertical": matched}
    if model is not None:
        import torch
        from run_transfer_baselines import edge_encoding, observation_features

        geometry, adjacency = edge_encoding(pool.static, layout.projected)
        with torch.no_grad():
            features = observation_features(projected, geometry, layout.directions)
            edge = model(torch.tensor(features, dtype=torch.float32), torch.tensor(adjacency, dtype=torch.float32))
        methods["gnn_all_vertical"] = edge.numpy()
    for name, edge in methods.items():
        regional = np.asarray([edge[0, indices].max() for indices in members])
        scores[name] = float(regional.max()), np.argsort(-regional, kind="stable")[:LIMIT]
    return {name: {"score": score, "regions": [pool.static.regions[i] for i in indices if i >= 0]}
            for name, (score, indices) in scores.items()}, cost


def infer(record, model=None, *, model_id=None, alarm_profile=None):
    if (model is None) != (model_id is None):
        raise ValueError("A learned scorer and its checkpoint identifier are required together")
    try:
        data = prepare_input(record)
        scores, cost = scores_for(data, model)
    except InputOutsideScope as exc:
        return {"status": exc.status, "reason": str(exc), "candidate_regions": []}
    response = {"status": "diagnostic_only", "reason": "independent_health_alarm_profile_required",
                "candidate_regions": [], "layout_signature": data.signature, "observation_source": data.source,
                "diagnostics": scores, "precise_fe_evaluations": cost}
    if alarm_profile is None:
        return response
    scorer = alarm_profile["scorer"]
    threshold = alarm_profile["threshold"]
    expected_model = model_id if scorer == "gnn_all_vertical" else None
    if (alarm_profile["layout_signature"] != data.signature or alarm_profile.get("network") != expected_model
            or scorer not in scores or not alarm_profile.get("independent_health_id") or not np.isfinite(threshold)):
        raise ValueError("Alarm profile must match the source, nominal model, layout, covariance and scorer")
    decision = scores[scorer]["score"] > threshold
    response.update(status="regional_candidates" if decision else "not_alarmed",
                    reason="above_registered_threshold" if decision else "below_registered_threshold",
                    candidate_regions=scores[scorer]["regions"] if decision else [])
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--network")
    parser.add_argument("--alarm-profile", type=Path)
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.network):
        parser.error("--checkpoint and --network are required together")
    record = json.loads(args.input.read_text(encoding="utf-8"))
    model = graph_ranker(args.checkpoint, args.network) if args.checkpoint else None
    profile = json.loads(args.alarm_profile.read_text(encoding="utf-8")) if args.alarm_profile else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, infer(record, model, model_id=args.network, alarm_profile=profile))


if __name__ == "__main__":
    main()
