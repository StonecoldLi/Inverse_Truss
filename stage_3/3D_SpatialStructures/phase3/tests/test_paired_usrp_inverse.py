from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

PHASE3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE3))
from paired_usrp_inverse import TASK, VERSION, from_benchmark_pair, infer, prepare_input
from run_fixed_observation_inversion import Inverse
from run_mixed_static_readouts import Pool
from run_observation_check import Readouts, StaticModel, groups, load_record, spatial_nodes, unit_columns
from run_transfer_baselines import EdgeRanker, edge_encoding, observation_features
from run_transfer_confirmation import test_groups as paired_test_groups
from benchmarks import mixed_frame
from usrp import model_view


def serialized_example():
    _, group = next(paired_test_groups())
    pool = Pool(group)
    static = pool.static
    model = replace(static.model, loads=tuple(static.model.loads[i] for i in pool.loads))
    axes = {(0., 0., 1.): "Z"}
    channels, calibration_rows = [], []
    for sensor in pool.channels[:6]:
        for load in model.loads:
            channels.append({"node": sensor.identifier, "axis": list(sensor.direction), "load": load.id,
                             "quantity": "translation", "unit": "m"})
            calibration_rows.append({"node": str(sensor.identifier), "axis": axes[sensor.direction], "load": load.id})
    nominal = pool.apply(static.nominal)[:6].ravel()
    truth = group.cases[1]
    current = pool.apply(1.05 * static.solve(truth.area_losses, (static.sites[1], .75 * static.spring[1])))[:6].ravel()
    lower = np.diag(np.sqrt(2) * pool.sigma[:6].ravel())
    reference = {"id": f"{model.id}_reference", "model_id": model.id, "source": "simulation",
                 "status": ["observed"] * 18, "values_m": nominal.tolist()}
    record = {
        "schema_version": VERSION,
        "input_view": {
            "task": TASK, "model": model_view(model), "channels": channels,
            "regions": [{"member_id": member, "region": region} for member, region in group.regions.items()],
            "reference": reference,
            "current": {**reference, "id": truth.id, "values_m": current.tolist(), "reference_id": reference["id"]},
            "difference_calibration": {"id": "synthetic_sigma_phase3", "channels": calibration_rows,
                                       "difference_cholesky_m": lower.tolist()},
        },
        "supervision_view": {"section_area_loss": truth.area_losses},
        "audit_view": {"case_type": "synthetic_check", "母几何": group.id},
    }
    return record, group, pool, nominal, current


@pytest.fixture
def example():
    request, group, pool, nominal, current = serialized_example()
    return json.loads(json.dumps(request)), group, pool, nominal, current


def test_continuous_solver_roundtrip_and_labels_not_read(example):
    request, group, pool, nominal, current = example
    expected, _, cost = Inverse(pool, group).predict_measured((current - nominal)[None])
    diagnostic = infer(request)
    assert diagnostic["status"] == "diagnostic_only" and diagnostic["candidate_regions"] == []
    assert diagnostic["precise_fe_evaluations"] == cost == 504
    for key, (score, ranking) in expected.items():
        row = diagnostic["diagnostics"][f"fe_{key}"]
        np.testing.assert_allclose(row["score"], score[0], rtol=1e-10, atol=1e-9)
        assert row["regions"] == [pool.static.regions[i] for i in ranking[0] if i >= 0]
    request["supervision_view"] = {"this_is_not_a_model_input": "change target"}
    request.pop("audit_view")
    assert infer(request) == diagnostic


def test_gnn_matches_native_observations(example):
    request, _, pool, _, _ = example
    static = pool.static
    nodes = [static.fe.rows[c.identifier] for c in pool.channels[:6]]
    deltas = tuple(static.solve({}, (row, static.spring[1])) - static.nominal for row in pool.supports)
    readouts = Readouts(static, nodes, pool.loads, support_deltas=deltas)
    below_floor = np.linalg.norm(readouts.projected, axis=0) <= 1e-10 * np.linalg.norm(readouts.fingerprints, axis=0).max()
    readouts.projected[:, below_floor] = 0.
    geometry, adjacency = edge_encoding(static, readouts.projected)
    raw = prepare_input(request).difference.reshape(6, 3).T.ravel()
    white = (raw / (np.sqrt(2) * readouts.scale * .01)) @ readouts.projector
    features = observation_features(white[None], geometry, unit_columns(readouts.projected))
    torch.manual_seed(10)
    model = EdgeRanker(9, True).eval()
    with torch.no_grad():
        expected = model(torch.tensor(features, dtype=torch.float32), torch.tensor(adjacency, dtype=torch.float32)).numpy()[0]
    regional = np.array([expected[idx].max() for idx in static.region_members])
    response = infer(request, model, model_id="test-network")
    actual = response["diagnostics"]["gnn_all_vertical"]
    np.testing.assert_allclose(actual["score"], regional.max(), rtol=1e-6, atol=1e-7)
    assert actual["regions"] == [static.regions[i] for i in np.argsort(-regional)[:3]]


def test_input_status_and_alarm_policy(example):
    request = example[0]
    for change, status, reason in (
        ("reference", "insufficient_observations", "no_paired_reference"),
        ("covariance", "insufficient_observations", "difference_covariance_missing"),
        ("missing", "insufficient_observations", "missing_readout"),
        ("member", "not_applicable", "requires_axial_bar_mechanics"),
    ):
        case = deepcopy(request)
        view = case["input_view"]
        if change == "reference":
            view["reference"] = None
        elif change == "covariance":
            view.pop("difference_calibration")
        elif change == "missing":
            view["current"]["status"][0] = "missing"
            view["current"]["values_m"][0] = None
        else:
            view["model"] = model_view(mixed_frame()[0].model)
        result = infer(case)
        assert (result["status"], result["reason"], result["candidate_regions"]) == (status, reason, [])
    order = deepcopy(request)
    channels = order["input_view"]["difference_calibration"]["channels"]
    channels[0], channels[1] = channels[1], channels[0]
    with pytest.raises(ValueError, match="identical ordered channels"):
        infer(order)
    diagnostic = infer(request)
    scorer = "fe_up_to_three"
    score = diagnostic["diagnostics"][scorer]["score"]
    profile = {"scorer": scorer, "layout_signature": diagnostic["layout_signature"],
               "threshold": score, "independent_health_id": "test-profile"}
    assert infer(request, alarm_profile=profile)["status"] == "not_alarmed"
    profile["threshold"] -= 1e-6
    assert infer(request, alarm_profile=profile)["status"] == "regional_candidates"
    changed = deepcopy(request)
    for key in ("reference", "current"):
        changed["input_view"][key]["source"] = "field_measured"
    assert infer(changed)["status"] == "diagnostic_only"
    with pytest.raises(ValueError, match="Alarm profile"):
        infer(changed, alarm_profile=profile)


def test_mixed_axes_and_correlated_calibration(example):
    request = example[0]
    view = request["input_view"]
    for c in view["channels"][:3]:
        c["axis"] = [1, 0, 0]
    for c in view["difference_calibration"]["channels"][:3]:
        c["axis"] = "X"
    data = prepare_input(request)
    pool = Pool(data.group, observed_sensors=data.sensors)
    assert pool.channels[0].direction == (1., 0., 0.)
    dof = 3 * pool.static.fe.rows[pool.channels[0].identifier]
    assert pool.channels[0].operator[dof] == 1.
    lower = view["difference_calibration"]["difference_cholesky_m"]
    lower[1][0] = lower[0][0] * .25
    data = prepare_input(request)
    inverse = Inverse(pool, data.group, calibration=data.noise)
    expected = np.linalg.solve(lower, data.difference)
    actual = inverse.layout.whiten_selected(data.difference.reshape(6, 3))
    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_archived_apdl_pairs_through_same_entrypoint():
    archive = PHASE3.parent / "phase2" / "results" / "pilot"
    checked = []
    for group in groups():
        if group.id not in {"tr1_01", "gr1_01"}:
            continue
        nominal, damaged = group.cases[:2]
        static = StaticModel(group)
        nodes = [static.fe.nodes[i] for i in spatial_nodes(static, 6)]
        loads = [load.id for load in nominal.model.loads]
        channels = [{"node": node, "axis": [0, 0, 1], "load": load, "quantity": "translation", "unit": "m"}
                    for node in nodes for load in loads]
        calibration = {"id": "archive_demo_assumed_uncertainty", "difference_cholesky_m": (np.eye(18) * 1e-6).tolist(),
                       "channels": [{"node": node, "axis": "Z", "load": load} for node in nodes for load in loads]}
        reference = load_record(archive / group.id, nominal.id)
        current = load_record(archive / group.id, damaged.id)
        reference.pop("supervision_view")
        current.pop("supervision_view")
        record = from_benchmark_pair(reference, current, group.regions, channels, calibration)
        measured = prepare_input(record).difference
        expected = static.solve(damaged.area_losses) - static.nominal
        rows = [3 * static.fe.rows[node] + 2 for node in nodes]
        np.testing.assert_allclose(measured, expected[rows, :3].ravel(), rtol=1e-9, atol=5e-16)
        scored = infer(record)
        assert scored["status"] == "diagnostic_only" and scored["precise_fe_evaluations"] == 504
        checked.append(group.id)
    assert set(checked) == {"tr1_01", "gr1_01"}
