from __future__ import annotations

import json
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

PHASE1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE1))

from benchmarks import benchmark_cases, mixed_frame, refine_beams, space_truss, transform_model
from physics import AxialFE, mixed_static
from run_phase1 import mixed_candidate_smoke
from usrp import decode_case, direction_is_fixed, encode_case, input_view, scale_units, verify_reference


def rotation():
    axis = np.array([1., 2., -1.])
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = 0.73
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def test_coordinate_rotation_and_support_projection():
    base, _ = space_truss()
    rotate = rotation()
    moved = replace(base, model=transform_model(base.model, rotate, (2.5, -1.5, 1.7)))
    original = AxialFE(base)
    transformed = AxialFE(decode_case(encode_case(moved)))
    for before, after in zip(base.model.loads, moved.model.loads):
        displacement, reaction, axial = original.static(before)
        moved_u, moved_r, moved_n = transformed.static(after)
        np.testing.assert_allclose(moved_u, displacement @ rotate.T, atol=1e-14, rtol=1e-10)
        np.testing.assert_allclose(moved_r, reaction @ rotate.T, atol=1e-9, rtol=1e-10)
        np.testing.assert_allclose(moved_n, axial, atol=1e-9, rtol=1e-10)
    np.testing.assert_allclose(transformed.modal()[0], original.modal()[0], rtol=1e-10)
    fully_fixed = base.model.restraints[0].node
    assert direction_is_fixed(moved.model.restraints, fully_fixed, "translation", (1., 0., 0.))


def test_axial_endpoint_reversal_and_noncontiguous_renumbering():
    case, _ = space_truss()
    model = case.model
    ids = {node: 900 + 7 * i for i, node in enumerate(reversed(list(model.nodes)))}
    changed = replace(model,
        nodes={ids[node]: model.nodes[node] for node in reversed(list(model.nodes))},
        elements=tuple(replace(element, nodes=tuple(ids[node] for node in reversed(element.nodes)))
                       for element in model.elements),
        restraints=tuple(replace(bound, node=ids[bound.node]) for bound in model.restraints),
        loads=tuple(replace(load, actions=tuple(replace(action, node=ids[action.node])
                                                for action in load.actions)) for load in model.loads))
    original, reindexed = AxialFE(case), AxialFE(replace(case, model=changed))
    order = [reindexed.rows[ids[node]] for node in model.nodes]
    u, reaction, axial = original.static(model.loads[0])
    v, reordered_reaction, reversed_axial = reindexed.static(changed.loads[0])
    np.testing.assert_allclose(v[order], u, atol=1e-14, rtol=1e-10)
    np.testing.assert_allclose(reordered_reaction[order], reaction, atol=1e-9, rtol=1e-10)
    np.testing.assert_allclose(reversed_axial, axial, atol=1e-9, rtol=1e-10)


@pytest.mark.parametrize("case", (space_truss()[0], mixed_frame()[0]))
def test_unit_conversion(case):
    model_in_millimetres = scale_units(case.model, 1000, 1, 1)
    restored = scale_units(model_in_millimetres, 0.001, 1, 1)
    restored_case = decode_case(encode_case(replace(case, model=restored)))
    if case.model.beam_nodes:
        for original, converted in zip(case.model.loads, restored.loads):
            expected = mixed_static(case, original)["translations"]
            measured = mixed_static(restored_case, converted)["translations"]
            np.testing.assert_allclose(list(measured.values()), list(expected.values()), atol=1e-14, rtol=1e-10)
    else:
        original_freq = AxialFE(case).modal()[0]
        np.testing.assert_allclose(AxialFE(restored_case).modal()[0], original_freq, rtol=1e-10)


def test_physical_member_identity_survives_beam_remeshing():
    coarse, damaged = mixed_frame()
    refined = refine_beams(coarse, 6)
    view = input_view(encode_case(refined))["model"]
    pieces = {member["id"]: member["element_ids"] for member in view["members"]}
    assert len(pieces[700]) == 12
    assert pieces[705] == [93]
    assert len(refined.model.elements) == 13
    refined_damaged = refine_beams(damaged, 6)
    verify_reference(encode_case(refined_damaged), encode_case(refined))
    assert refined_damaged.area_losses == damaged.area_losses


def test_three_views_reference_and_unsupported_element():
    healthy, damaged = mixed_frame()
    reference, record = map(encode_case, (healthy, damaged))
    verify_reference(record, reference)
    detached = input_view(record)
    record["supervision_view"]["targets"][0]["ratio"] = 0.3
    record["audit_view"]["trial"] = "private"
    assert input_view(record) == detached
    assert "supervision_view" not in detached
    assert "audit_view" not in detached
    bad = deepcopy(record)
    bad["input_view"]["model"]["elements"][0]["kind"] = "unknown"
    with pytest.raises(ValueError, match="Unregistered element"):
        decode_case(bad)


def test_saved_benchmarks_and_missing_channel_semantics():
    output = PHASE1 / "results" / "verified"
    report = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert len(report["cases"]) == 13
    for key in report["cases"]:
        record = json.loads((output / key / "usrp.json").read_text(encoding="utf-8"))
        assert decode_case(record).id == key
        for mask in ("U", "ROT"):  # Results contain no APDL-specific column names in model inputs.
            assert mask not in input_view(record)["model"]
        if key == "mixed_refined_damaged":
            assert mixed_candidate_smoke(record)[0]["section_loss_by_member"] == {705: .20}
    record = json.loads((output / "plane_healthy" / "usrp.json").read_text(encoding="utf-8"))
    channels = record["input_view"]["observations"]["static"][0]["channels"]
    assert any(channel["status"] == "constrained" and channel["value"] == 0 for channel in channels)
    missing = next(channel for channel in channels if channel["status"] == "observed")
    missing.update(status="missing", value=None)
    decode_case(record)
    missing["value"] = 0
    with pytest.raises(ValueError, match="status conflicts"):
        decode_case(record)


def test_independent_fixtures_have_expected_ranks():
    cases = {case.id: case for case in benchmark_cases()}
    assert AxialFE(cases["tetrahedron"]).internal_self_stress == 0
    assert AxialFE(cases["redundant_cell"]).internal_self_stress == 1
    assert all(AxialFE(cases[name]).mechanisms == 0 for name in ("truss_healthy", "grid_healthy"))
