import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from dual_mechanism_codec import (
    ARCHIVED, AREA, CONTROLLED, MODULUS, NEUTRAL_VERSION, PYTHON_MODAL, RAW, USRP,
    convert_neutral, decode_record, modulus_replay_tables, parameter_factors,
)
from forward_builder import record_response
from truss_fe import TrussFE
from truss_inverse2.dataset import FeatureConfig
from truss_inverse2.io import read_case_info
from usrp_inverse_dataset import UsrpV2Dataset
from verify_dual_mechanism_and_leakage import (
    INVERSE_CHECKPOINT, LEAKAGE_SEED, binary_metrics, gather_leakage_cases, mask_response, near_repeat_fixture,
    run_mechanisms, within_case_metrics,
)
from verify_sensitivity_clean import (
    DELTAS, FORWARD_CHECKPOINT, SMOOTH_TAU, displacement_target, feature_audit, graph, graph_parts,
    history_case, interior_probe, load_checkpoint, predict_families, read_record,
)


@pytest.fixture(scope="module")
def original_pair():
    current = read_record(10680)
    healthy = read_record(current["observations"]["healthy_reference"]["case_id"])
    return healthy, current


@pytest.mark.parametrize("step", DELTAS)
def test_single_member_changes_only_its_two_directed_edges(original_pair, step):
    healthy, _ = original_pair
    static = graph_parts(healthy)
    d = torch.zeros(static["n_members"])
    before = graph(static, d)
    d[4] = step
    after = graph(static, d)
    changed_edges = torch.nonzero((after.edge_attr != before.edge_attr).any(dim=1)).reshape(-1)
    assert changed_edges.tolist() == [4, 4 + static["n_members"]]
    assert torch.equal(after.edge_index, before.edge_index)
    assert torch.equal(after.edge_attr[:, :3], before.edge_attr[:, :3])
    assert torch.equal(after.member_attr[:, :3], before.member_attr[:, :3])
    assert torch.nonzero((after.member_attr != before.member_attr).any(dim=1)).reshape(-1).tolist() == [4]
    assert torch.equal(after.x[:, :6], before.x[:, :6])
    assert torch.nonzero((after.x != before.x).any(dim=1)).reshape(-1).tolist() == sorted(static["pairs"][4])
    assert float(after.global_features[0, 6]) == 1


@pytest.mark.parametrize("configuration", ["healthy", "single", "two_members"])
def test_features_match_independent_forward_builder_and_accept_zeros(original_pair, configuration):
    healthy, _ = original_pair
    static = graph_parts(healthy)
    damage = np.zeros(static["n_members"])
    if configuration in ("single", "two_members"):
        damage[4] = 0.05
    if configuration == "two_members":
        damage[12] = 0.10
    audit = feature_audit(healthy, static, damage)
    assert max(field["max_abs"] for field in audit.values()) <= 1e-6
    assert audit["x"]["reference_zeros"] > 0
    assert audit["edge_attr"]["reference_zeros"] > 0
    if configuration == "healthy":
        assert audit["global_features"]["reference_zeros"] == 10


def test_smooth_count_rebuilds_global_moments(original_pair):
    healthy, _ = original_pair
    static = graph_parts(healthy)
    d = np.zeros(static["n_members"])
    d[[4, 12]] = [0.01, 0.03]
    g = graph(static, torch.as_tensor(d), smooth_count=True)
    step = graph(static, torch.as_tensor(d))
    for name in ("x", "edge_attr", "member_attr", "sensor_mask", "free_dof"):
        assert torch.equal(g[name], step[name])
    count = float(sum(1 - np.exp(-x / SMOOTH_TAU) for x in d))
    expected = np.r_[static["descriptor"], d.mean(), d.max(), count,
                     (d @ static["member_feats"]) / max(count, 1)]
    np.testing.assert_allclose(g.global_features[0].numpy(), expected, rtol=0, atol=1e-12)


def test_real_10680_target_below_displacement_floor(original_pair):
    healthy, damaged = original_pair
    _, gate = displacement_target(record_response(healthy)["u"], record_response(damaged)["u"])
    assert not gate["eligible"]
    assert gate["absolute_max_m"] == pytest.approx(2.0328790734e-20)
    assert gate["absolute_l2_m"] <= 1e-12 and gate["relative_l2"] <= 1e-8
    _, isolated_relative_floor = displacement_target(np.array([1e5]), np.array([1e5 + 1e-5]))
    _, isolated_absolute_floor = displacement_target(np.array([1e-12]), np.array([1.5e-12]))
    assert not isolated_relative_floor["eligible"]
    assert not isolated_absolute_floor["eligible"]


def test_frequency_top5_uses_signed_delta_in_the_historical_ranking(original_pair):
    healthy, damaged = original_pair
    static = graph_parts(healthy)
    members = healthy["topology"]["members"]
    nodes = healthy["topology"]["nodes"]
    legacy_elements = np.asarray([
        [m["id"], *m["endpoints"], m["length"], m["nominal_area"], m["nominal_modulus"]]
        for m in members
    ])
    legacy = TrussFE(np.asarray([[n["x"], n["z"]] for n in nodes]), legacy_elements,
                     [n["id"] for n in nodes])
    n_members = len(members)
    step = 0.05
    observed = np.log(record_response(damaged)["freq"] / record_response(healthy)["freq"])
    assert observed[0] > 0

    def rank(signatures):
        vectors = [delta for delta in signatures]
        valid = [i for i, delta in enumerate(vectors) if np.linalg.norm(delta) > 1e-12]
        top = sorted(valid, key=lambda i: -(vectors[i] @ observed) / np.linalg.norm(vectors[i]))[:5]
        return [members[i]["id"] for i in top]

    healthy_fe_hz = legacy.solve_modal(static["bc"])["freq_hz"]
    fe_changes = []
    for i in range(n_members):
        elements = legacy_elements.copy()
        elements[i, 4] *= 1 - step
        after_hz = TrussFE(legacy.coords, elements, legacy.node_ids).solve_modal(static["bc"])["freq_hz"]
        fe_changes.append(np.log(after_hz / healthy_fe_hz))
    fe_changes = np.array(fe_changes)
    assert fe_changes[-1, 0] > 0
    model, _ = load_checkpoint(FORWARD_CHECKPOINT, torch.device("cpu"))
    model.eval().double()
    actual = history_case(model, damaged["case_id"])
    np.testing.assert_allclose(actual["target_log_frequency_delta"], observed, atol=1e-14, rtol=0)
    assert set(rank(fe_changes)) != set(rank(-fe_changes))
    for smooth, head in ((False, "frequency_head_step"), (True, "frequency_head_smooth")):
        ranking = actual["steps"][str(step)][head]["top5"]
        assert ranking["fe_member_ids"] == rank(fe_changes)
        grid = np.vstack((np.zeros(n_members), step * np.eye(n_members)))
        _, neural_logf = predict_families(model, static, grid, smooth)
        nn_changes = neural_logf[1:] - neural_logf[0]
        assert set(rank(nn_changes)) != set(rank(-nn_changes))
        assert ranking["nn_member_ids"] == rank(nn_changes)
        assert ranking["agreement"] == len(set(rank(fe_changes)) & set(rank(nn_changes))) / 5


def test_interior_autograd_and_original_count_jump():
    model, _ = load_checkpoint(FORWARD_CHECKPOINT, torch.device("cpu"))
    model.eval().requires_grad_(False)
    records = interior_probe(model)["records"]
    assert len(records) == 3
    assert records[-1]["member_id"] == 37
    assert records[-1]["fe_0_05_displacement_delta_l2_m"] < 1e-12
    for row in records:
        variants = row["count_variants"]
        for variant in variants.values():
            for metrics in variant["interior_0_10_central"]["1e-05"].values():
                assert metrics["relative_l2"] <= 1e-6
        for step in map(str, DELTAS):
            raw = variants["step"]["healthy_one_sided_vs_autograd_at_zero"][step]
            smooth = variants["smooth"]["healthy_one_sided_vs_autograd_at_zero"][step]
            np.testing.assert_array_equal(raw["displacement_head"]["fd"], smooth["displacement_head"]["fd"])
        smallest = str(DELTAS[0])
        assert (variants["step"]["healthy_one_sided_vs_autograd_at_zero"][smallest]["frequency_head"]["fd_l2"]
                > variants["smooth"]["healthy_one_sided_vs_autograd_at_zero"][smallest]["frequency_head"]["fd_l2"])


def test_real_converter_roundtrip_and_reproduce_axial_modulus_mistag():
    case = read_case_info(RAW / "case_010680")
    source = read_record(case.case_id)
    hid = source["observations"]["healthy_reference"]["case_id"]
    area, old_area = convert_neutral(case, hid, source["split_role"])
    modulus, old_modulus = convert_neutral(case, hid, source["split_role"], modulus_replay_tables(case, area))
    assert (old_area["roundtrip_errors"], old_modulus["roundtrip_errors"]) == (0, 0)
    assert old_area["legacy_state_matches_archived"]
    assert not old_area["legacy_mistags"]
    a, = decode_record(area)
    e, = decode_record(modulus)
    assert (a.member_id, a.mechanism, a.ratio) == (37, AREA, 0.15)
    assert (e.member_id, e.mechanism, e.ratio) == (37, MODULUS, 0.15)
    assert old_modulus["legacy_mistags"] == [
        {"member_id": 37, "raw_type": 2, "raw_mechanism": MODULUS, "legacy_parameter": "area"},
    ]
    ids = [m["id"] for m in area["topology"]["members"]]
    af, ef = parameter_factors(ids, (a,))
    mf, yf = parameter_factors(ids, (e,))
    np.testing.assert_array_equal(af * ef, mf * yf)
    assert af[-1] == 0.85 and mf[-1] == 1.0


def test_entire_serialized_record_has_consistent_mechanism_and_solver_provenance():
    case = read_case_info(RAW / "case_003051")
    source = read_record(case.case_id)
    hid = source["observations"]["healthy_reference"]["case_id"]
    archive, _ = convert_neutral(case, hid, source["split_role"])
    replay, _ = convert_neutral(case, hid, source["split_role"], modulus_replay_tables(case, archive))
    archive, replay = json.loads(json.dumps([archive, replay], allow_nan=False))
    assert archive["schema_version"] == replay["schema_version"] == NEUTRAL_VERSION
    assert archive["state"]["damage_mechanism"] == [AREA]
    assert archive["capability_profile"]["damage_mechanism"] == [AREA, MODULUS]
    assert archive["metadata"]["record_origin"] == ARCHIVED
    assert replay["state"]["damage_mechanism"] == replay["capability_profile"]["damage_mechanism"] == [MODULUS]
    assert replay["metadata"]["record_origin"] == CONTROLLED
    assert replay["capability_profile"]["quality_level"] == "probe_only"
    assert replay["split_role"] == "unassigned" and replay["split_roles"] == {}
    assert replay["metadata"]["archived_case"]["file_hashes"] == source["metadata"]["original_file_hashes"]
    assert "source_solver" not in replay["metadata"] and "original_file_hashes" not in replay["metadata"]
    archived_freq = archive["observations"]["natural_frequencies"]
    replay_freq = replay["observations"]["natural_frequencies"]
    assert archived_freq["provenance"]["solver"] == source["metadata"]["source_solver"]
    assert replay_freq["provenance"] == {"kind": "recomputed", "solver": PYTHON_MODAL, "archived_case_id": 3051}
    assert replay_freq["values"] != archived_freq["values"]
    assert replay["observations"]["static_displacements"]["provenance"]["kind"] == "archived_equal_ea_static"
    assert archive["observations"]["static_displacements"]["entries"] == replay["observations"]["static_displacements"]["entries"]
    assert len(decode_record(replay)) == 2
    replay["capability_profile"]["damage_mechanism"] = ["section_reduction"]
    with pytest.raises(ValueError, match="mechanism capability"):
        decode_record(replay)
    replay["capability_profile"]["damage_mechanism"] = [MODULUS]
    replay_freq["provenance"]["solver"] = source["metadata"]["source_solver"]
    with pytest.raises(ValueError, match="observation provenance"):
        decode_record(replay)


def test_equal_ea_modal_monotonicity_and_simple_derivatives():
    ids = [1778, 10680, 3051, 7269, 11417]
    index = {cid: read_case_info(RAW / f"case_{cid:06d}") for cid in ids}
    audit = run_mechanisms(index, {cid: read_record(cid)["split_role"] for cid in ids}, [])
    assert audit["roundtrip_errors"] == 0
    assert audit["legacy_mistags"] == 6
    for row in audit["physical_checks"]:
        assert row["static_relative_l2"] <= 1e-12
        assert row["modulus_positive_frequency_steps"] == 0
        for kind in row["modal_derivatives"]:
            single_modes = kind["single_modes"]
            assert any(mode["relative_error_fd"] is not None for mode in single_modes)
            for mode in single_modes:
                if mode["relative_error_fd"] is None:
                    assert mode["absolute_error"] <= mode["effective_zero_absolute_floor"]
                else:
                    assert mode["relative_error_fd"] <= 1e-6
                    assert mode["relative_error_autograd"] <= 1e-6
                if kind["mechanism"] == MODULUS:
                    assert mode["mass_term"] == 0
            if kind["mechanism"] == AREA:
                assert any(mode["mass_term"] > 0 for mode in single_modes)


def test_near_repeat_is_compared_as_a_subspace():
    cluster, = near_repeat_fixture()["clusters"]
    assert len(cluster["modes_one_based"]) == 2
    assert max(cluster["plus_vs_minus_angles_rad"]) < 1e-3
    assert max(cluster["plus_vs_minus_angles_rad"]) > 0


def test_logistic_metrics_handle_ties_and_permutation_preserves_case_counts():
    labels = np.array([1, 0, 0, 1])
    assert binary_metrics(labels, np.zeros(4)) == {"ap": 0.5, "auroc": 0.5, "positives": 2, "edges": 4}
    assert binary_metrics(labels, labels)["auroc"] == 1.0
    ids = [10680, 10681, 10682]
    records = {cid: read_case_info(RAW / f"case_{cid:06d}") for cid in ids}
    _, _, y, shuffled, case_ids, _ = gather_leakage_cases(ids, records, np.random.default_rng(LEAKAGE_SEED))
    for cid in ids:
        assert y[case_ids == cid].sum() == shuffled[case_ids == cid].sum() == records[cid].n_damage
    assert (y != shuffled).any()


def test_graph_size_can_raise_pooled_auc_without_ranking_any_within_case_edges():
    ids = np.array([1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    labels = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    scores = 1 / np.array([2, 2, 4, 4, 4, 4, 4, 4, 4, 4])
    assert binary_metrics(labels, scores)["auroc"] > 0.5
    within = within_case_metrics(ids, labels, scores)
    assert within == {"n_cases": 2, "ap": 0.375, "auroc": 0.5}


def test_frozen_mask_removes_all_responses_and_preserves_observation_flags():
    _, checkpoint = load_checkpoint(INVERSE_CHECKPOINT, torch.device("cpu"))
    cfg = FeatureConfig.from_dict(checkpoint["config"]["features"])
    dataset = UsrpV2Dataset(USRP, [3051], cfg)
    unmasked = Batch.from_data_list([dataset[0]])
    masked = mask_response(unmasked)
    assert torch.count_nonzero(unmasked.x[:, 6:12]) > 0
    assert torch.count_nonzero(unmasked.global_features[:, 4:]) > 0
    assert torch.count_nonzero(masked.x[:, 6:12]) == 0
    assert torch.count_nonzero(masked.edge_attr[:, 3:5]) == 0
    assert torch.count_nonzero(masked.member_attr[:, 3:5]) == 0
    assert torch.count_nonzero(masked.global_features[:, 4:]) == 0
    assert torch.equal(masked.x[:, :6], unmasked.x[:, :6])
    assert torch.equal(masked.x[:, 12], unmasked.x[:, 12])
    assert torch.equal(masked.edge_attr[:, [0, 1, 2, 5]], unmasked.edge_attr[:, [0, 1, 2, 5]])
    assert torch.equal(masked.sensor_mask, unmasked.sensor_mask)
import json

