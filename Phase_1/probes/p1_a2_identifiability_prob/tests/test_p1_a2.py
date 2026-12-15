"""Contract and numerical regression tests for the isolated P1-A2 probe."""
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from axial_fe import MECHANISMS, derivative_check, planar
from fair_rebenchmark_2d import (CHECKPOINTS, add_frequency, candidates, direct_scores, displacement_graph,
                                 observe_displacement, read_channel, solve_fe,
                                 solve_surrogate_displacement, surrogate_signatures)
from freeze_clean_splits_2d import FRAMEWORK, FROZEN, RECORDS, freeze, read, record
from forward_builder import static_parts
from mixture_posterior_completeness_probe import (
    CURVE_KNOTS, DAMAGE_THRESHOLD, Mixture, ResponseCurve, evaluate_draw, mechanism_review_fixture,
    near_collision, online_decision, sensor_order, verify_pilot_archive,
)
from screen_observability import (archive_logf, archive_u, history_recheck, make_whitening,
                                  response_2d, spatial_inputs)
from scipy.special import ndtr
from truss_inverse2.dataset import FeatureConfig
from truss_inverse2.training import load_checkpoint
from usrp_inverse_dataset import UsrpV2Dataset

torch.set_num_threads(1)


def test_frozen_split_replay():
    locked = read(FROZEN)
    assert json.loads(json.dumps(freeze())) == locked
    assert len(locked["health_calibration"]) == len(locked["evaluation"]) == 24
    assert set(locked["evaluation_damage_count_histogram"]) == {"0", "1", "2", "3"}
    for audit in locked["audit"].values():
        assert all(value == 0 for field, value in audit.items() if field.endswith("_overlap"))


def test_only_displacement_from_ingest_to_warm_start_and_optimizer(monkeypatch):
    class NoFrequency(dict):
        def __getitem__(self, key):
            if key in {"natural_frequencies", "state", "metadata"}:
                raise AssertionError(f"unexpected access: {key}")
            return super().__getitem__(key)

    def prohibited(*args, **kwargs):
        raise AssertionError("frequency calculation entered by a displacement-only arm")

    group = read(FROZEN)["evaluation"][0]
    h = group["healthy_id"]
    c = next(cid for cid in group["case_ids"] if cid != h)
    healthy, current = (NoFrequency(record(cid)) for cid in (h, c))
    for rec in healthy, current:
        rec["observations"] = NoFrequency(rec["observations"])
    fe, static = planar(healthy), static_parts(healthy)
    monkeypatch.setattr(fe, "modes", prohibited)
    weight = make_whitening(fe, 1, False)
    u, h, raw, frequencies = read_channel(current, healthy, fe, c, weight.sigma)
    assert frequencies is None
    assert np.array_equal(u, observe_displacement(current, healthy, fe, weight.sigma, c)[0])
    target = weight.apply(raw)
    model_paths = {key: FRAMEWORK / "runs" / CHECKPOINTS[key] / "best.pt"
                   for key in ("usrp_gnn_disponly", "forward_gnn_fw20")}
    inverse, ckpt = load_checkpoint(model_paths["usrp_gnn_disponly"], "cpu")
    graph = displacement_graph(static, u, h)
    assert graph.global_features.shape[1] == 4
    scores, _ = direct_scores(inverse.eval(), ckpt, graph)
    assert np.isfinite(scores).all()
    model, _ = load_checkpoint(model_paths["forward_gnn_fw20"], "cpu")
    monkeypatch.setattr(model.frequency_head, "forward", prohibited)
    model.eval().requires_grad_(False)
    basis, j = response_2d(fe, fe.zero, jacobian=True)
    for jac in (weight.apply(j), surrogate_signatures(model, static, fe.free, weight)):
        for k in 3, 5:
            chosen, seed = candidates(jac, target, k)
            assert len(set(chosen)) == k
            assert np.isfinite(solve_fe(fe, basis, weight, target, chosen, seed)[0]).all()
            assert np.isfinite(solve_surrogate_displacement(model, static, fe.free, weight,
                                                           target, chosen, seed)[0]).all()


def test_online_rejection_has_only_observables_and_thresholds():
    assert list(inspect.signature(online_decision).parameters) == [
        "log_alarm_odds", "max_member_probability", "alarm_threshold", "location_threshold"]
    assert online_decision(9, .8, 3, .2) == (True, False)
    assert online_decision(9, .1, 3, .2) == (True, True)
    assert online_decision(2, .8, 3, .2) == (False, True)
    assert online_decision(3, .8, 3, .2) == (False, True)


@pytest.mark.parametrize("name", ("usrp_gnn_disponly", "usrp_gnn", "paired_joint_probe30"))
def test_direct_observation_features_match_frozen_training_pipeline(name):
    _, checkpoint = load_checkpoint(FRAMEWORK / "runs" / CHECKPOINTS[name] / "best.pt", "cpu")
    config = FeatureConfig(**checkpoint["config"]["features"])
    groups = read(FROZEN)["evaluation"]
    specimens = {row["group"][0]: row for row in groups}
    for group in specimens.values():
        h = group["healthy_id"]
        cid = next(c for c in group["case_ids"] if c != h)
        ref, obs = record(h), record(cid)
        reference = UsrpV2Dataset(RECORDS, [cid], config, baseline="paired")[0]
        rebuilt = displacement_graph(static_parts(ref), archive_u(obs), archive_u(ref))
        if config.include_frequencies:
            add_frequency(rebuilt, archive_logf(obs), archive_logf(ref), ref)
        for key in ("x", "edge_attr", "member_attr", "global_features"):
            torch.testing.assert_close(rebuilt[key], reference[key], rtol=0, atol=1e-6)


@pytest.fixture(scope="module", params=("gr1_01", "airport_roof"))
def specimen(request):
    return next(row for row in spatial_inputs() if row[0] == request.param)


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_spatial_static_and_single_mode_derivatives(specimen, mechanism):
    _, _, fe, _, _ = specimen
    result = derivative_check(fe, mechanism)
    assert result["minimum_neighbor_mode_relative_gap"] > 1e-6
    assert result["static_relative_error"] <= 1e-6
    assert max(result["modal_relative_errors"]) <= 1e-6


def test_exact_spatial_operators_reproduce_pilot_archive(specimen):
    name, group, fe, _, _ = specimen
    for check in verify_pilot_archive(name, group, fe):
        assert max(check["u_relative_l2_by_load"]) <= 1e-6
        assert check["frequency_max_relative"] <= 1e-6


def test_10680_and_near_collision():
    historical = history_recheck([10680])["10680"]
    assert historical["original_static"]["offline_tier"] == "unobservable_reject"
    assert historical["plus_modes"]["T_det"] > 3
    _, _, fe, regions, _ = next(spatial_inputs())
    pair = near_collision(fe, regions)
    assert min(pair["mixture_weights_H0_member1_member2"][1:]) > .1
    assert pair["maximum_weight_error"] <= .05
    assert pair["exact_fe_pair_max_difference_m"] / pair["sigma_m"] <= 1e-8


def test_response_curve_integrates_both_sides_of_threshold():
    # For a linear whitened response the likelihood in d is a truncated Gaussian.
    slope, y = 100., 4.4
    posterior = ResponseCurve(CURVE_KNOTS, (slope * CURVE_KNOTS)[:, None]).integrate(np.array([y]))
    cdf_zero, cdf_cut, cdf_upper = ndtr(np.array([0., DAMAGE_THRESHOLD, .8]) * slope - y)
    expected = (cdf_upper - cdf_cut) / (cdf_upper - cdf_zero)
    actual = np.exp(posterior.above_threshold.log_evidence - posterior.log_evidence)
    assert np.isclose(actual, expected, atol=1e-6, rtol=0)


def test_gr1_01_subthreshold_review_case():
    _, _, fe, regions, readouts = next(spatial_inputs())
    layout = readouts.layout(sensor_order(fe)[:12], (0, 1, 2), 3, "joint", .01)
    mixture = Mixture(layout, regions)
    threshold = {"alarm_log_odds": 0., "location_probability": 0.}
    idx = fe.member_ids.index(59)
    lower, boundary, higher = (evaluate_draw(mixture, "review", idx, d, MECHANISMS[0], None, threshold)
                               for d in (.04, .05, .06))
    assert not lower["alarm"] and lower["reject"]
    assert not lower["truth_exceeds_threshold"] and not boundary["truth_exceeds_threshold"]
    assert higher["truth_exceeds_threshold"]
    assert lower["p_subthreshold_nonzero_loss"] > .8
    assert lower["p_exceeds_threshold"] < .2
    assert lower["p_exceeds_threshold"] < boundary["p_exceeds_threshold"] < higher["p_exceeds_threshold"]
    for result in (lower, boundary, higher):
        assert np.isclose(result["p_healthy"] + result["p_subthreshold_nonzero_loss"]
                          + result["p_exceeds_threshold"], 1.)
        assert np.isclose(sum(m["probability_exceeds_threshold"] for m in result["members"].values()),
                          result["p_exceeds_threshold"])
        assert np.isclose(result["brier_structure"],
                          (result["p_exceeds_threshold"] - result["truth_exceeds_threshold"]) ** 2)


def test_airport_roof_competes_across_damage_mechanisms():
    _, _, fe, regions, readouts = next(row for row in spatial_inputs() if row[0] == "airport_roof")
    fixture = mechanism_review_fixture(fe, regions, readouts)
    assert fixture["same_mechanism"]["offline_tier"] == "observable"
    assert fixture["unknown_mechanism"]["offline_tier"] == "weakly_identifiable"
    assert fixture["nearest_by_competitor_mechanism"][MECHANISMS[0]]["member_id"] == 52
    assert np.isclose(fixture["same_mechanism"]["delta_sep_member"], 3.034874, atol=1e-5, rtol=0)
    assert np.isclose(fixture["unknown_mechanism"]["delta_sep_member"], 2.954768, atol=1e-5, rtol=0)
