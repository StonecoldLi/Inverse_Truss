"""Acceptance tests for the neutral record, locked scope and measured solver audit."""
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neutral_load_combo_schema import (
    BASIS, G, HERE, MECHANISMS, SCHEMA, aggregate_loads, geometry_id, json_payload,
    raw_terms, reject_split_leakage, state_from, validate,
)
import verify_multiload_three_way as solver
from verify_multiload_three_way import DIRECT_ID, MOTHERS, SparseTruss, combo_terms, digest, tier


@pytest.fixture(scope="module")
def metrics():
    return json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))


@pytest.fixture(params=MOTHERS)
def mother(request):
    return json.loads((HERE / f"{request.param}.json").read_text(encoding="utf-8"))


def test_public_vectors_and_matrix_rank(mother):
    validate(mother)
    rows = mother["physics"]["combinations"]
    c = np.asarray([row["coefficients"] for row in rows])
    assert c.shape == (20, 7)
    assert np.linalg.matrix_rank(c) == 7
    assert len(np.unique(c, axis=0)) == 20
    assert [row["id"] for row in mother["physics"]["basis"]] == list(BASIS)
    assert np.all(np.count_nonzero(c[:, 2:6], axis=1) <= 1)
    assert not np.any((c[:, 1] != 0) & (c[:, -1] != 0))
    assert MOTHERS[mother["case_id"]] == len(mother["model"]["members"])


def test_shared_nodes_and_self_weight_once(mother):
    assert aggregate_loads([(25, "UZ", 8.), (25, "UZ", -3.), (25, "UZ", 4.), (25, "UX", 2.)]) == [
        {"node": 25, "dof": "UX", "force_n": 2.}, {"node": 25, "dof": "UZ", "force_n": 9.},
    ]
    direct = next(row for row in mother["physics"]["combinations"] if row["id"] == DIRECT_ID)
    assert direct["coefficients"] == [1., .75, .45, 0., 0., 0., 0.]
    basis = mother["physics"]["basis"]
    assert [case["includes_self_weight"] for case in basis] == [True, False, False, False, False, False, False]
    op = SparseTruss(mother)
    provenance = mother["provenance"]
    deck = (HERE / "_ansys_tmp" / mother["case_id"] / "solve.inp").read_text(encoding="ascii")
    deck_commands = [line.split(",")[0].upper() for line in deck.splitlines()]
    assert "ACEL" not in deck_commands
    assert deck.count("FCUM,ADD") == 1
    assert deck.count("/CLEAR,NOSTART") == 2
    assert deck_commands.count("SOLVE") == 8
    added_dead = op.force([(node, "UZ", -350 * provenance["nominal_parcel_m2"])
                           for node in provenance["upper_loaded_node_ids"]])
    gravity = op.gravity()
    assert_allclose(gravity.reshape(-1, 3).sum(axis=0), [0., 0., -G * provenance["member_mass_kg"]], rtol=1e-14)
    assert_allclose(op.force(raw_terms(basis[0])), gravity + added_dead, rtol=1e-14, atol=1e-12)
    terms = combo_terms(mother, direct)
    combined = aggregate_loads(terms)
    assert len(terms) > len(combined)
    assert_allclose(op.force(terms), op.force(raw_terms({"loads": combined})), rtol=1e-14, atol=1e-12)


def test_schema_roundtrip_and_split_fingerprints(mother):
    restored = json.loads(json_payload(mother))
    assert restored == mother
    validate(restored)
    assert not {"beam188", "elastic_supports", "uniform_temperature"} - set(SCHEMA["properties"]["extensions"]["properties"])
    train = {**restored, "split_role": "train"}
    reject_split_leakage([train, {**train, "case_id": "other_combination"}])
    for key in ("load_basis_id", "mother_geometry_id"):
        with pytest.raises(ValueError, match=key):
            shared = {key: train[key]}
            independent = {"load_basis_id": "a" * 64, "mother_geometry_id": "b" * 64}
            reject_split_leakage([train, {**train, **independent, **shared, "split_role": "test"}])
    reordered_model = deepcopy(mother["model"])
    reordered_model["nodes"].reverse()
    reordered_model["members"].reverse()
    for member in reordered_model["members"]:
        member["endpoints"].reverse()
    assert geometry_id(reordered_model) == mother["mother_geometry_id"]


def test_p1_a1_codec_compatibility():
    # The archive adapter and A1 both have local modules named usrp. Isolate the A1 imports.
    codec_path = HERE.parent / "p1_a1_sensitivity"
    child = (
        "import json, sys; from dataclasses import asdict; "
        "sys.path.insert(0, sys.argv[1]); "
        "from dual_mechanism_codec import MemberLoss, TYPE_CODES, parameter_factors; "
        "rows = [MemberLoss(1, m, .25) for m in sorted(TYPE_CODES)]; "
        "print(json.dumps({'rows':[asdict(x) for x in rows], 'codes': TYPE_CODES, "
        "'factors': [[v.tolist() for v in parameter_factors([1], (row,))] for row in rows]}))"
    )
    result = subprocess.run([sys.executable, "-B", "-c", child, str(codec_path)], cwd=HERE,
                            capture_output=True, check=True)
    aligned = json.loads(result.stdout.splitlines()[-1])
    assert aligned["codes"] == dict(zip(MECHANISMS, (1, 2)))
    record = json.loads((HERE / "gr1_01.json").read_text(encoding="utf-8"))
    nominal = SparseTruss(record)
    for row, (area, modulus) in zip(aligned["rows"], aligned["factors"], strict=True):
        record["state"] = state_from([row])
        restored = json.loads(json_payload(record))
        validate(restored)
        assert restored["state"]["members"] == [row]
        assert restored["state"]["damage_mechanism"] == [row["mechanism"]]
        assert restored["capability_profile"]["damage_mechanism"] == list(MECHANISMS)
        op = SparseTruss(restored)
        assert_allclose(op.ea_over_l[0] / nominal.ea_over_l[0], area[0] * modulus[0])
        assert_allclose(op.mass[0] / nominal.mass[0], area[0])
        assert_array_equal(op.ea_over_l[1:], nominal.ea_over_l[1:])
        assert_array_equal(op.mass[1:], nominal.mass[1:])


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_apdl_rejects_damage_before_creating_job(mechanism, monkeypatch, tmp_path):
    record = json.loads((HERE / "gr1_01.json").read_text(encoding="utf-8"))
    direct = next(row for row in record["physics"]["combinations"] if row["id"] == DIRECT_ID)
    model, _ = solver.full_model(record["case_id"])
    record["state"] = state_from([{"member_id": 85, "mechanism": mechanism, "ratio": .25}])
    validate(record)

    with pytest.raises(ValueError, match="accepts only undamaged records"):
        solver.render(model, record, direct)

    def unexpected_launch(*args, **kwargs):
        pytest.fail("An unsupported record must not launch APDL")

    monkeypatch.setattr(solver.subprocess, "run", unexpected_launch)
    monkeypatch.setattr(solver, "SCRATCH", tmp_path)
    for reuse in (False, True):
        with pytest.raises(ValueError, match="accepts only undamaged records"):
            solver.run_ansys(model, record, direct, tmp_path, reuse=reuse)
    assert not list(tmp_path.iterdir())


def test_threshold_boundaries():
    assert tier(1e-6) == "pass"
    assert tier(math.nextafter(1e-6, 1)) == "warning"
    assert tier(1e-5) == "warning"
    assert tier(math.nextafter(1e-5, 1)) == "blocked"
    assert tier(float("nan")) == "blocked"


@pytest.mark.parametrize("name", MOTHERS)
def test_measured_three_way_gate(metrics, name):
    assert metrics["case_ids"] == list(MOTHERS)
    assert metrics["coefficient_matrix_rank"] == 7
    result = metrics["mothers"][name]
    assert result["basis_force_rank"] == result["free_dof_basis_force_rank"] == 7
    neutral_path = HERE / result["neutral_json"]
    assert digest(neutral_path) == result["neutral_json_sha256"]
    record = json.loads(neutral_path.read_text(encoding="utf-8"))
    combo = next(row for row in record["physics"]["combinations"] if row["id"] == DIRECT_ID)
    model, _ = solver.full_model(name)
    archived = HERE / "_ansys_tmp" / name
    assert solver.render(model, record, combo) == (archived / "solve.inp").read_text(encoding="ascii")
    for filename, expected in result["timing"]["apdl"]["scratch_file_sha256"].items():
        assert digest(archived / filename) == expected
    assert result["json_roundtrip"]["record_equal"]
    assert max(value for key, value in result["json_roundtrip"].items() if key != "record_equal") <= 1e-14
    assert result["timing"]["apdl"]["solver_messages"] == {"warning": 0, "error": 0}
    assert len(result["basis"]) == 7 and len(result["combinations"]) == 20
    direct = result["combinations"][DIRECT_ID]["shared_direct"]
    assert direct["shared_node_dof_count"] > 0
    pairs = [*result["basis"].values(), *result["combinations"].values(), direct]
    for entry in pairs:
        for key in ("displacement", "axial", "reaction", "near_zero_axial"):
            assert entry["python_vs_apdl"][key]["tier"] == "pass"
        for checks in entry["equilibrium"].values():
            assert checks["force"]["meets_balance_1e_10"]
            assert checks["moment"]["meets_balance_1e_10"]
    for combination in result["combinations"].values():
        for key in ("displacement", "axial", "reaction"):
            assert combination["python_fresh_vs_superposition"][key]["relative_l2"] <= 1e-12
        for key in ("force", "moment"):
            assert combination["python_fresh_equilibrium"][key]["meets_balance_1e_10"]
    for key in ("displacement", "axial", "reaction", "near_zero_axial"):
        assert direct["apdl_fresh_vs_superposition"][key]["tier"] == "pass"


def test_scale_invariance_and_anchor_diagnostics(metrics):
    probe = metrics["baseline_free_scale_probe"]
    for row in probe["invariance"].values():
        assert row["u_relative_l2"] <= 1e-14
        assert row["kinematic_strain_relative_l2"] <= 1e-14
    scenarios = probe["scenarios"]
    no_anchor = scenarios["unanchored_displacement_and_strain"]
    assert no_anchor["likelihood_fisher_min_eigenvalue"] == no_anchor["profiled_likelihood_scale_information"] == 0
    assert no_anchor["likelihood_rank"] == 6
    assert no_anchor["posterior_to_informative_prior_width_ratio"] == pytest.approx(1)
    for key, row in scenarios.items():
        assert row["prior_only_fraction_width_removed_vs_broad"] == pytest.approx(.5)
        assert row["scale_jacobian_central_difference_relative_l2"] <= 1e-6
        if key != "unanchored_displacement_and_strain":
            assert row["likelihood_rank"] == 7
            assert row["likelihood_fisher_min_eigenvalue"] > 0
            assert row["profiled_likelihood_scale_information"] > 0
            assert 0 < row["posterior_to_informative_prior_width_ratio"] < 1
    assert probe["self_weight_unabsorbed_free_force_fraction"] > 0
    assert probe["self_weight_unabsorbed_whitened_observation_fraction"] > 0
