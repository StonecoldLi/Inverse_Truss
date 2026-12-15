"""P1-A3b checks against the locked v2 sample data."""
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from parse_mst_sample import (  # noqa: E402
    INPUT, SELECTED, a3a, build_model, input_snapshot, read_combinations, read_gravity,
    read_grd, read_sample, read_text_results, round_trip, si, validate_record,
)
from reconcile_mst_three_way import (  # noqa: E402
    apdl_model_metadata, balance, combo_loads, compare, free_reaction_gate,
    numerical_pass, pair_results, python_run, read_apdl_table,
)


@pytest.fixture(scope="module", params=SELECTED)
def sample(request):
    return read_sample(INPUT / request.param)


def test_read_only_v2_hashes():
    inv = json.loads((HERE / "input_inventory.json").read_text(encoding="utf-8"))
    before = {name: data["sha256"] for name, data in inv["files"].items()}
    assert len(before) >= 30
    assert input_snapshot() == before


def test_paired_c3_commands_are_preserved_byte_for_byte(sample):
    info = json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))
    scratch = HERE / info["apdl_run"] / sample.folder.name / "combo"
    for name in ("model.dat", "case03.inp"):
        assert sha256((scratch / name).read_bytes()).digest() == sha256((sample.folder / name).read_bytes()).digest()


def test_neutral_json_exact_roundtrip(sample):
    text = round_trip(sample.record)
    decoded = json.loads(text)
    assert decoded == sample.record
    assert round_trip(decoded) == text
    assert (HERE / "neutral" / (sample.folder.name + ".json")).read_text(encoding="utf-8") == text
    assert sample.record["model"]["node_dofs"] == ["UX", "UY", "UZ"]
    assert len(decoded["physics"]["basis"]) == len(decoded["physics"]["combinations"]) == 4


def test_unit_conversions():
    assert si(12, "m") == 12
    assert si(1, "mm") == 0.001
    assert si(2, "kN") == 2000
    assert si(206000, "MPa") == 206e9
    assert si(7.85e-6, "kg/mm3") == pytest.approx(7850, rel=0, abs=1e-11)
    assert si(2, "kN/mm") == 2e6
    assert si(1000, "mm2") == 0.001


def test_shared_node_terms_and_moment_are_conserved(sample):
    data = sample.record
    c3 = next(c for c in data["physics"]["combinations"] if c["id"] == "C3")
    xy = {row["id"]: np.array(row["xyz_m"]) for row in data["model"]["nodes"]}
    raw = defaultdict(list)
    all_forces = []
    moments = []
    for basic, coefficient in zip(data["physics"]["basis"], c3["coefficients"]):
        for n, dof, value in a3a.raw_terms(basic, coefficient):
            raw[n, dof].append(value)
            vec = np.zeros(3)
            vec[a3a.DOFS.index(dof)] = value
            all_forces.append(vec)
            moments.append(np.cross(xy[n], vec))
    shared = combo_loads(data, c3)
    assert sum(len(v) > 1 for v in raw.values()) > 0
    assert {(row["node"], row["dof"]): row["force_n"] for row in shared} == {
        key: fsum(values) for key, values in raw.items() if fsum(values)
    }
    force_by_node = defaultdict(lambda: np.zeros(3))
    for row in shared:
        force_by_node[row["node"]][a3a.DOFS.index(row["dof"])] = row["force_n"]
    np.testing.assert_allclose(np.sum(all_forces, axis=0), np.sum(list(force_by_node.values()), axis=0),
                               atol=1e-10)
    np.testing.assert_allclose(np.sum(moments, axis=0),
                               np.sum([np.cross(xy[n], f) for n, f in force_by_node.items()], axis=0),
                               atol=1e-9)


def test_selfweight_once_and_apdl_geometry_matches(sample):
    record = sample.record
    assert c3_sw_and_dead(record) == (1.0, 1.0)
    assert [x["includes_self_weight"] for x in record["physics"]["basis"]] == [True, False, False, False]
    op, f, combinations, _, _ = python_run(sample)
    assert np.linalg.norm(f[:, 0]) > 0
    assert np.sum(f[:, 0].reshape(-1, 3), axis=0)[2] == pytest.approx(
        -op.mass.sum()*record["static_self_weight"]["effective_acceleration_m_s2"], abs=1e-9
    )
    _, _, force_error, coords = apdl_model_metadata(sample, op, f, combinations)
    assert force_error <= 0.02
    assert coords <= 5.01e-5


def c3_sw_and_dead(record):
    return tuple(next(row["coefficients"] for row in record["physics"]["combinations"]
                      if row["id"] == "C3")[:2])


def test_validator_rejects_unaggregated_load_and_split_selfweight(sample):
    bad = deepcopy(sample.record)
    bad["physics"]["basis"][0]["loads"].append(deepcopy(bad["physics"]["basis"][0]["loads"][0]))
    with pytest.raises(ValueError, match="unaggregated"):
        validate_record(bad)
    bad = deepcopy(sample.record)
    bad["physics"]["basis"][1]["includes_self_weight"] = True
    with pytest.raises(ValueError, match="exactly once"):
        validate_record(bad)


def test_mislabelled_combination_is_rejected(sample):
    wrong = dict(sample.combination_titles)
    wrong["C3"] = wrong["C2"]
    with pytest.raises(ValueError, match="Mismatched native case"):
        read_combinations(INPUT / "load_combinations.txt", wrong)


def test_gate_and_near_zero_axis_have_distinct_tolerance():
    ref = np.array([0.0, 0.002, 100.0])
    x = np.array([0.051, 0.012, 101.0])
    result, _ = compare(x, ref, "n")
    assert result["violations"] == 1
    assert result["near_zero_axis"]["count"] == 2
    assert result["near_zero_axis"]["max_abs_kN"] == pytest.approx(0.051)
    assert result["relative_max_excluding_zero_and_near_zero"] == pytest.approx(0.01)


def test_reject_shape_mismatch_and_non_finite():
    for actual, ref in (([1, 2], [1]), ([0, float("nan")], [1, 1]), ([], [])):
        with pytest.raises(ValueError, match="response coverage"):
            compare(actual, ref, "u")


def test_no_silent_missing_or_reordered_apdl_ids(tmp_path):
    path = tmp_path / "ids.csv"
    for text in ("2,0\n1,0\n", "1,0\n1,0\n", "1,0\n2,nan\n", "1,0\n"):
        path.write_text(text, encoding="ascii")
        with pytest.raises(ValueError, match="APDL IDs"):
            read_apdl_table(path, [1, 2], 1)


def test_support_metrics_count_only_constrained_components(sample):
    op, _, _, out, _ = python_run(sample)
    a = {k: v[..., 0].copy() for k, v in out.items()}
    b = {k: v.copy() for k, v in a.items()}
    b["r"].ravel()[op.free] = 1e8
    stats, _ = pair_results(a, b, op.fixed)["r"]
    assert stats["count"] == 7 and stats["max_abs"] == 0


def test_six_combinations_and_three_decimal_native_results(tmp_path):
    """Synthetic text-format regression, independent of the four-case v2 assets."""
    basic = [("/RESSELFWEIGHT/", []), ("/RESDEADLOAD/", []),
             ("/RESLIVELOAD/", ["1"]), ("/RESWINDLOAD/", ["1"])]
    combos = [("/RESLOADCASE/", [str(i), f"({i}) 1.00静 + 1.00活1"]) for i in range(1, 7)]
    entries = ["//(N)/", "70 -0.924", "//(U)/", "10 0.123 -0.040 0.010"]
    values, precision, titles = read_text_results(
        [(key, prefix + entries) for key, prefix in basic + combos], [10], [70]
    )
    assert list(titles) == [f"C{i}" for i in range(1, 7)]
    assert values["C6"]["n"].tolist() == [-0.924]
    assert precision["C6"]["n"].tolist() == [0.001]
    np.testing.assert_equal(precision["C4"]["u"], [[0.001, 0.001, 0.001]])
    path = tmp_path / "load_combinations.txt"
    rows = [f"({i}) [1.00][静] + [1.00][活1]" for i in range(1, 7)]
    path.write_text("\n".join(["INFORMATION OF LOAD COMBINATIONS v1", *rows, "End"]),
                    encoding="gbk")
    records = read_combinations(path, titles)
    assert records[-1] == {"id":"C6", "coefficients":[1.0,1.0,1.0,0.0]}


def test_skipped_ids_preserve_support_and_flip_z(tmp_path):
    shared = {"/NODECORD2/": ["40 1.00000 0.00000 2.00000 1 0", "10 0.00000 0.00000 0.00000 1 0"],
              "/MAST_ELEMS_6/": ["70 0 40 10 1 1"],
              "/SUPPORT INFORMATION/": ["40 0 1 0 0 0 0", "10 1 1 1 0 0 0"]}
    src = {**shared, "/SECTION PROPERTIES/": ["1 1 114 4"]}
    nat = {**shared, "/NODEMASS/": [],
           "/AREAINFO1/": ["1 1 0 1382.30 0 0 0 206000 79000 .30 0.00000785"]}
    model, native_nodes, native_members, _ = build_model(tmp_path, src, nat)
    assert native_nodes == [40, 10] and native_members == [70]
    assert [n["id"] for n in model["nodes"]] == [10, 40]
    assert model["nodes"][1]["xyz_m"] == [1, 0, -2]
    assert model["restraints"][-1] == {"node":40, "dof":"UY"}


def test_grd_unknown_basic_tag_is_rejected(tmp_path):
    import struct
    contents = bytearray((INPUT / "02_l_saddle/model.grd").read_bytes())
    start = contents.index(b"/COM_ANALYSIS_RESULT01/") + 132
    struct.pack_into("<I", contents, start-16, 987)
    path = tmp_path / "unknown_basic_tag.grd"
    path.write_bytes(contents)
    with pytest.raises(ValueError, match="Unsupported GRD case tag"):
        read_grd(path, 37, 112)


def test_effective_kinematics_at_solve(tmp_path):
    original = (INPUT/"02_l_saddle/case03.inp").read_text(encoding="ascii")
    deck = tmp_path / "case03.inp"
    deck.write_text(original.replace("\nSOLVE\n", "\nNLGEOM,ON\nSOLVE\n"), encoding="ascii")
    with pytest.raises(ValueError, match="effective NLGEOM,OFF"):
        read_gravity(deck)
    deck.write_text(original.replace("\nSOLVE\n", "\nNLGEOM,ON\nNLGEOM,OFF\nSOLVE\n"), encoding="ascii")
    assert read_gravity(deck) == 12.74


def test_canonical_frame_and_gravity_direction(sample):
    rec = sample.record
    assert rec["coordinate_system"] == {"handedness":"right", "positive_z":"up"}
    assert {r["dof"] for r in rec["physics"]["basis"][0]["loads"]} == {"UZ"}
    assert all(row["force_n"] < 0 for row in rec["physics"]["basis"][0]["loads"])
    assert rec["static_self_weight"]["mst_setting_status"] == "no_separate_settings_record_in_input"
    assert rec["static_self_weight"]["use"] == "static_SW_only"


def test_balanced_spurious_free_reactions_fail_overall_gate(sample):
    op, basis, _, out, _ = python_run(sample)
    f = basis[:, 0]
    baseline = {field: result[...,0] for field, result in out.items()}
    altered = {field: result.copy() for field, result in baseline.items()}
    i, j = np.flatnonzero(~np.isin(np.arange(op.ndof), op.fixed).reshape(-1,3).any(axis=1))[:2]
    direction = op.xyz[j]-op.xyz[i]
    injection = 131.85*direction/np.linalg.norm(direction)
    altered["r"][i] += injection
    altered["r"][j] -= injection
    assert max(balance(op, f, altered["r"]).values()) < 1e-8
    assert all(stats["violations"] == 0 for stats, _ in pair_results(altered, baseline, op.fixed).values())
    normal = free_reaction_gate(op, f, baseline["r"])
    spurious = free_reaction_gate(op, f, altered["r"])
    assert normal["violations"] == 0 and numerical_pass({"paired":0}, normal["violations"])
    assert spurious["violations"] >= 2
    assert not numerical_pass({"paired":0}, spurious["violations"])
