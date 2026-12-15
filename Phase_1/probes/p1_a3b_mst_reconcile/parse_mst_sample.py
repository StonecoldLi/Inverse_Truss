"""Read the supplied MST2025 exports and map their real cases to the A3a SI fields."""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from math import pi
from pathlib import Path
import re
import sys
import struct

HERE = Path(__file__).resolve().parent
PHASE1 = HERE.parents[1]
INPUT = PHASE1 / "MST_ref_data_v2"
A3A = HERE.parent / "p1_a3a_multiload_schema"
SELECTED = ("02_l_saddle", "03_box_truss")
BASIS_IDS = ("SW", "G_roof", "Q1", "W1")
VERSION = "p1-a3b-mst-neutral-2"
SW_MODE = "explicit_nodal_in_SW_only_no_solver_gravity"
sys.path.insert(0, str(A3A))

import neutral_load_combo_schema as a3a
import numpy as np
from verify_multiload_three_way import SparseTruss

# Keep A3a's field definitions and replace only the pilot-specific load dimensions/labels.
SCHEMA = deepcopy(a3a.SCHEMA)
SCHEMA["properties"]["schema_version"]["const"] = VERSION
PHYSICS = SCHEMA["properties"]["physics"]["properties"]
PHYSICS["self_weight_mode"]["const"] = SW_MODE
PHYSICS["basis"]["minItems"] = PHYSICS["basis"]["maxItems"] = len(BASIS_IDS)
PHYSICS["basis"]["items"]["properties"]["id"]["enum"] = list(BASIS_IDS)
PHYSICS["combinations"].pop("maxItems")
PHYSICS["combinations"]["minItems"] = 1
COEFFS = PHYSICS["combinations"]["items"]["properties"]["coefficients"]
COEFFS["minItems"] = COEFFS["maxItems"] = len(BASIS_IDS)
CANONICAL_FRAME = {"handedness": "right", "positive_z": "up"}
SCHEMA["properties"]["coordinate_system"] = {"const": CANONICAL_FRAME}
SCHEMA["properties"]["static_self_weight"] = a3a.struct(
    effective_acceleration_m_s2=a3a.positive,
    source={"const": "paired_APDL_ACEL"},
    mst_setting_status={"const": "no_separate_settings_record_in_input"},
    use={"const": "static_SW_only"},
)
SCHEMA["required"] += ["coordinate_system", "static_self_weight"]
VALIDATOR = a3a.Draft202012Validator(SCHEMA)
SI_SCALE = {"m": 1.0, "mm": 1e-3, "kN": 1e3, "MPa": 1e6, "mm2": 1e-6,
            "kg/mm3": 1e9, "kN/mm": 1e6}
SUPPORTED_INPUT = set(("""
/BEGIN_MST_SPECIAL_DATA/ /NODECORD2/ /MAST_ELEMS_6/ /DEADLOAD/ /LIVELOAD1/
/WINDLOAD1/ /END/""").split()) | {"/SECTION PROPERTIES/", "/SUPPORT INFORMATION/"}
SUPPORTED_NATIVE = (SUPPORTED_INPUT - {"/LIVELOAD1/", "/WINDLOAD1/"}) | set(("""
/AREAINFO1/ /NODEMASS/ /LIVELOAD/ /WINDLOAD/ /INFORMCASE/ /RESLOADCASE/
/RESSELFWEIGHT/ /RESDEADLOAD/ /RESLIVELOAD/ /RESWINDLOAD/""").split())


@dataclass
class Sample:
    folder: Path
    record: dict
    high: dict
    native_printed: dict
    native_print_steps: dict
    native_reactions: dict
    envelope: list
    combination_titles: dict


def si(value, unit):
    return float(value) * SI_SCALE[unit]


def input_snapshot():
    return {p.relative_to(INPUT).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in sorted(INPUT.rglob("*")) if p.is_file()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_record(record):
    a3a.json_payload(record)
    VALIDATOR.validate(record)
    model = record["model"]
    nodes = {r["id"]: r["xyz_m"] for r in model["nodes"]}
    members = {r["id"] for r in model["members"]}
    restraints = [(r["node"], r["dof"]) for r in model["restraints"]]
    require(len(nodes) == len(model["nodes"]) == len({tuple(x) for x in nodes.values()}),
            "Duplicate node ID or position")
    require(len(members) == len(model["members"]), "Duplicate member ID")
    require(len(set(restraints)) == len(restraints) and all(n in nodes for n, _ in restraints),
            "Invalid restraint reference")
    require(all(a != b and a in nodes and b in nodes
                for a, b in (r["endpoints"] for r in model["members"])), "Invalid endpoints")
    state = record["state"]
    state_ids = {r["member_id"] for r in state["members"]}
    require(state == a3a.state_from(state["members"]) and
            len(state_ids) == state["damage_count"] and state_ids <= members, "Invalid member state")
    basis = record["physics"]["basis"]
    require(tuple(c["id"] for c in basis) == BASIS_IDS and
            [c["includes_self_weight"] for c in basis] == [True, False, False, False],
            "Apply self weight exactly once in SW")
    for case in basis:
        terms = a3a.raw_terms(case)
        require(all(n in nodes for n, _, _ in terms) and case["loads"] == a3a.aggregate_loads(terms),
                "Unknown node or unaggregated basic load")
    ids = [r["id"] for r in record["physics"]["combinations"]]
    require(len(set(ids)) == len(ids), "Duplicate combination ID")
    require((record["mother_geometry_id"], record["load_basis_id"]) ==
            (a3a.geometry_id(model), a3a.load_id(basis)), "Changed group fingerprint")


def round_trip(record):
    validate_record(record)
    text = a3a.json_payload(record)
    decoded = json.loads(text)
    validate_record(decoded)
    require(decoded == record and a3a.json_payload(decoded) == text, "JSON round trip changed data")
    return text


def read_combinations(path, native_titles):
    rows = path.read_text(encoding="gbk").splitlines()
    require(rows[0] == "INFORMATION OF LOAD COMBINATIONS v1" and rows[-1] == "End",
            "Unknown combination-file format")
    columns = {"静": (0, 1), "活1": (2,), "风1": (3,)}
    result = []
    for line in rows[1:-1]:
        m = re.fullmatch(r"\((\d+)\) (\S.*)", line)
        require(m is not None, f"Invalid combination line {line}")
        case_id = f"C{m[1]}"
        parts = m[2].split(" + ")
        coeffs = [0.0] * len(BASIS_IDS)
        title_parts = []
        seen = set()
        for part in parts:
            term = re.fullmatch(r"\[([0-9.]+)\]\[([^\]]+)\]", part)
            require(term is not None and term[2] in columns and term[2] not in seen, part)
            seen.add(term[2])
            title_parts.append(term[1] + term[2])
            for col in columns[term[2]]:
                coeffs[col] = float(term[1])
        expected_title = f"({m[1]}) " + " + ".join(title_parts)
        require(native_titles.get(case_id) == expected_title, f"Mismatched native case {case_id}")
        result.append({"id": case_id, "coefficients": coeffs})
    case_ids = [row["id"] for row in result]
    require(len(case_ids) == len(set(case_ids)) and set(case_ids) == set(native_titles),
            "Missing or repeated native case")
    return result


def read_gravity(deck):
    """Check the effective state at SOLVE for the approved, straight-line C3 wrapper."""
    commands = []
    for line in deck.read_text(encoding="ascii").splitlines():
        text = line.split("!", 1)[0].strip().upper()
        require("$" not in text, "Chained APDL statements are outside the paired wrapper")
        if text:
            commands.append(tuple(part.strip() for part in text.split(",")))
    solve = [i for i, row in enumerate(commands) if row[0] == "SOLVE"]
    require(len(solve) == 1 and commands[solve[0]] == ("SOLVE",), "Expected one explicit C3 SOLVE")
    prefix = [("/INPUT", "MODEL", "DAT"), ("FINISH",), ("/SOLU",)]
    require(commands[:3] == prefix, "Unrecognized APDL include or solution entry")
    fixed = {("ALLSEL", "ALL"), ("ANTYPE", "STATIC"), ("OUTRES", "ALL", "ALL")}
    seen = set()
    nlgeom = gravity = None
    for row in commands[3:solve[0]]:
        if row in fixed:
            require(row not in seen, f"Repeated APDL setup {row}")
            seen.add(row)
        elif row[0] == "NLGEOM" and row[1:] in (("OFF",), ("ON",)):
            nlgeom = row[1]
        elif row[0] == "ACEL" and len(row) == 4:
            x, y, z = map(float, row[1:])
            require(x == y == 0 and np.isfinite(z) and z < 0, "Unexpected paired gravity direction")
            gravity = -z
        else:
            raise ValueError(f"Unsupported APDL command before SOLVE: {row}")
    require(seen == fixed and nlgeom == "OFF" and gravity is not None,
            "C3 SOLVE requires effective NLGEOM,OFF, static controls and gravity")
    return gravity


def flip_vector_axis(values, axis):
    """Reflect Z for polar vectors; the transform is its own inverse."""
    output = np.asarray(values, dtype=float).copy()
    index = [slice(None)] * output.ndim
    index[axis] = 2
    output[tuple(index)] *= -1
    return output


def blocks(text):
    groups = []
    for row in map(str.strip, text.splitlines()):
        if re.fullmatch(r"/[^/]+/", row):
            groups.append((row, []))
        elif row and row != "##":
            require(bool(groups), "MST table row before a section")
            groups[-1][1].append(row)
    require(groups and groups[0][0] == "/BEGIN_MST_SPECIAL_DATA/" and groups[-1] == ("/END/", []),
            "Incomplete MST special-data file")
    return groups


def tables(groups, allowed):
    result = {}
    for name, rows in groups:
        require(name in allowed, f"Unsupported MST section {name}")
        if name != "/RESLOADCASE/":
            require(name not in result, f"Repeated MST section {name}")
            result[name] = rows
    return result


def tab(rows, width):
    result = {}
    for row in rows:
        parts = row.split()
        require(len(parts) == width, f"Expected {width} columns: {row}")
        index = int(parts[0])
        require(index > 0 and index not in result, f"Invalid or repeated MST ID {index}")
        result[index] = parts[1:]
    return result


def display_numbers(tokens):
    try:
        values = [Decimal(token) for token in tokens]
        numbers = np.array([float(value) for value in values])
        steps = np.array([float(Decimal(1).scaleb(value.as_tuple().exponent)) for value in values])
    except (InvalidOperation, TypeError, OverflowError) as error:
        raise ValueError(f"Invalid MST printed value: {tokens}") from error
    require(np.isfinite(numbers).all() and np.isfinite(steps).all() and np.all(steps > 0),
            f"Non-finite or unreadable MST printed value {tokens}")
    return numbers, steps


def check_displayed(raw, printed, steps, label, margin=1e-8):
    require(np.all(np.abs(raw - printed) <= 0.5 * steps + margin),
            f"{label}: difference exceeds recorded print precision")


def build_model(folder, source, native):
    nodes = tab(source["/NODECORD2/"], 6)
    node_echo = tab(native["/NODECORD2/"], 6)
    elements = tab(source["/MAST_ELEMS_6/"], 6)
    element_echo = tab(native["/MAST_ELEMS_6/"], 6)
    supports = tab(source["/SUPPORT INFORMATION/"], 7)
    require(nodes.keys() == node_echo.keys() and elements.keys() == element_echo.keys(),
            "Input and native topology IDs differ")
    require(supports == tab(native["/SUPPORT INFORMATION/"], 7), "Input and native support records differ")
    require(all(n in nodes and row[3:] == ["0"]*3 and set(row[:3]) <= {"0","1"}
                for n, row in supports.items()), "Unsupported translational restraint")
    for n, record in nodes.items():
        values, precision = display_numbers(node_echo[n][:3])
        check_displayed(np.array(record[:3], dtype=float), values, precision, f"Node {n}")
    require(not native["/NODEMASS/"], "Node mass record requires a mass-aware model")
    sections = {}
    for line in source["/SECTION PROPERTIES/"]:
        family, key, d, thickness, *_ = line.split()
        key = int(key)
        require(family == "1" and key not in sections and float(d) > 2*float(thickness) > 0,
                f"Unsupported circular section {line}")
        sections[key] = (float(d), float(thickness))
    material = {}
    for line in native["/AREAINFO1/"]:
        family, key, _, area, _, _, _, e, _, nu, density = line.split()
        key = int(key)
        require(family == "1" and key not in material, f"Unexpected material row {line}")
        material[key] = (float(area), float(e), float(nu), float(density))

    members = []
    for member, row in sorted(elements.items()):
        _, n1, n2, family, section = map(int, row)
        echo = element_echo[member]
        require(set(row[1:3]) == set(echo[1:3]) and row[3:] == echo[3:],
                f"MST element echo differs at ID {member}")
        require(n1 in nodes and n2 in nodes and n1 != n2 and family == 1
                and section in sections and section in material, f"Invalid axial member {member}")
        d, t = sections[section]
        area, e, nu, density = material[section]
        area_exact = pi * t * (d-t)
        require(abs(area - area_exact) <= .00505, f"Invalid printed area for section {section}")
        members.append({"id": member, "endpoints": [n1, n2], "nominal_area": si(area_exact, "mm2"),
                        "nominal_modulus": si(e, "MPa"), "density": si(density, "kg/mm3"),
                        "poisson": nu, "role": f"MST_circular_tube_{section}"})
    model = {
        "family": folder.name.split("_", 1)[-1],
        "node_dofs": list(a3a.DOFS),
        "nodes": [{"id": n, "xyz_m": flip_vector_axis(nodes[n][:3], 0).tolist()} for n in sorted(nodes)],
        "members": members,
        "restraints": [{"node": n, "dof": dof} for n, flags in sorted(supports.items())
                       for dof, flag in zip(a3a.DOFS, flags) if flag == "1"],
    }
    return model, list(node_echo), list(element_echo), sorted(supports)


def read_applied_loads(source, native, op, g):
    force = np.zeros((len(op.xyz), 3, len(BASIS_IDS)))
    np.add.at(force[:, 2, 0], op.ends.ravel(), np.repeat(-0.5*g*op.mass, 2))
    tags = (("/DEADLOAD/", "/DEADLOAD/", 4), ("/LIVELOAD1/", "/LIVELOAD/", 7),
            ("/WINDLOAD1/", "/WINDLOAD/", 7))
    for case, (src, echo, width) in enumerate(tags, 1):
        rows, echo_rows = source[src], native[echo]
        if case > 1:
            require(rows and rows[0] == "1" and all(r.split()[0] == "1" for r in echo_rows),
                    f"Unexpected MST group for {src}")
            rows = rows[1:]
            echo_rows = [" ".join(r.split()[1:]) for r in echo_rows]
        loads, printed = tab(rows, width), tab(echo_rows, 4)
        require(loads.keys() == printed.keys() and loads.keys() <= op.rows.keys(),
                f"Load-node coverage differs for {src}")
        for node, record in loads.items():
            require(all(float(x) == 0 for x in record[3:]), "Nodal moments require a rotational model")
            applied = np.asarray(record[:3], dtype=float)
            values, steps = display_numbers(printed[node])
            check_displayed(applied, values, steps, f"{src} node {node}")
            force[op.rows[node], :, case] = 1000 * flip_vector_axis(applied, 0)
    return force


RESULT_LABELS = {"/RESSELFWEIGHT/": "SW", "/RESDEADLOAD/": "G_roof",
                 "/RESLIVELOAD/": "Q1", "/RESWINDLOAD/": "W1"}
GRD_MARKER = b"/COM_ANALYSIS_RESULT01/"
VERIFIED_BASIC_TAGS = dict(zip((0, 1, 102, 103), BASIS_IDS))


def read_text_results(groups, node_ids, member_ids):
    values, precision, titles = {}, {}, {}
    for kind, rows in groups:
        if not kind.startswith("/RES"):
            continue
        headers = [i for i, row in enumerate(rows) if row.startswith("//(")]
        require(len(headers) == 2 and rows[headers[0]].startswith("//(N)/")
                and rows[headers[1]].startswith("//(U)/"), f"Unknown result columns in {kind}")
        ni, ui = headers
        prefix = rows[:ni]
        if kind == "/RESLOADCASE/":
            require(len(prefix) == 2 and re.fullmatch(r"[1-9]\d*", prefix[0]), "Invalid MST combination header")
            name = "C" + prefix[0]
            titles[name] = prefix[1]
        else:
            name = RESULT_LABELS[kind]
            expected_prefix = ["1"] if name in ("Q1", "W1") else []
            require(prefix == expected_prefix, f"Unexpected basic result header: {kind} {prefix}")
        require(name not in values, f"Duplicate result case {name}")
        values[name], precision[name] = {}, {}
        for field, entries, keys, width in (("n", rows[ni+1:ui], member_ids, 2),
                                             ("u", rows[ui+1:], node_ids, 4)):
            table = tab(entries, width)
            require(set(table) == set(keys), f"Incomplete MST {name} {field} result")
            v, h = zip(*(display_numbers(table[key]) for key in keys))
            v, h = np.stack(v), np.stack(h)
            values[name][field], precision[name][field] = (v[:, 0], h[:, 0]) if field == "n" else (v, h)
    require(set(values) == (set(BASIS_IDS) | set(titles)) and bool(titles), "Incomplete result cases")
    return values, precision, titles


def read_grd_blocks(path, node_count, element_count):
    """Read raw tags and arrays for the checked MST2025 axial-result block layout."""
    blob = path.read_bytes()
    require(blob.count(GRD_MARKER) == 1, "Missing or repeated GRD analysis marker")
    start = blob.index(GRD_MARKER) + 132
    dof = 3*node_count
    length, node_dof, members, count = struct.unpack_from("<4I", blob, start-32)
    width = 2*dof + element_count
    stride = 16 + 4*width
    end = start + count*stride - 16
    require((node_dof, members) == (dof, element_count) and count > 0
            and length == count*stride+12 and blob.startswith(b"##\0M_ANALYSIS_RESULT01/", end),
            "Unsupported GRD analysis dimensions or block extent")
    cases = {}
    for i in range(count):
        offset = start+i*stride
        tag, ux_index, member_index, reaction_index = struct.unpack_from("<4I", blob, offset-16)
        require((ux_index, member_index, reaction_index) == (i*dof, i*element_count, i*dof),
                f"Unsupported GRD case index {tag}")
        require(tag not in cases, f"Repeated GRD case {tag}")
        values = np.frombuffer(blob, dtype="<f4", count=width, offset=offset).astype(float)
        require(np.isfinite(values).all(), f"Non-finite GRD result for tag {tag}")
        cases[tag] = (values[:dof].reshape(node_count, 3),
                       values[2*dof:], values[dof:2*dof].reshape(node_count, 3))
    return cases


def read_grd(path, node_count, element_count):
    raw = read_grd_blocks(path, node_count, element_count)
    require(set(raw) <= VERIFIED_BASIC_TAGS.keys(), f"Unsupported GRD case tag in {sorted(raw)}")
    cases = {VERIFIED_BASIC_TAGS[tag]: values for tag, values in raw.items()}
    require(set(cases) == set(BASIS_IDS), "GRD lacks a verified basic load case")
    return tuple(np.stack(arrays, axis=-1) for arrays in zip(*(cases[tag] for tag in BASIS_IDS)))


def check_csv(folder, name, values, keys, id_field, cols, case_ids):
    expected = {(case, node): np.atleast_1d(values[i, ..., j])
                for j, case in enumerate(case_ids) for i, node in enumerate(keys)}
    observed = set()
    with (folder/name).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            case = row["case_id"]
            key = (case, int(row[id_field]))
            kind = "MST_GRD" if case in BASIS_IDS else "MST_GRD_LINEAR_COMBINATION"
            require(key in expected and key not in observed and row["source"] == kind,
                    f"{name}: unexpected row or source {key}")
            numbers = np.array([float(row[col]) for col in cols])
            require(np.allclose(numbers, expected[key], rtol=2e-15, atol=2e-14), f"{name}: changed value {key}")
            observed.add(key)
    require(observed == set(expected), f"{name}: missing row")


def read_sample(folder):
    folder = Path(folder)
    input_groups = blocks((folder / "input.log").read_text(encoding="ascii"))
    native_groups = blocks((folder / "model.log").read_text(encoding="gbk"))
    source = tables(input_groups, SUPPORTED_INPUT)
    native = tables(native_groups, SUPPORTED_NATIVE)
    model, native_nodes, native_members, supports = build_model(folder, source, native)
    node_ids = [row["id"] for row in model["nodes"]]
    member_ids = [row["id"] for row in model["members"]]
    observations, steps, titles = read_text_results(native_groups, node_ids, member_ids)
    combination_file = folder / "load_combinations.txt"
    if not combination_file.is_file():
        combination_file = folder.parent / "load_combinations.txt"
    combos = read_combinations(combination_file, titles)
    g = read_gravity(folder / "case03.inp")
    state = a3a.state_from([])
    op = SparseTruss({"model": model, "state": state})
    forces = read_applied_loads(source, native, op, g)
    basis = []
    for i, case in enumerate(BASIS_IDS):
        terms = ((node, dof, forces[row, col, i]) for node, row in op.rows.items()
                 for col, dof in enumerate(a3a.DOFS))
        basis.append({"id": case, "includes_self_weight": i == 0, "loads": a3a.aggregate_loads(terms)})
    record = {
        "schema_version": VERSION, "case_id": folder.name,
        "units": a3a.SCHEMA["properties"]["units"]["const"],
        "coordinate_system": dict(CANONICAL_FRAME),
        "static_self_weight": {"effective_acceleration_m_s2": g, "source": "paired_APDL_ACEL",
                               "mst_setting_status": "no_separate_settings_record_in_input", "use": "static_SW_only"},
        "mother_geometry_id": a3a.geometry_id(model), "load_basis_id": a3a.load_id(basis),
        "split_role": "unassigned", "model": model,
        "physics": {"basis": basis, "combinations": combos, "self_weight_mode": SW_MODE},
        "state": state,
        "capability_profile": {"damage_mechanism": list(a3a.MECHANISMS), "quality_level": "probe_only"},
        "provenance": {
            "geometry_and_nodal_loads": "input.log", "material": "model.log /AREAINFO1/",
            "combinations": "../load_combinations.txt verified against model.log case titles",
            "source_coordinate_orientation": "MST left-handed Z-down; normalized by (X, Y, -Z)",
            "basis_mst_results": "model.grd IEEE-754 binary32, cross-checked against text",
            "combination_high_precision": "linear reconstruction from MST GRD basis",
            "combination_direct_mst": "model.log plus support-reaction envelope",
        },
    }
    validate_record(record)

    u, n, r = read_grd(folder/"model.grd", len(node_ids), len(member_ids))
    nr = {node: i for i, node in enumerate(native_nodes)}
    er = {element: i for i, element in enumerate(native_members)}
    rows = [nr[node] for node in node_ids]
    coefficients = np.asarray([row["coefficients"] for row in combos])
    case_ids = (*BASIS_IDS, *(row["id"] for row in combos))
    high = {key: np.concatenate([base, base @ coefficients.T], axis=-1)
            for key, base in (("u", u[rows]), ("n", n[[er[e] for e in member_ids]]), ("r", -r[rows]))}
    check_csv(folder, "displacements.csv", high["u"], node_ids, "node_id",
              ("ux_mm", "uy_mm", "uz_mm"), case_ids)
    check_csv(folder, "member_forces.csv", high["n"], member_ids, "element_id",
              ("axial_kN_tension_positive",), case_ids)
    check_csv(folder, "support_reactions.csv", high["r"][[op.rows[node] for node in supports]], supports,
              "node_id", ("rx_kN", "ry_kN", "rz_kN"), case_ids)
    high["u"] = flip_vector_axis(high["u"], 1)
    high["r"] = flip_vector_axis(high["r"], 1)
    printed = {field: np.stack([observations[key][field] for key in case_ids], axis=-1)
               for field in ("n", "u")}
    printed["u"] = flip_vector_axis(printed["u"], 1)
    print_steps = {field: np.stack([steps[key][field] for key in case_ids], axis=-1)
                   for field in ("n", "u")}

    reactions = {}
    names = {"静荷载": "G", "活荷载1": "Q1", "风荷载1": "W1"}
    path = next(folder.glob("*单工况支反力.txt"))
    for line in path.read_text(encoding="gbk").splitlines()[1:]:
        fields = line.split()
        if fields:
            require(len(fields) == 5 and fields[1] in names, f"Unknown native reaction row {line}")
            key = (int(fields[0]), names[fields[1]])
            require(key not in reactions, f"Duplicate native reaction {key}")
            values, steps = display_numbers(fields[2:])
            reactions[key] = (-flip_vector_axis(values, 0), steps)
    require(set(reactions) == {(n, case) for n in supports for case in names.values()},
            "Missing original basic support reactions")
    envelope = []
    path = next(folder.glob("*组合工况支反力.txt"))
    for line in path.read_text(encoding="gbk").splitlines()[1:]:
        fields = line.split()
        if fields:
            node, case = int(fields[0]), f"C{int(fields[1])}"
            require(len(fields) >= 6 and node in supports and case in titles, f"Unknown envelope ID: {line}")
            values, steps = display_numbers(fields[-3:])
            envelope.append((node, case, -flip_vector_axis(values, 0), steps))
    require(bool(envelope), "Missing direct MST reaction envelope")
    return Sample(folder, record, high, printed, print_steps, reactions, envelope, titles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="*", metavar="SAMPLE", default=SELECTED)
    args = parser.parse_args()
    unknown = set(args.samples) - {p.name for p in INPUT.glob("[0-9]*") if p.is_dir()}
    if unknown:
        parser.error(f"Unknown sample: {sorted(unknown)}")
    output = HERE / "neutral"
    output.mkdir(exist_ok=True)
    for case_id in args.samples:
        result = read_sample(INPUT / case_id)
        (output / f"{case_id}.json").write_text(round_trip(result.record), encoding="utf-8")
        print(case_id)


if __name__ == "__main__":
    main()
