"""Run the three authorized mother geometries and preserve independent solver evidence."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import ctypes
from hashlib import sha256
from itertools import chain
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from time import perf_counter

from neutral_load_combo_schema import (
    BASIS, DOFS, G, HERE, MECHANISMS, ROOT, SCHEMA, VERSION, aggregate_loads, combinations,
    geometry_id, json_payload, load_id, raw_terms, state_from, validate,
)
import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

STAGE = ROOT / "stage_3/3D_SpatialStructures"
sys.path[:0] = [str(STAGE / "phase1"), str(STAGE / "phase2")]
import apdl
from benchmarks import Case
from pilot_models import grid_geometry
from usrp import decode_model

ANSYS = Path(r"D:\Program Files\ANSYS Inc\v212\ansys\bin\winx64\ANSYS212.exe")
SCRATCH = HERE / "_ansys_tmp"
SEED = 20261130
MOTHERS = {"gr1_01": 85, "airport_roof": 336, "grid_625": 625}
FORCE_DOF = dict(zip(DOFS, ("FX", "FY", "FZ")))
FLOORS = {"displacement": 1e-12, "axial": 1e-6, "reaction": 1.0}
DIRECT_ID = "C06"
COMMAND_FLAGS = ["-b", "-smp", "-np", "1", "-j", "a3a", "-i", "solve.inp", "-o", "solve.out"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_paths():
    paths = [STAGE / "phase1" / f"{name}.py" for name in ("benchmarks", "apdl", "physics", "usrp")]
    paths += [STAGE / "phase2/pilot_models.py", HERE.parent / "p1_a1_sensitivity/dual_mechanism_codec.py"]
    for name in ("gr1_01", "airport_roof"):
        case = STAGE / f"phase2/results/pilot/{name}/{name}_h"
        paths += [case / "usrp.json", case / "solve.inp"]
    return paths


def full_model(name):
    if name == "grid_625":
        model, _, design = grid_geometry(name, 0, np.random.default_rng(SEED), shape=(9, 9))
        # Use the pilot's topology and material, with a 16 m x 16 m roof plan and 1.4 m depth.
        nodes = {node: (x * 16 / design["length_m"], y * 16 / design["width_m"],
                        z * 1.4 / design["depth_m"]) for node, (x, y, z) in model.nodes.items()}
        return replace(model, nodes=nodes, loads=()), {"kind": "new_parametric", "seed": SEED,
                                                        "plan_m": [16, 16], "depth_m": 1.4,
                                                        "upper_grid": [9, 9]}
    path = STAGE / f"phase2/results/pilot/{name}/{name}_h/usrp.json"
    legacy = json.loads(path.read_text(encoding="utf-8"))
    model = decode_model(legacy["input_view"]["model"])
    if model.id != name or legacy["supervision_view"]["targets"] or model.beam_nodes:
        raise ValueError("Expected the undamaged axial mother")
    return replace(model, loads=()), {"kind": "archived_nominal_geometry", "path": path.relative_to(ROOT).as_posix(),
                                      "sha256": digest(path)}


def make_record(model, provenance):
    topology = {
        "family": model.family, "node_dofs": list(DOFS),
        "nodes": [{"id": node, "xyz_m": list(xyz)} for node, xyz in model.nodes.items()],
        "members": [
            {"id": e.id, "endpoints": list(e.nodes), "nominal_area": e.area, "nominal_modulus": e.young,
             "density": e.density, "poisson": e.poisson, "role": model.member_roles[e.member_id]}
            for e in model.elements
        ],
        "restraints": [{"node": r.node, "dof": apdl.fixed_dof(r)} for r in model.restraints],
    }
    if not all(e.id == e.member_id for e in model.elements):
        raise ValueError("This adapter expects a single axial element per member")
    upper = sorted({n for e in model.elements if model.member_roles[e.member_id] == "upper_chord" for n in e.nodes})
    xy = np.array([model.nodes[node][:2] for node in upper])
    spans = np.ptp(xy, axis=0)
    x, y = ((xy - xy.min(axis=0)) / spans).T
    parcel = float(np.prod(spans) / len(upper))
    terms = {name: [] for name in BASIS}
    mass = 0.0
    for e in model.elements:
        length = np.linalg.norm(np.subtract(*[model.nodes[n] for n in e.nodes]))
        member_mass = float(e.density * e.area * length)
        mass += member_mass
        terms["D"].extend((n, "UZ", -0.5 * G * member_mass) for n in e.nodes)
    for node, a, b in zip(upper, x, y):
        terms["D"].append((node, "UZ", -350 * parcel))
        terms["Lr"].append((node, "UZ", -500 * parcel))
        if a <= .5:
            terms["S_half"].append((node, "UZ", -700 * parcel))
        for name, dof, sign, coordinate in (
            ("W+X", "UX", 1, a), ("W-X", "UX", -1, 1 - a),
            ("W+Y", "UY", 1, b), ("W-Y", "UY", -1, 1 - b),
        ):
            terms[name] += [(node, dof, sign * 350 * parcel * (.65 + .7 * coordinate)),
                            (node, "UZ", 140 * parcel * (1.3 - .6 * coordinate))]
    basis = [{"id": name, "includes_self_weight": name == "D", "loads": aggregate_loads(terms[name])} for name in BASIS]
    record = {
        "schema_version": VERSION, "case_id": model.id, "units": SCHEMA["properties"]["units"]["const"],
        "model": topology, "mother_geometry_id": geometry_id(topology), "load_basis_id": load_id(basis),
        "split_role": "unassigned", "physics": {"basis": basis, "combinations": combinations(),
                                                 "self_weight_mode": "explicit_nodal_in_D_only_no_solver_gravity"},
        "state": state_from([]),
        "capability_profile": {"damage_mechanism": list(MECHANISMS), "quality_level": "probe_only"},
        "extensions": {},
        "provenance": {**provenance, "member_mass_kg": mass, "gravity_m_s2": G,
                       "upper_loaded_node_ids": upper, "nominal_parcel_m2": parcel,
                       "dead_superimposed_n_m2": 350, "roof_live_n_m2": 500, "snow_n_m2": 700,
                       "wind_horizontal_base_n_m2": 350, "wind_uplift_base_n_m2": 140},
    }
    validate(record)
    return record


class SparseTruss:
    """Assemble the compatibility operator and sparse axial stiffness independently of APDL."""

    def __init__(self, record):
        if record.get("extensions"):
            raise ValueError("Axial static solver cannot solve populated extension fields")
        model = record["model"]
        self.rows = {node["id"]: i for i, node in enumerate(model["nodes"])}
        self.xyz = np.asarray([node["xyz_m"] for node in model["nodes"]], dtype=np.float64)
        elements = model["members"]
        ends = np.array([[self.rows[n] for n in member["endpoints"]] for member in elements])
        self.ends = ends
        delta = self.xyz[ends[:, 1]] - self.xyz[ends[:, 0]]
        self.length = np.linalg.norm(delta, axis=1)
        unit = delta / self.length[:, None]
        dofs = (3 * ends[:, :, None] + np.arange(3)).reshape(-1, 6)
        element_rows = np.broadcast_to(np.arange(len(ends))[:, None], dofs.shape)
        self.ndof = self.xyz.size
        self.b = coo_matrix((np.column_stack((-unit, unit)).ravel(), (element_rows.ravel(), dofs.ravel())),
                            shape=(len(ends), self.ndof)).tocsr()
        self.b.eliminate_zeros()
        losses = {row["member_id"]: row for row in record["state"]["members"]}
        area = np.array([m["nominal_area"] for m in elements])
        young = np.array([m["nominal_modulus"] for m in elements])
        for index, member in enumerate(elements):
            loss = losses.get(member["id"])
            if loss:
                target = area if loss["mechanism"] == "axial_area_loss" else young
                target[index] *= 1 - loss["ratio"]
        self.mass = area * self.length * [m["density"] for m in elements]
        self.ea_over_l = area * young / self.length
        self.k = (self.b.T @ self.b.multiply(self.ea_over_l[:, None])).tocsc()
        self.fixed = np.array(sorted(self.index(r["node"], r["dof"]) for r in model["restraints"]))
        self.free = np.setdiff1d(np.arange(self.ndof), self.fixed)

    def index(self, node, dof):
        return 3 * self.rows[node] + DOFS.index(dof)

    def force(self, terms):
        result = np.zeros(self.ndof)
        for node, dof, value in terms:
            result[self.index(node, dof)] += value
        return result

    def factor(self, scale=1.0):
        return splu(self.k[self.free][:, self.free] * scale)

    def response(self, forces, factor, scale=1.0):
        u = np.zeros_like(forces)
        u[self.free] = factor.solve(forces[self.free])
        reaction = np.zeros_like(forces)
        reaction[self.fixed] = (scale * (self.k @ u) - forces)[self.fixed]
        axial = scale * self.ea_over_l[:, None] * (self.b @ u)
        return {"displacement": u, "axial": axial, "reaction": reaction}

    def gravity(self):
        forces = np.zeros_like(self.xyz)
        np.add.at(forces[:, 2], self.ends.ravel(), np.repeat(-0.5 * G * self.mass, 2))
        return forces.ravel()


def combo_terms(record, row):
    return list(chain.from_iterable(raw_terms(case, c) for case, c in
                                   zip(record["physics"]["basis"], row["coefficients"], strict=True) if c))


def run_python(record):
    start = perf_counter()
    op = SparseTruss(record)
    rhs = np.column_stack([op.force(raw_terms(case)) for case in record["physics"]["basis"]])
    assembled = perf_counter()
    factor = op.factor()
    decomposed = perf_counter()
    basis = op.response(rhs, factor)
    solved = perf_counter()
    matrix = np.asarray([row["coefficients"] for row in record["physics"]["combinations"]])
    combos = {key: value @ matrix.T for key, value in basis.items()}
    timing = {"assembly_and_7_rhs_s": assembled - start, "factor_s": decomposed - assembled,
              "solve_and_recover_7_rhs_s": solved - decomposed, "reconstruct_20_s": perf_counter() - solved}
    return op, rhs, basis, combos, timing


def independent_python(record, row):
    start = perf_counter()
    op = SparseTruss(record)
    force = op.force(combo_terms(record, row))
    response = op.response(force[:, None], op.factor())
    return force, response, perf_counter() - start


def solve_commands(model, load_sets, index, direct=False):
    lines = ["/SOLU", "ANTYPE,STATIC,NEW", "NLGEOM,OFF", "PSTRES,OFF", "EQSLV,SPARSE",
             "FDELE,ALL,ALL", "OUTRES,ALL,LAST"]
    if direct:
        lines.append("FCUM,ADD")
    for terms in load_sets:
        for node, dof, value in terms:
            lines.append(f"F,{node},{FORCE_DOF[dof]},{apdl.num(value)}")
    if direct:
        lines.append("FCUM,REPL")
    lines.extend(["SOLVE", "FINISH", "/POST1", "SET,LAST", "RSYS,0"])
    lines.extend(apdl.output_vector(f"u{index:02d}", model.nodes, "U", ("X", "Y", "Z")))
    supports = {}
    for restraint in model.restraints:
        label = FORCE_DOF[apdl.fixed_dof(restraint)]
        supports.setdefault(restraint.node, set()).add(label)
    lines.extend(apdl.output_vector(f"rf{index:02d}", model.nodes, "RF", ("FX", "FY", "FZ"), supports))
    return lines + apdl.output_elements(model, index) + ["FINISH"]


def render(model, record, direct):
    """Render the nominal-geometry APDL verification deck."""
    if record["state"]["members"]:
        raise ValueError("P1-A3a APDL accepts only undamaged records")
    case = Case(model.id, model)
    start = ["FINISH", "/CLEAR,NOSTART", "/NOPR", *apdl.model_commands(case)]
    lines = list(start)
    for index, load in enumerate(record["physics"]["basis"], 1):
        lines.extend(solve_commands(model, [raw_terms(load)], index))
    # Reset the database and assemble a fresh APDL model before applying repeated F commands.
    lines += start
    lines += solve_commands(model, [combo_terms(record, direct)], 8, direct=True)
    return "\n".join(lines + ["/GOPR", "/EXIT,NOSAV", ""])


@contextmanager
def ansys_ascii_path():
    SCRATCH.mkdir(exist_ok=True)
    if str(SCRATCH).isascii():
        yield SCRATCH
        return
    active = ctypes.windll.kernel32.GetLogicalDrives()
    letter = next(f"{chr(65 + i)}:" for i in range(25, 5, -1) if not active & (1 << i))
    subprocess.run(["subst", letter, str(SCRATCH)], check=True, capture_output=True)
    try:
        yield Path(letter + "\\")
    finally:
        subprocess.run(["subst", letter, "/D"], check=True, capture_output=True)


def run_ansys(model, record, direct, ascii_path, reuse):
    start = perf_counter()
    deck = render(model, record, direct)
    folder = SCRATCH / model.id
    folder.mkdir(exist_ok=True)
    input_file = folder / "solve.inp"
    if reuse:
        if input_file.read_text(encoding="ascii") != deck:
            raise ValueError("Saved MAPDL deck differs from the current input")
    else:
        if (folder / "solve.out").exists():
            raise FileExistsError(f"MAPDL output already exists at {folder}. Preserve it before rerunning.")
        input_file.write_text(deck, encoding="ascii")
        rendered = perf_counter()
        cwd = ascii_path / model.id
        env = {**os.environ, "TEMP": str(cwd), "TMP": str(cwd), "ANSYS_LOCK": "ON"}
        try:
            process = subprocess.run([str(ANSYS), *COMMAND_FLAGS], cwd=cwd, env=env,
                                     capture_output=True, timeout=210)
        except subprocess.TimeoutExpired as error:
            (folder / "launcher.log").write_bytes((error.stdout or b"") + (error.stderr or b""))
            raise
        elapsed = perf_counter() - rendered
        (folder / "launcher.log").write_bytes(process.stdout + process.stderr)
        run_info = {"deck_render_and_write_s": rendered - start, "process_wall_s": elapsed,
                    "returncode": process.returncode, "ascii_alias_used": ascii_path != SCRATCH}
        (folder / "run_timing.json").write_text(json_payload(run_info), encoding="utf-8")
    run_info = json.loads((folder / "run_timing.json").read_text(encoding="utf-8"))
    log = (folder / "solve.out").read_text(encoding="ascii", errors="replace")
    totals = {key.lower(): int(value) for key, value in re.findall(
        r"NUMBER OF (WARNING|ERROR)\s+MESSAGES ENCOUNTERED\s*=\s*(\d+)", log)}
    if run_info["returncode"] or "ANSYS RUN COMPLETED" not in log or totals != {"warning": 0, "error": 0}:
        raise RuntimeError(f"MAPDL audit blocked for {model.id}: {totals}. Inspect {folder / 'solve.out'}")
    parse_start = perf_counter()
    vectors = {"displacement": [], "axial": [], "reaction": []}
    for index in range(1, 9):
        nodes = list(model.nodes)
        vectors["displacement"].append(apdl.read_table(folder, f"u{index:02d}.txt", nodes, 3).ravel())
        vectors["reaction"].append(apdl.read_table(folder, f"rf{index:02d}.txt", nodes, 3).ravel())
        vectors["axial"].append(apdl.read_table(folder, f"element{index:02d}.txt", [e.id for e in model.elements], 4)[:, 0])
    data = {key: np.column_stack(value) for key, value in vectors.items()}
    run_info["parse_s"] = perf_counter() - parse_start
    run_info["scratch_logical_bytes"] = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    run_info["scratch_file_sha256"] = {p.name: digest(p) for p in sorted(folder.iterdir())
                                      if p.suffix in (".inp", ".out", ".txt")}
    run_info["solver_messages"] = totals
    release = re.search(r"Release:\s+(\S+\s+\S+)\s+Build:\s+(\S+)", log)
    if not release or release.groups() != ("2021 R2", "21.2"):
        raise RuntimeError("MAPDL release does not match the locked 2021 R2 build")
    run_info["solver_release"] = release[1]
    run_info["solver_build"] = release[2]
    run_info["vendor_phase_s_rounded_to_0_1"] = {
        label: float(value) for label, value in re.findall(r"^Elapsed time spent (.+?)\s*:\s*([\d.]+) seconds", log, re.M)
    }
    return ({key: value[:, :7] for key, value in data.items()},
            {key: value[:, 7:] for key, value in data.items()}, run_info)


def tier(error):
    if not np.isfinite(error) or error > 1e-5:
        return "blocked"
    return "pass" if error <= 1e-6 else "warning"


def response_errors(actual, reference, member_ids):
    details = {}
    for key, floor in FLOORS.items():
        difference = actual[key] - reference[key]
        scale = max(float(np.linalg.norm(reference[key])), floor)
        relative = float(np.linalg.norm(difference) / scale)
        details[key] = {"relative_l2": relative, "scale": scale, "tier": tier(relative),
                        "max_abs": float(np.max(np.abs(difference)))}
    axial = np.abs(reference["axial"]).ravel()
    cutoff = .001 * float(axial.max())
    near = axial < cutoff
    error = np.abs(actual["axial"] - reference["axial"]).ravel()
    full_scale = max(float(np.linalg.norm(reference["axial"])), FLOORS["axial"])
    details["near_zero_axial"] = {
        "cutoff_n": cutoff, "count": int(near.sum()),
        "max_abs_n": float(error[near].max(initial=0)), "l2_abs_n": float(np.linalg.norm(error[near])),
        "max_error_member_id": int(np.asarray(member_ids)[np.flatnonzero(near)[np.argmax(error[near])]]) if near.any() else None,
        "relative_full_axial_scale_for_tier": float(np.linalg.norm(error[near]) / full_scale),
        "tier": tier(float(np.linalg.norm(error[near]) / full_scale)),
    }
    return details


def balance(op, forces, reaction):
    values = forces.reshape(-1, 3)
    reaction = reaction.reshape(-1, 3)
    # Maximum horizontal plan span; moments use the common global origin.
    span = float(np.ptp(op.xyz[:, :2], axis=0).max())
    sum_norm = float(np.linalg.norm(values, axis=1).sum())
    combined = values + reaction
    force = np.sum(combined, axis=0)
    moment = np.sum(np.cross(op.xyz, combined), axis=0)
    def metrics(vector, scale):
        relative = float(np.linalg.norm(vector) / scale)
        return {"components": vector.tolist(), "scale": scale, "relative_l2": relative,
                "tier": tier(relative), "meets_balance_1e_10": relative <= 1e-10}
    return {"characteristic_span_m": span, "sum_nodal_force_norm_n": sum_norm,
            "force": metrics(force, max(sum_norm, 1.0)), "moment": metrics(moment, max(span * sum_norm, 1.0))}


def select(response, index):
    return {key: value[:, index:index + 1] for key, value in response.items()}


def audit(record, model, ascii_path, reuse):
    path = HERE / f"{model.id}.json"
    payload = json_payload(record)
    path.write_text(payload, encoding="utf-8")
    restored = json.loads(path.read_text(encoding="utf-8"))
    validate(restored)
    if restored != record:
        raise ValueError("JSON roundtrip changed the record")
    rows = restored["physics"]["combinations"]
    direct = next(row for row in rows if row["id"] == DIRECT_ID)
    matrix = np.asarray([row["coefficients"] for row in rows])
    op, rhs, py_basis, py_combos, timing = run_python(record)
    _, json_rhs, json_basis, json_combos, json_timing = run_python(restored)
    basis_json_delta = max(float(np.max(np.abs(json_basis[key] - value))) for key, value in py_basis.items())
    combo_json_delta = max(float(np.max(np.abs(json_combos[key] - value))) for key, value in py_combos.items())
    ansys_basis, ansys_direct, ansys_time = run_ansys(model, restored, direct, ascii_path, reuse)
    reconstruct_start = perf_counter()
    ansys_combos = {key: value @ matrix.T for key, value in ansys_basis.items()}
    ansys_time["reconstruct_20_s"] = perf_counter() - reconstruct_start
    combo_forces = rhs @ matrix.T
    member_ids = [e.id for e in model.elements]
    # Check whether SMISC force precision matches a binary32 rounding of the
    # elastic force recovered from MAPDL's separately exported displacements.
    rounded_evidence = {}
    for name, response in (("basis", ansys_basis), ("shared_direct", ansys_direct)):
        axial_from_apdl_u = op.ea_over_l[:, None] * (op.b @ response["displacement"])
        published_axial = response["axial"]
        magnitude_floor = 1e-8
        active = np.abs(published_axial) > magnitude_floor
        rounded = axial_from_apdl_u.astype(np.float32)
        published_binary32 = published_axial.astype(np.float32)
        published_float64 = published_binary32.astype(np.float64)
        rounded_evidence[name] = {
            "above_floor_n": magnitude_floor, "active_count": int(active.sum()),
            "equal_after_binary32_cast_count": int(np.count_nonzero(published_binary32[active] == rounded[active])),
            "all_published_numbers_match_binary32_within_text_precision": bool(
                np.allclose(published_axial, published_float64, rtol=3e-16, atol=0)),
        }

    def paired(force, py, ans):
        return {"python_vs_apdl": response_errors(py, ans, member_ids),
                "equilibrium": {"python": balance(op, force, py["reaction"]), "apdl": balance(op, force, ans["reaction"])}}

    basics = {name: paired(rhs[:, i], select(py_basis, i), select(ansys_basis, i)) for i, name in enumerate(BASIS)}
    combos = {}
    for i, row in enumerate(rows):
        name = row["id"]
        force, independently_solved, direct_time = independent_python(restored, row)
        py_reconstructed, ans_reconstructed = select(py_combos, i), select(ansys_combos, i)
        entry = paired(combo_forces[:, i], py_reconstructed, ans_reconstructed)
        entry["python_fresh_vs_superposition"] = response_errors(independently_solved, py_reconstructed, member_ids)
        entry["python_fresh_equilibrium"] = balance(op, force, independently_solved["reaction"])
        entry["independent_rhs_max_abs_n"] = float(np.max(np.abs(force - combo_forces[:, i])))
        entry["python_fresh_s"] = direct_time
        if name == DIRECT_ID:
            validated_force = op.force(raw_terms({"loads": aggregate_loads(combo_terms(restored, row))}))
            counts = Counter((node, dof) for node, dof, _ in combo_terms(restored, row))
            entry["shared_direct"] = paired(force, independently_solved, ansys_direct)
            entry["shared_direct"]["apdl_fresh_vs_superposition"] = response_errors(ansys_direct, ans_reconstructed, member_ids)
            entry["shared_direct"]["shared_node_dof_count"] = sum(count > 1 for count in counts.values())
            entry["shared_direct"]["preaggregated_rhs_vs_independent_abs_n"] = float(np.max(np.abs(validated_force - force)))
        combos[name] = entry
    timing["python_one_factor_7_rhs_plus_reconstruct_20_s"] = sum(timing.values())
    timing["python_fresh_shared_direct_s"] = combos[DIRECT_ID]["python_fresh_s"]
    timing["python_equivalent_workload_s"] = (timing["python_one_factor_7_rhs_plus_reconstruct_20_s"]
                                               + timing["python_fresh_shared_direct_s"])
    timing["json_roundtrip_replay_s"] = json_timing
    ansys_time["equivalent_workload_s"] = sum(ansys_time[key] for key in
        ("deck_render_and_write_s", "process_wall_s", "parse_s", "reconstruct_20_s"))
    return {
        "nodes": len(op.rows), "members": len(member_ids), "free_dofs": int(len(op.free)),
        "stiffness_nnz": int(op.k.nnz), "provenance": restored["provenance"],
        "mother_geometry_id": restored["mother_geometry_id"], "load_basis_id": restored["load_basis_id"],
        "neutral_json": path.name, "neutral_json_bytes": path.stat().st_size, "neutral_json_sha256": digest(path),
        "json_roundtrip": {"record_equal": True, "basis_response_max_abs": basis_json_delta,
                           "combination_response_max_abs": combo_json_delta,
                           "basis_rhs_max_abs_n": float(np.max(np.abs(json_rhs - rhs)))},
        "basis_force_rank": int(np.linalg.matrix_rank(rhs)),
        "basis_force_singular_values_n": np.linalg.svd(rhs, compute_uv=False).tolist(),
        "free_dof_basis_force_rank": int(np.linalg.matrix_rank(rhs[op.free])),
        "basis": basics, "combinations": combos, "apdl_axial_precision_diagnostic": rounded_evidence,
        "timing": {"apdl": ansys_time, "python": timing,
                   "apdl_to_python_matched_workload_ratio": ansys_time["equivalent_workload_s"] /
                                                           timing["python_equivalent_workload_s"]},
    }


def require_environment():
    if (Path(sys.executable).resolve() != Path("D:/anaconda/envs/truss/python.exe").resolve()
            or "PYTHONUTF8" in os.environ
            or any(os.environ.get(key) != "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))
            or not sys.dont_write_bytecode):
        raise RuntimeError("Run via run_p1_a3a.ps1 with the locked Python and thread settings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-apdl", action="store_true", help="Read matching preserved MAPDL decks and outputs")
    args = parser.parse_args()
    require_environment()
    begin = perf_counter()
    source_hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in source_paths()}
    mothers = {}
    with (nullcontext(SCRATCH) if args.reuse_apdl else ansys_ascii_path()) as ascii_path:
        for name, count in MOTHERS.items():
            model, provenance = full_model(name)
            if len(model.elements) != count:
                raise ValueError(f"Mother geometry has unexpected member count: {name}")
            print(f"Auditing {name}: {len(model.nodes)} nodes, {count} members", flush=True)
            mothers[name] = audit(make_record(model, provenance), model, ascii_path, args.reuse_apdl)
    if any(digest(ROOT / path) != value for path, value in source_hashes.items()):
        raise RuntimeError("A referenced input changed during the run")
    from baseline_free_scale_probe import scale_probe
    first = json.loads((HERE / "gr1_01.json").read_text(encoding="utf-8"))
    scale = scale_probe(first)
    combo_rows = combinations()
    coefficients = np.asarray([row["coefficients"] for row in combo_rows])
    data = {"task_id": "P1-A3a", "seed": SEED, "case_ids": list(MOTHERS),
            "environment": {"python_exe": sys.executable, "python_version": platform.python_version(),
                            "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform(),
                            "processor": platform.processor(), "threads": 1, "pythonutf8_present": False,
                            "apdl_exe": str(ANSYS), "apdl_version": "2021 R2", "apdl_flags": COMMAND_FLAGS},
            "read_only_source_sha256_before_and_after": source_hashes, "basis_order": list(BASIS),
            "combination_ids": [row["id"] for row in combo_rows], "coefficient_matrix": coefficients.tolist(),
            "coefficient_matrix_rank": int(np.linalg.matrix_rank(coefficients)),
            "coefficient_matrix_singular_values": np.linalg.svd(coefficients, compute_uv=False).tolist(),
            "direct_combination_id": DIRECT_ID, "mothers": mothers, "baseline_free_scale_probe": scale,
            "verified_wall_s": perf_counter() - begin, "apdl_reused_for_verification": args.reuse_apdl}
    (HERE / "metrics.json").write_text(json_payload(data), encoding="utf-8")


if __name__ == "__main__":
    main()
