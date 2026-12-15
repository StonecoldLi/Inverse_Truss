"""Reconcile original MST results, paired MAPDL and the A3a sparse solver."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import ctypes
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

from parse_mst_sample import (
    BASIS_IDS, HERE, INPUT, SCHEMA, SELECTED, a3a, check_displayed, flip_vector_axis,
    input_snapshot, read_sample, require, round_trip,
)
import numpy as np
import scipy
from verify_multiload_three_way import ANSYS, SparseTruss

FIELDS = {"u": ("mm", 0.02), "n": ("kN", 0.05), "r": ("kN", 0.05)}
AXES = dict(zip(("FX", "FY", "FZ"), range(3)))
PAIR = ("mst_vs_apdl", "mst_vs_python", "apdl_vs_python")
SCRATCH = HERE / "_ansys_tmp"
FREE_REACTION_ABS_KN = 1e-5
FREE_REACTION_LOAD_REL = 1e-6


@contextmanager
def ascii_scratch(scratch):
    if str(scratch).isascii():
        yield scratch
        return
    used = ctypes.windll.kernel32.GetLogicalDrives()
    letter = next(f"{chr(65+i)}:" for i in range(25, 5, -1) if not used & (1 << i))
    subprocess.run(["subst", letter, str(scratch)], check=True, capture_output=True)
    try:
        yield Path(letter+"/")
    finally:
        subprocess.run(["subst", letter, "/D"], check=True, capture_output=True)


def free_reaction_gate(op, applied, reaction):
    """Free directions in these rigid-support models carry no external reaction."""
    require(reaction.shape == (len(op.xyz), 3) and np.isfinite(reaction).all()
            and applied.shape == (op.ndof,) and np.isfinite(applied).all(),
            "Invalid load or reaction coverage for free-DOF check")
    tolerance = max(FREE_REACTION_ABS_KN, FREE_REACTION_LOAD_REL * np.max(np.abs(applied))/1000)
    residual = np.abs(reaction.ravel()[op.free])
    return {"count": int(residual.size), "max_abs_kN": float(residual.max(initial=0)),
            "tolerance_kN": float(tolerance), "violations": int(np.count_nonzero(residual > tolerance))}


def numerical_pass(paired_violations, free_violations):
    return not any(paired_violations.values()) and free_violations == 0


def compare(actual, ref, field):
    actual = np.asarray(actual)
    ref = np.asarray(ref)
    require(actual.shape == ref.shape and actual.size and np.isfinite(actual).all()
            and np.isfinite(ref).all(), f"Invalid response coverage or non-finite {field}")
    error = np.abs(actual - ref)
    ref_abs = np.abs(ref)
    floor = FIELDS[field][1]
    cutoff = 1e-3 * float(ref_abs.max()) if field == "n" else None
    near = ref_abs <= cutoff if field == "n" else np.zeros(ref.shape, dtype=bool)
    threshold = np.maximum(floor, 0.01 * ref_abs)
    threshold[near] = floor
    used = (~near) & (ref_abs > 0)
    relative = error[used] / ref_abs[used]
    info = {
        "units": FIELDS[field][0], "count": error.size, "max_abs": float(error.max()),
        "median_abs": float(np.median(error)), "p95_abs": float(np.quantile(error, .95)),
        "violations": int(np.count_nonzero(error > threshold)),
        "max_over_tolerance": float(np.max(error / threshold)),
        "relative_max_excluding_zero_and_near_zero": float(relative.max()) if relative.size else None,
        "near_zero_axis": {
            "cutoff_kN": cutoff, "count": int(near.sum()),
            "max_abs_kN": float(error[near].max()) if near.any() else None,
            "median_abs_kN": float(np.median(error[near])) if near.any() else None,
        } if field == "n" else None,
    }
    return info, error.ravel().tolist()


def pair_results(actual, ref, fixed):
    values = {}
    for field in FIELDS:
        x, y = actual[field], ref[field]
        if field == "r":
            x = x.ravel()[fixed]
            y = y.ravel()[fixed]
        values[field] = compare(x, y, field)
    return values


def combo_loads(record, case):
    terms = (term for entry, c in zip(record["physics"]["basis"], case["coefficients"])
             for term in a3a.raw_terms(entry, c))
    return a3a.aggregate_loads(terms)


def sparse_results(op, force):
    result = op.response(np.asarray(force, dtype=np.float64), op.factor())
    return {"u": result["displacement"].reshape(len(op.xyz), 3, -1)*1000,
            "n": result["axial"]/1000,
            "r": result["reaction"].reshape(len(op.xyz), 3, -1)/1000}


def balance(op, f, reaction):
    ext = f.reshape(-1, 3)/1000
    net = ext + reaction
    moment_res = np.cross(op.xyz, net).sum(axis=0)
    return {"force_kN": float(np.linalg.norm(net.sum(axis=0))),
            "moment_kN_m": float(np.linalg.norm(moment_res))}


def python_run(sample):
    record = sample.record
    op = SparseTruss(record)
    basis = np.column_stack([op.force(a3a.raw_terms(c)) for c in record["physics"]["basis"]])
    combos = record["physics"]["combinations"]
    combo_vectors = np.column_stack([
        op.force(a3a.raw_terms({"loads": combo_loads(record, c)})) for c in combos
    ])
    coeffs = np.array([c["coefficients"] for c in combos])
    require(np.allclose(combo_vectors, basis @ coeffs.T, atol=1e-11, rtol=1e-14),
            "Shared-node preaggregation disagrees with independent basis-vector sum")
    outputs = sparse_results(op, np.column_stack([basis, combo_vectors]))
    c3 = [i for i, c in enumerate(combos) if c["id"] == "C3"]
    require(len(c3) == 1, "Missing paired C3")
    i = c3[0]
    independent = sparse_results(SparseTruss(record), combo_vectors[:, i:i+1])
    stacked_difference = {
        field: float(np.max(np.abs(independent[field][..., 0] -
                                   (outputs[field][..., :4] @ coeffs[i]))))
        for field in FIELDS
    }
    require(max(stacked_difference.values()) < 1e-9, "Independent C3 assembly disagrees with superposition")
    return op, basis, combo_vectors, outputs, stacked_difference


def apdl_model_metadata(sample, op, basis, combo_vectors, combo_id="C3"):
    path = sample.folder / "model.dat"
    coords, area, sections = {}, {}, []
    properties, restraints = {}, set()
    f = np.zeros_like(op.xyz)
    picks = []
    real = None
    has_link8 = False
    allowed = {"/PREP7", "ET", "R", "N", "UIMP", "FLST", "FITEM", "REAL", "E",
               "D", "F", "TYPE", "MAT", "ESYS", "TSHAP"}
    for line in path.read_text(encoding="ascii").splitlines():
        if not line.strip():
            continue
        command, *args = [s.strip() for s in line.split(",")]
        require(command in allowed, f"{path.name}: unsupported APDL command {command}")
        if command == "ET":
            require(args == ["1", "LINK8"] and not has_link8, "Unexpected APDL element type")
            has_link8 = True
        elif command == "N":
            n = int(args[0])
            require(n not in coords and len(args) == 4, "Unsupported APDL node card")
            coords[n] = list(map(float, args[1:]))
        elif command == "R":
            k, value, *rest = args
            require(int(k) not in area and all(not x or float(x) == 0 for x in rest),
                    "Unsupported LINK8 real constants or initial strain")
            area[int(k)] = float(value)
        elif command == "UIMP":
            props = {"EX", "GXY", "PRXY", "DENS"}
            require(args[0] == "1" and len(args) == 5 and args[1] in props and
                    args[1] not in properties, "Unsupported APDL material")
            properties[args[1]] = float(args[-1])
        elif command == "FLST":
            picks = []
        elif command == "FITEM":
            require(len(args) == 2 and args[0] == "2" and int(args[1]) > 0, "Unsupported APDL list")
            picks.append(int(args[1]))
        elif command == "REAL":
            real = int(args[0])
        elif command == "E":
            require(args == ["P51X"] and len(picks) == 2 and real in area, "Unsupported APDL member")
            sections.append((picks.copy(), real))
        elif command == "D":
            require(len(picks) == 1 and args[0] == "P51X" and
                    all(not x or x in a3a.DOFS for x in args[1:]), "Unsupported APDL support")
            restraints.update((picks[0], x) for x in args[1:] if x)
        elif command == "F":
            require(len(picks) == 1 and len(args) == 3 and args[0] == "P51X" and args[1] in AXES,
                    "Unsupported APDL external force")
            f[op.rows[picks[0]], AXES[args[1]]] += 1000 * float(args[2])
        else:
            expected = {"TYPE": ["1"], "MAT": ["1"], "ESYS": ["0"], "TSHAP": ["LINE"], "/PREP7": []}
            require(args == expected[command], f"Unsupported {command} state {args}")
    model = sample.record["model"]
    node_ids = [n["id"] for n in model["nodes"]]
    ids = [e["id"] for e in model["members"]]
    require(has_link8 and set(coords) == set(node_ids) and
            len(sections) == len(ids) and ids == list(range(1, len(ids)+1)), "APDL node/member IDs differ")
    require(all(set(member["endpoints"]) == set(slot[0])
                and member["role"] == f"MST_circular_tube_{slot[1]}"
                for member, slot in zip(model["members"], sections)), "APDL topology or section differs")
    require(restraints == {(r["node"], r["dof"]) for r in model["restraints"]},
            "APDL prescribed DOFs differ")
    require(properties.keys() == {"EX", "DENS", "GXY", "PRXY"}, "Missing APDL material property")
    record = deepcopy(sample.record)
    updated = flip_vector_axis([coords[i] for i in node_ids], 1)
    f = flip_vector_axis(f, 1)
    for row, p in zip(record["model"]["nodes"], updated):
        row["xyz_m"] = p.tolist()
    for row, (_, key) in zip(record["model"]["members"], sections):
        row["nominal_area"] = area[key]
        row["nominal_modulus"] = properties["EX"] * 1000
        row["density"] = properties["DENS"] * 1000
        row["poisson"] = properties["PRXY"]
    ci = next(i for i, x in enumerate(sample.record["physics"]["combinations"]) if x["id"] == combo_id)
    g_coeff = sample.record["physics"]["combinations"][ci]["coefficients"][0]
    require(g_coeff == 1.0, f"Paired APDL gravity requires unity SW coefficient for {combo_id}")
    force_error_n = np.max(np.abs(f.ravel() - (combo_vectors[:, ci] - basis[:, 0])))
    require(np.isfinite(updated).all() and np.max(np.abs(updated-op.xyz)) <= 5.01e-5
            and force_error_n <= .02, "Native paired geometry/load differs beyond export precision")
    return record, f.ravel(), float(force_error_n), float(np.max(np.abs(updated-op.xyz)))


def basis_apdl_text(sample):
    deck = (sample.folder/"case03.inp").read_text(encoding="ascii")
    post = deck.index("\n/POST1\n")
    start = deck.index("\nSET,LAST\n", post)
    end = deck.index("\nFINISH\n/EXIT,NOSAV", start)
    body = deck[start+1:end]
    rows = ["/INPUT,model,dat", "FINISH", "/SOLU", "ALLSEL,ALL",
            "ANTYPE,STATIC", "NLGEOM,OFF", "OUTRES,ALL,ALL"]
    for i, case in enumerate(sample.record["physics"]["basis"], 1):
        g = sample.record["static_self_weight"]["effective_acceleration_m_s2"] if i == 1 else 0.0
        rows += ["FDELE,ALL,ALL", f"ACEL,0,0,{-g:.12g}", f"TIME,{i}"]
        if i != 1:
            for node, dof, value in a3a.raw_terms(case):
                force_dof = 'F' + dof[1:]
                native_value = -value if dof == "UZ" else value
                rows.append(f"F,{node},{force_dof},{native_value/1000:.16g}")
        rows.append("SOLVE")
    rows += ["FINISH", "/POST1"]
    for i in range(1, 5):
        block = body.replace("SET,LAST", f"SET,{i},1").replace("case03_", f"basis{i}_")
        if i != 1:
            block = block.replace("ETABLE,AXIAL", "ETABLE,ERAS\nETABLE,AXIAL")
        rows.append(block)
    return "\n".join(rows + ["FINISH", "/EXIT,NOSAV", ""])


def run_job(alias, folder, file, job_name):
    start = perf_counter()
    cwd = alias / folder.parent.name / folder.name
    proc = subprocess.run([str(ANSYS), "-b", "-smp", "-np", "1", "-j", job_name,
                           "-i", file, "-o", "solve.out"], cwd=cwd,
                          env={**os.environ, "TEMP": str(cwd), "TMP": str(cwd)},
                          capture_output=True, timeout=100)
    (folder / "launcher.log").write_bytes(proc.stdout + proc.stderr)
    log = (folder/"solve.out").read_text(encoding="ascii", errors="replace")
    counts = {k.lower(): int(v) for k, v in re.findall(
        r"NUMBER OF (WARNING|ERROR)\s+MESSAGES ENCOUNTERED\s*=\s*(\d+)", log)}
    require(proc.returncode == 0 and counts == {"warning": 0, "error": 0}
            and "ANSYS RUN COMPLETED" in log and re.search(r"Release:\s+2021 R2\s+Build:\s+21.2", log),
            f"MAPDL failed in {folder}: {counts}")
    require("SMALL DEFORMATION ANALYSIS" in log and "LARGE DEFORMATION ANALYSIS" not in log,
            f"MAPDL did not confirm small-deformation kinematics in {folder}")
    return {"warnings": counts["warning"], "errors": counts["error"], "kinematics": "small_deformation",
            "elapsed_s": perf_counter()-start,
            "solve_log": str((folder/"solve.out").relative_to(HERE))}


def read_apdl_table(path, ids, num_cols):
    table = np.loadtxt(path, delimiter=",", ndmin=2)
    require(table.shape == (len(ids), num_cols+1) and np.isfinite(table).all()
            and np.array_equal(table[:, 0], ids), f"Missing, repeated, disordered, or non-finite APDL IDs in {path}")
    return table[:, 1:]


def apdl_output(folder, prefix, node_ids, element_ids):
    node = read_apdl_table(folder/f"{prefix}_nodes.csv", node_ids, 6)
    axial = read_apdl_table(folder/f"{prefix}_elements.csv", element_ids, 1)
    return {"u": flip_vector_axis(node[:, :3]*1000, 1), "n": axial[:, 0],
            "r": flip_vector_axis(node[:, 3:], 1)}


def apdl_run(root, alias, sample):
    start = perf_counter()
    path = root/sample.folder.name
    path.mkdir()
    for name in ("basis", "combo"):
        target = path/name
        target.mkdir()
        (target/"model.dat").write_bytes((sample.folder/"model.dat").read_bytes())
    (path/"combo/case03.inp").write_bytes((sample.folder/"case03.inp").read_bytes())
    (path/"basis/basis.inp").write_text(basis_apdl_text(sample), encoding="ascii")
    timing = {"deck_staging_s": perf_counter() - start}
    timing["basis"] = run_job(alias, path/"basis", "basis.inp", "basis")
    timing["combo"] = run_job(alias, path/"combo", "case03.inp", "case03")
    read_start = perf_counter()
    ids = [x["id"] for x in sample.record["model"]["nodes"]]
    elem = [x["id"] for x in sample.record["model"]["members"]]
    rows = {tag: apdl_output(path/"basis", f"basis{i}", ids, elem)
            for i, tag in enumerate(BASIS_IDS, 1)}
    rows["C3"] = apdl_output(path/"combo", "case03", ids, elem)
    timing["read_results_s"] = perf_counter()-read_start
    return rows, timing


def mst_native_print(sample, op, python_values, apdl_values, ids):
    result = {}
    for j, name in enumerate(ids):
        result[name] = {}
        for field in ("u", "n"):
            printed = sample.native_printed[field][..., j]
            high = sample.high[field][..., j]
            steps = sample.native_print_steps[field][..., j]
            delta = printed - high
            check_displayed(high, printed, steps, f"{sample.folder.name} {name} {field}", margin=5e-6)
            gate, _ = compare(printed, python_values[field][..., j], field)
            result[name][field] = {
                "print_step_min": float(steps.min()), "print_step_max": float(steps.max()), "max_abs_to_grd": float(np.max(np.abs(delta))),
                "median_abs_to_grd": float(np.median(np.abs(delta))),
                "rounds_away_from_zero_count": int(np.count_nonzero(np.abs(printed) > np.abs(high)+1e-7)),
                "printed_vs_python_gate": gate,
            }
            if name in apdl_values:
                result[name][field]["printed_vs_apdl_gate"] = compare(printed, apdl_values[name][field], field)[0]
    direct_reactions, direct_reactions_python = [], []
    combo_map = {case: j for j, case in enumerate(ids)}
    for (node, tag), (values, steps) in sample.native_reactions.items():
        row = op.rows[node]
        index = [combo_map["SW"], combo_map["G_roof"]] if tag == "G" else [combo_map[tag]]
        native = sample.high["r"][row][:, index].sum(axis=-1)
        python = python_values["r"][row][:, index].sum(axis=-1)
        check_displayed(native, values, steps, f"{sample.folder.name} native reaction {tag}/{node}", margin=5e-6)
        direct_reactions.extend(abs(native-values))
        direct_reactions_python.extend(abs(python-values))
    envelope_reactions, envelope_python, envelope_apdl = [], [], []
    for node, tag, values, steps in sample.envelope:
        j = combo_map[tag]
        high = sample.high["r"][op.rows[node], :, j]
        check_displayed(high, values, steps, f"{sample.folder.name} native envelope {tag}/{node}", margin=5e-6)
        envelope_reactions.extend(abs(high-values))
        envelope_python.extend(abs(python_values["r"][op.rows[node], :, j]-values))
        if tag in apdl_values:
            envelope_apdl.extend(abs(apdl_values[tag]["r"][op.rows[node], :]-values))
    return result, {"single_native_rows": len(sample.native_reactions),
                    "envelope_native_rows": len(sample.envelope),
                    "C3_envelope_unique_supports": len({n for n, key, _, _ in sample.envelope if key == "C3"}),
                    "C3_grd_reconstructed_supports": len({r["node"] for r in sample.record["model"]["restraints"]}),
                    "max_native_single_to_grd_kN": float(max(direct_reactions)),
                    "max_native_envelope_to_grd_kN": float(max(envelope_reactions)),
                    "max_native_single_to_python_kN": float(max(direct_reactions_python)),
                    "max_native_envelope_to_python_kN": float(max(envelope_python)),
                    "max_native_C3_envelope_to_apdl_kN": float(max(envelope_apdl)) if envelope_apdl else None}


def diagnostic(sample, op, basis, native_record, native_force, apdl_response, fixed, c3_idx):
    g = sample.record["static_self_weight"]["effective_acceleration_m_s2"]
    target = sample.high["r"][:, 2, 0].sum()
    bare = sparse_results(op, basis[:, 0:1]*(9.8/g))
    bare_error = pair_results({field: bare[field][..., 0] for field in FIELDS},
                              {field: sample.high[field][..., 0] for field in FIELDS}, fixed)
    native_op = SparseTruss(native_record)
    force = native_force.copy()
    np.add.at(force.reshape(-1, 3)[:, 2], native_op.ends.ravel(),
              np.repeat(-.5*g*native_op.mass, 2))
    source_coord_record = deepcopy(native_record)
    for row, source in zip(source_coord_record["model"]["nodes"], sample.record["model"]["nodes"]):
        row["xyz_m"] = source["xyz_m"]
    coord_op = SparseTruss(source_coord_record)
    corrected_force = native_force.copy()
    np.add.at(corrected_force.reshape(-1, 3)[:, 2], coord_op.ends.ravel(),
              np.repeat(-.5*g*coord_op.mass, 2))
    native_response = {k: v[..., 0] for k, v in sparse_results(native_op, force[:, None]).items()}
    corrected_response = {k: v[..., 0] for k, v in
                          sparse_results(coord_op, corrected_force[:, None]).items()}
    native_delta = pair_results(apdl_response, native_response, fixed)
    coords_delta = pair_results(native_response, corrected_response, fixed)
    return {
        "selfweight_effective_m_s2_from_grd_balance": float(target*1000/op.mass.sum()),
        "selfweight_default_9p8_kN": float(op.mass.sum()*9.8/1000),
        "selfweight_MST_kN": float(target), "selfweight_case03_inp_m_s2": g,
        "bare_9p8_SW_error": {k: item[0] for k, item in bare_error.items()},
        "G_roof_sum_kN": (basis[:, 1].reshape(-1, 3).sum(axis=0)/1000).tolist(),
        "fixed_dofs": len(op.fixed),
        "mst_fixed_displacement_max_mm": float(np.max(np.abs(
            sample.high["u"].reshape(op.ndof, -1)[fixed]))),
        "mst_free_reaction_max_kN": float(np.max(np.abs(
            sample.high["r"].reshape(op.ndof, -1)[op.free]))),
        "mst_C3_support_Rz_min_max_kN": [
            float(sample.high["r"][sorted({int(i)//3 for i in fixed if i % 3 == 2}), 2, c3_idx].min()),
            float(sample.high["r"][sorted({int(i)//3 for i in fixed if i % 3 == 2}), 2, c3_idx].max()),
        ],
        "mst_W1_support_Rz_min_max_kN": [
            float(sample.high["r"][sorted({int(i)//3 for i in fixed if i % 3 == 2}), 2, 3].min()),
            float(sample.high["r"][sorted({int(i)//3 for i in fixed if i % 3 == 2}), 2, 3].max()),
        ],
        "C3_apdl_vs_python_same_apdl_geometry_area_load": {k: v[0] for k, v in native_delta.items()},
        "C3_python_only_swap_native_apdl_to_full_geometry": {k: v[0] for k, v in coords_delta.items()},
    }


def compare_sample(sample, root, alias, pool):
    start = perf_counter()
    op, basis, combos, out, stacked = python_run(sample)
    timings = {"python_fe_s": perf_counter()-start}
    native_record, native_force, loads_error, coord_error = apdl_model_metadata(sample, op, basis, combos)
    apdl, timings["apdl"] = apdl_run(root, alias, sample)
    start = perf_counter()
    ids = (*BASIS_IDS, *(row["id"] for row in sample.record["physics"]["combinations"]))
    printed, reaction_print = mst_native_print(sample, op, out, apdl, ids)
    results = {}
    physical = {}
    free_checks = {}
    for j, case in enumerate(ids):
        mst = {key: values[..., j] for key, values in sample.high.items()}
        python = {key: values[..., j] for key, values in out.items()}
        comparisons = {"mst_vs_python": pair_results(mst, python, op.fixed)}
        if case in apdl:
            comparisons.update(mst_vs_apdl=pair_results(mst, apdl[case], op.fixed),
                               apdl_vs_python=pair_results(apdl[case], python, op.fixed))
        results[case] = {}
        for tag, fields in comparisons.items():
            results[case][tag] = {k: stats for k, (stats, _) in fields.items()}
            for k, (_, values) in fields.items():
                pool[tag][k].extend(values)
        f = basis[:, j] if j < 4 else combos[:, j-4]
        physical[case] = {"mst_grd": balance(op, f, mst["r"]), "python": balance(op, f, python["r"])}
        free_checks[case] = free_reaction_gate(op, f, mst["r"])
    d = diagnostic(sample, op, basis, native_record, native_force, apdl["C3"], op.fixed, ids.index("C3"))
    require(all(np.max(np.abs(a["r"].ravel()[op.free])) < 1e-9 for a in apdl.values()),
            "MAPDL has a spurious free DOF reaction")
    d.update(native_coordinate_max_difference_m=coord_error, C3_nodal_force_export_difference_N=loads_error)
    c3 = next(r for r in sample.record["physics"]["combinations"] if r["id"] == "C3")
    counts = {}
    for entry in sample.record["physics"]["basis"]:
        for node, dof, _ in a3a.raw_terms(entry):
            counts[(node, dof)] = counts.get((node, dof), 0)+1
    d["C3_shared_dof_count"] = sum(num > 1 for num in counts.values())
    d["C3_presummed_nonzero_dof_count"] = len(combo_loads(sample.record, c3))
    timings["diagnosis_s"] = perf_counter()-start
    return {"case_id": sample.folder.name, "case_results": results, "physical_balance": physical,
            "mst_free_reaction_by_case": free_checks,
            "mst_direct_text": printed, "mst_native_reaction_coverage": reaction_print,
            "diagnoses": d, "python_C3_independent_vs_superposition": stacked,
            "timings_s": timings}


def main():
    require(os.environ.get("PYTHONUTF8") is None and
            all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
            "Run with single-thread environment and PYTHONUTF8 cleared")
    t0 = perf_counter()
    inventory = json.loads((HERE/"input_inventory.json").read_text(encoding="utf-8"))
    baseline = {k: v["sha256"] for k, v in inventory["files"].items()}
    require(input_snapshot() == baseline, "Source files differ from read-only inventory")
    samples = []
    neutral_dir = HERE/"neutral"
    neutral_dir.mkdir(exist_ok=True)
    for case in SELECTED:
        start = perf_counter()
        sample = read_sample(INPUT/case)
        parse_s = perf_counter()-start
        start = perf_counter()
        text = round_trip(sample.record)
        (neutral_dir/f"{case}.json").write_text(text, encoding="utf-8")
        samples.append((sample, {"parse_and_validate_s": parse_s, "neutral_round_trip_and_write_s": perf_counter()-start}))
    (neutral_dir/"schema.json").write_text(a3a.json_payload(SCHEMA), encoding="utf-8")
    SCRATCH.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="v2_", dir=SCRATCH))
    pool = {pair: {key: [] for key in FIELDS} for pair in PAIR}
    results = []
    with ascii_scratch(run) as letter:
        for sample, stage in samples:
            result = compare_sample(sample, run, letter, pool)
            result["timings_s"].update(stage)
            result["neutral_json_round_trip_max_numeric_difference"] = 0.0
            results.append(result)
    aggregates = {pair: {field: {"max_abs": max(values), "median_abs": median(values),
                                "p95_abs": float(np.quantile(values, .95)), "p99_abs": float(np.quantile(values, .99)),
                                "count": len(values), "units": FIELDS[field][0]}
                         for field, values in by_field.items()} for pair, by_field in pool.items()}
    violations = {pair: sum(stats["violations"] for x in results for case in x["case_results"].values()
                            if pair in case for stats in case[pair].values()) for pair in PAIR}
    free_violations = sum(row["violations"] for x in results for row in x["mst_free_reaction_by_case"].values())
    printed_violations = sum(d["printed_vs_python_gate"]["violations"] for x in results
                             for fields in x["mst_direct_text"].values() for d in fields.values())
    printed_apdl_violations = sum(d["printed_vs_apdl_gate"]["violations"] for x in results
                                  for fields in x["mst_direct_text"].values() for d in fields.values()
                                  if "printed_vs_apdl_gate" in d)
    start = perf_counter()
    clean = input_snapshot() == baseline
    require(clean, "Source files changed during P1-A3b")
    inventory["timings_s"]["verify_hashes_after"] = perf_counter()-start
    output = {
        "task": "P1-A3b", "input": "Phase_1/MST_ref_data_v2",
        "environment": {"python": sys.executable, "python_version": platform.python_version(),
                        "os": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
                        "ansys": str(ANSYS), "ansys_version": "2021 R2 21.2",
                        "PYTHONUTF8": os.environ.get("PYTHONUTF8"), "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
                        "OPENBLAS_NUM_THREADS": os.environ["OPENBLAS_NUM_THREADS"]},
        "method": {"A3a_schema": "A3a-derived profile with 4 MST basis IDs and variable real combinations",
                   "A3a_solver": "verify_multiload_three_way.SparseTruss",
                   "coordinate_system": "right-handed, +Z up",
                   "MST_basics": "original GRD float32", "MST_high_precision_combos": "GRD basis linear reconstruction",
                   "MST_direct_combos": "rounded native model.log and reaction envelope",
                   "APDL_basics": "paired native geometry + replaced loads, one direct solve per basis",
                   "APDL_C3": "original paired model.dat and case03.inp", "near_zero_axis_threshold": "1e-3 times peak per case/reference"},
        "inventory": inventory, "selected": list(SELECTED), "samples": results,
        "three_way_aggregated": aggregates,
        "gate": {"reference": "paired reference fields", "relative_tolerance": 0.01,
                 "displacement_floor_mm": 0.02, "force_floor_kN": 0.05,
                 "numerical_pass_high_precision": numerical_pass(violations, free_violations),
                 "high_precision_violations": violations, "mst_free_reaction_violations": free_violations,
                 "mst_free_reaction_abs_floor_kN": FREE_REACTION_ABS_KN,
                 "mst_free_reaction_relative_to_peak_applied_component": FREE_REACTION_LOAD_REL,
                 "direct_print_displacement_axial_violations": printed_violations,
                 "direct_print_displacement_axial_violations_vs_apdl": printed_apdl_violations,
                 "native_print_alone_ready_for_batch": False},
        "input_sha256_unchanged": clean, "apdl_run": str(run.relative_to(HERE)),
        "tests": {"status": "awaiting_pytest"},
        "total_reconciliation_wall_s": perf_counter()-t0,
    }
    (HERE/"metrics.json").write_text(a3a.json_payload(output), encoding="utf-8")
    print(json.dumps({"gate": output["gate"], "time_seconds": output["total_reconciliation_wall_s"],
                      "run": output["apdl_run"]}))


if __name__ == "__main__":
    main()
