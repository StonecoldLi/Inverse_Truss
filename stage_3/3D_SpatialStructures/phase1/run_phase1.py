"""Execute Phase 1 MAPDL benchmarks and write independently audited data."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from apdl import run_case
from benchmarks import Case, WORKSPACE, archive_table, benchmark_cases, refine_beams, transform_model
from physics import AxialFE, balance_errors, mixed_ritz_frequencies, mixed_static, relative_error
from usrp import decode_case, decode_model, encode_case, input_view, verify_reference

DEFAULT_ANSYS = Path("D:/Program Files/ANSYS Inc/v212/ansys/bin/winx64/ANSYS212.exe")
REFERENCE_2D = WORKSPACE / "2D_Truss" / "stage2_physics"
CARTESIAN_ROTATION = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
SHIFT = np.array([0.35, -0.73, 1.25])


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def require_metrics(data, tolerance, case_id):
    failed = {key: value for key, value in data.items()
              if not np.isfinite(value) or value > tolerance}
    if failed:
        raise ValueError(f"{case_id} failed {tolerance:g} tolerance: {failed}")


def group_mode_error(expected_hz, reference, actual, count):
    """Compare modal subspaces in clusters, including sign-free comparison for simple modes."""
    groups = np.split(np.arange(count),
                      np.flatnonzero(np.diff(expected_hz[:count]) > 1e-6 * expected_hz[:count-1]) + 1)
    if count < len(expected_hz) and expected_hz[count] - expected_hz[count-1] <= 1e-6 * expected_hz[count-1]:
        raise ValueError("Requested mode count cuts through a repeated modal cluster")
    errors = []
    for group in groups:
        solution, _ = np.linalg.qr(actual[:, group])
        target, _ = np.linalg.qr(reference[:, group])
        errors.append(float(np.linalg.norm(solution - target @ (target.T @ solution), ord=2)))
    return max(errors)


def modal_audit(case, fe, measured):
    frequency, phi = fe.modal()
    count = case.model.n_modes
    actual = measured["modes_u"].reshape(count, -1).T
    dynamic_lhs = fe.free.T @ (fe.stiffness @ actual)
    dynamic_rhs = fe.free.T @ (fe.mass @ actual) * (2 * np.pi * measured["frequencies"])**2
    residual = np.linalg.norm(dynamic_lhs - dynamic_rhs, axis=0) / np.linalg.norm(dynamic_rhs, axis=0)
    return {
        "frequency_max_relative": float(np.max(np.abs(measured["frequencies"] / frequency[:count] - 1))),
        "mode_subspace_max_sine": group_mode_error(frequency, phi, actual, count),
        "eigen_residual_max": float(np.max(residual)),
        "mass_orthogonality_max_abs": float(np.max(np.abs(actual.T @ fe.mass @ actual - np.eye(count)))),
    }


def planar_audit(case, fe, parsed):
    sys.path.insert(0, str(REFERENCE_2D))
    from truss_fe import TrussFE

    archived = archive_table(case.archive_id, "node_response.txt")
    members = archive_table(case.archive_id, "element_response.txt")
    modal = archive_table(case.archive_id, "modal_summary.txt")
    nodes = np.column_stack([archived[key] for key in ("x", "z")])
    elements = np.column_stack([members[key] for key in ("element_id", "node_i", "node_j", "length", "area", "E")])
    formula_2d = TrussFE(nodes, elements, archived["node_id"])
    bc = np.column_stack([archived[key] for key in ("bc_ux", "bc_uz")])
    forces = np.column_stack([archived[key] for key in ("load_fx", "load_fz")])
    static = formula_2d.solve_static(bc, forces)
    modal_2d = formula_2d.solve_modal(bc, n_modes=case.model.n_modes)
    response = parsed["static"]["archive"]
    reference_3d = fe.static(case.model.loads[0])
    return {
        "python_3d_vs_2d_displacement": relative_error(reference_3d[0][:, (0, 2)], static["u"]),
        "python_3d_vs_2d_frequency": relative_error(fe.modal()[0][:case.model.n_modes], modal_2d["freq_hz"]),
        "apdl_vs_archive_displacement": relative_error(response["displacements"][:, (0, 2)],
            np.column_stack([archived["disp_ux"], archived["disp_uz"]])),
        "apdl_vs_archive_axial": relative_error(response["element_forces"][:, 0], members["axial_force"]),
        "apdl_vs_archive_frequency": relative_error(parsed["frequencies"], modal["frequency_hz"]),
        "inactive_uy_max_abs_m": float(np.max(np.abs(response["displacements"][:, 1]))),
    }


def static_audit(case, response, load, fe):
    model = case.model
    moments = np.zeros((len(model.nodes), 3))
    if fe is not None:
        u, reactions, axial = fe.static(load)
        errors = {"displacements_relative": relative_error(response["displacements"], u),
                  "reactions_relative": relative_error(response["reactions"], reactions),
                  "axial_force_relative": relative_error(response["element_forces"][:, 0], axial)}
    else:
        analytic = mixed_static(case, load)
        u = np.array([analytic["translations"][node] for node in model.nodes])
        rotations = np.array([analytic["rotations"][node] for node in sorted(model.beam_nodes)])
        section_forces = np.array([
            [analytic["beam_axial"], *analytic["beam_moments"][element.nodes[0]]]
            if element.beam else [analytic["axial_force"], 0., 0., 0.]
            for element in model.elements
        ])
        errors = {
            "displacements_relative": relative_error(response["displacements"], u),
            "rotations_relative": relative_error(response["rotations"], rotations),
            "axial_force_relative": relative_error(response["element_forces"][:, 0], section_forces[:, 0]),
            "beam_moment_relative": relative_error(response["element_forces"][:, 1:], section_forces[:, 1:]),
        }
        node_list = list(model.nodes)
        moments[[node_list.index(node) for node in sorted(model.beam_nodes)]] = response["reaction_moments"]
    errors["force_balance"], errors["moment_balance"] = balance_errors(model, load, response["reactions"], moments)
    return errors


def audit_case(case, parsed):
    model = case.model
    axial = None if model.beam_nodes else AxialFE(case)
    errors = {load.id: static_audit(case, parsed["static"][load.id], load, axial)
              for load in model.loads}
    for load_id, row in errors.items():
        require_metrics(row, 1e-5, f"{case.id}/{load_id}")
    checks = {
        "family": model.family, "mother_geometry": model.id, "nodes": len(model.nodes),
        "physical_members": len({element.member_id for element in model.elements}),
        "elements": len(model.elements), "static": errors, "modes_exported": len(parsed["frequencies"]),
        "frequencies_hz": parsed["frequencies"].tolist(), "solver_messages": parsed["solver_messages"],
    }
    if axial is not None:
        checks.update({"mechanisms_after_restraint": axial.mechanisms,
                       "redundancy_after_restraint": axial.redundancy,
                       "internal_self_stress": axial.internal_self_stress,
                       "modal": modal_audit(case, axial, parsed)})
        require_metrics(checks["modal"], 1e-5, case.id)
    else:
        count = model.n_modes
        reference = mixed_ritz_frequencies(case, order=18)[:count]
        check_convergence = mixed_ritz_frequencies(case, order=14)[:count]
        require_metrics({"ritz_order_convergence": relative_error(check_convergence, reference)}, 1e-6, case.id)
        relative = np.abs(parsed["frequencies"] / reference - 1)
        n_verified = count if case.id.startswith("mixed_refined_") else 3
        require_metrics({"verified_frequency_max_relative": float(relative[:n_verified].max())}, 0.005, case.id)
        checks["independent_mixed_modal"] = {
            "reference": "continuous Timoshenko beam Ritz order 18 with consistent tip bar mass",
            "ritz_frequencies_hz": reference.tolist(), "mode_by_order_relative_error": relative.tolist(),
            "verified_first_modes": n_verified, "verified_frequency_max_relative": float(relative[:n_verified].max()),
            "tolerance": 0.005,
        }
    if case.archive_id is not None:
        checks["planar_regression"] = planar_audit(case, axial, parsed)
        require_metrics(checks["planar_regression"], 1e-10, case.id)
    if case.id == "tetrahedron" and axial.internal_self_stress != 0:
        raise ValueError("The tetrahedron should have no self stress")
    if case.id == "redundant_cell" and axial.internal_self_stress < 1:
        raise ValueError("The redundant cell has no internal redundancy")
    return checks


def transformed_benchmark(original):
    model = transform_model(original.model, CARTESIAN_ROTATION, SHIFT)
    # Also reverse beam/bar I–J ordering. The local z hint travels with the frame.
    reversed_elements = tuple(replace(element, nodes=element.nodes[::-1]) for element in model.elements)
    return replace(original, id="mixed_transformed",
                   model=replace(model, elements=reversed_elements))


def audit_transform(original, derived):
    rotation = CARTESIAN_ROTATION
    checks = {}
    for load_id, expected in original["static"].items():
        actual = derived["static"][load_id]
        checks[load_id] = {key: relative_error(actual[key], expected[key] @ rotation.T)
                           for key in ("displacements", "rotations", "reactions", "reaction_moments")}
        require_metrics(checks[load_id], 1e-5, f"mixed_transformed/{load_id}")
    frequency_error = relative_error(derived["frequencies"], original["frequencies"])
    require_metrics({"frequency_relative": frequency_error}, 1e-5, "mixed_transformed")
    return {"static": checks, "frequency_relative": frequency_error,
            "transformation": "proper 90 degree rotation, translation and I-J reversal",
            "statistical_unit": "same mother geometry as mixed_healthy"}


def damage_signals(cases, data):
    """Verify nonzero paired response changes and compare numerical residual against the signal."""
    by_id = {case.id: case for case in cases}
    rows = {}
    for case in cases:
        if not case.healthy_reference:
            continue
        healthy = by_id[case.healthy_reference]
        ratios = {}
        axial = None if case.model.beam_nodes else AxialFE(case)
        for load in case.model.loads:
            actual = data[case.id]["static"][load.id]["displacements"]
            baseline = data[healthy.id]["static"][load.id]["displacements"]
            if axial is not None:
                expected = axial.static(load)[0]
            else:
                u = mixed_static(case, load)["translations"]
                expected = np.array([u[node] for node in case.model.nodes])
            signal = float(np.linalg.norm(actual - baseline))
            ratio = float(np.linalg.norm(actual - expected) / max(signal, 1e-30))
            ratios[load.id] = {"damage_signal_l2_m": signal, "numerical_error_to_signal": ratio}
            if signal <= 1e-12 or ratio > 0.01:
                raise ValueError(f"{case.id}/{load.id}: damaged response not demonstrated, or residual too large")
        rows[case.id] = ratios
    return rows


def mixed_candidate_smoke(record):
    """Small exact-physics candidate interface check using only the detached input view."""
    view = input_view(record)
    model = decode_model(view["model"])
    loads = {load.id: load for load in model.loads}
    used_channels = {}
    for row in view["observations"]["static"]:
        used_channels[row["load_case_id"]] = [
            channel for channel in row["channels"]
            if channel["status"] == "observed" and channel["quantity"] == "translation"
        ]
    candidates = [{}, *({element.member_id: ratio} for element in model.elements if not element.beam
                         for ratio in (0.10, 0.20, 0.30, 0.40))]
    ranked = []
    for losses in candidates:
        trial = Case("trial", model, losses, "nominal" if losses else None)
        expected, measured = [], []
        for load_id, channels in used_channels.items():
            u = mixed_static(trial, loads[load_id])["translations"]
            for channel in channels:
                expected.append(float(np.dot(u[channel["node"]], channel["axis"])))
                measured.append(channel["value"])
        ranked.append({"section_loss_by_member": losses,
                       "relative_residual": relative_error(np.array(expected), np.array(measured))})
    return sorted(ranked, key=lambda item: item["relative_residual"])


def run(args):
    ansys = args.ansys.resolve(strict=True)
    output = args.output.resolve()
    cases = benchmark_cases()
    transformed = transformed_benchmark(next(case for case in cases if case.id == "mixed_healthy"))
    refined = tuple(refine_beams(case, subdivisions=6) for case in cases if case.model.beam_nodes)
    cases = (*cases, transformed, *refined)
    output.mkdir(parents=True, exist_ok=args.reuse_raw)
    manifest_file = output / "verification.json"
    if args.reuse_raw and manifest_file.is_file():
        previous = json.loads(manifest_file.read_text(encoding="utf-8"))
        if previous["solver_executable"] != str(ansys):
            raise ValueError("Reusing raw results requires the original MAPDL executable path")
    manifest = {"phase": 1, "solver_executable": str(ansys), "purpose": "verified_simulation_benchmarks",
                "status": "running", "cases": {}}
    data = {}
    records = {}
    try:
        for case in cases:
            destination = output / case.id / "apdl"
            reusing = args.reuse_raw and destination.is_dir()
            print(f"{'Rechecking' if reusing else 'Running MAPDL'} {case.id}", flush=True)
            nominal = decode_case(encode_case(case))
            parsed = run_case(nominal, ansys, destination, args.scratch, args.reuse_raw)
            record = encode_case(nominal, parsed)
            record["audit_view"]["raw_directory"] = "apdl"
            if case.id.startswith("mixed_refined_"):
                record["audit_view"]["derived_from"] = case.id.replace("mixed_refined_", "mixed_")
            if case.id == "mixed_transformed":
                record["audit_view"]["derived_from"] = "mixed_healthy"
                check = audit_transform(data["mixed_healthy"], parsed)
                check.update({"family": case.model.family, "modes_exported": len(parsed["frequencies"]),
                              "solver_messages": parsed["solver_messages"]})
            else:
                check = audit_case(nominal, parsed)
            if case.healthy_reference:
                verify_reference(record, records[case.healthy_reference])
            saved = output / case.id / "usrp.json"
            save_json(saved, record)
            roundtrip = json.loads(saved.read_text(encoding="utf-8"))
            if encode_case(decode_case(roundtrip))["input_view"]["model"] != input_view(record)["model"]:
                raise ValueError(f"USRP model roundtrip failed for {case.id}")
            manifest["cases"][case.id] = check
            records[case.id], data[case.id] = record, parsed
            save_json(manifest_file, manifest)
            print(f"Passed {case.id}", flush=True)
        manifest["damage_signals"] = damage_signals(cases, data)
        candidate_checks = {key: mixed_candidate_smoke(records[key]) for key in
                            ("mixed_refined_healthy", "mixed_refined_damaged")}
        for key, ranked in candidate_checks.items():
            expected = next(case.area_losses for case in refined if case.id == key)
            if ranked[0]["section_loss_by_member"] != expected:
                raise ValueError(f"Mixed candidate interface failed for {key}")
        manifest["mixed_candidate_smoke"] = candidate_checks
    except Exception as error:
        manifest.update({"status": "failed", "failure": str(error)})
        save_json(manifest_file, manifest)
        raise
    manifest["status"] = "passed"
    save_json(manifest_file, manifest)
    print(manifest_file, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ansys", type=Path, default=DEFAULT_ANSYS)
    parser.add_argument("--output", type=Path, required=True, help="new directory for raw and verified results")
    parser.add_argument("--scratch", type=Path, help="optional existing ASCII scratch directory")
    parser.add_argument("--reuse-raw", action="store_true", help="recheck matching archived decks and run missing cases")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
