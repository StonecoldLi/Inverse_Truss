"""P1-A4 static FE gate and common dimensional residuals."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
A3 = HERE.parent / "p1_a3a_multiload_schema"
A1 = HERE.parent / "p1_a1_sensitivity"
sys.path[:0] = [str(A3), str(A1)]

from verify_multiload_three_way import SparseTruss, apdl, combo_terms, response_errors
from neutral_load_combo_schema import (
    BASIS, DOFS, G, MECHANISMS, SCHEMA, VERSION, aggregate_loads, combinations, geometry_id,
    json_payload, load_id, state_from, validate,
)
import numpy as np

LIMIT = 1e-10
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
PYTHON = Path("D:/anaconda/envs/truss/python.exe")
RESIDUALS = ("fixed_u_l2_m", "free_equilibrium", "support_reaction", "axial_constitutive")
FIELDS = ("displacement", "axial", "reaction")


def require_environment():
    if Path(sys.executable).resolve() != PYTHON.resolve() or "PYTHONUTF8" in os.environ:
        raise RuntimeError("Use the locked truss interpreter with PYTHONUTF8 cleared")
    if not sys.dont_write_bytecode or any(os.environ.get(key) != "1" for key in THREADS):
        raise RuntimeError("Use -B and set all thread counts to one")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(json_payload(data).encode("utf-8"))
    temporary.replace(path)


def normalize_load(load):
    """Zero-preserving positive homogeneity without an epsilon clamp on nonzero loads."""
    scale = load.norm(dim=(-2, -1), keepdim=True)
    return load / scale.masked_fill(scale == 0, 1.0), scale


def load_vector(op, record, combo_id):
    row, = (row for row in record["physics"]["combinations"] if row["id"] == combo_id)
    return op.force(combo_terms(record, row))


def independent_recovery(op, force, displacement):
    """Recover local forces directly from endpoint kinematics, without assembled K or B."""
    a, b = op.ends.T
    unit = (op.xyz[b] - op.xyz[a]) / op.length[:, None]
    displacement = displacement.reshape(-1, 3)
    axial = op.ea_over_l * np.einsum("ij,ij->i", displacement[b] - displacement[a], unit)
    internal = np.zeros_like(displacement)
    nodal = axial[:, None] * unit
    np.add.at(internal, a, -nodal)
    np.add.at(internal, b, nodal)
    return axial, internal.ravel() - force


def residuals(op, force, prediction, exact_axial):
    u, n, r = (prediction[key] for key in FIELDS)
    ku_minus_f = op.k @ u - force
    fixed, free = op.fixed, op.free
    return dict(zip(RESIDUALS, map(float, (
        np.linalg.norm(u[fixed]),
        np.linalg.norm(ku_minus_f[free]) / max(np.linalg.norm(force[free]), 1e-12),
        np.linalg.norm((r - ku_minus_f)[fixed]) / max(np.linalg.norm(ku_minus_f[fixed]), 1.0),
        np.linalg.norm(n - op.ea_over_l * (op.b @ u)) / max(np.linalg.norm(exact_axial), 1e-6),
    )), strict=True))


def exact_response(op, force, factor=None):
    if factor is None:
        factor = op.factor()
    sol = op.response(force[:, None], factor)
    u = sol["displacement"][:, 0]
    n, reaction = independent_recovery(op, force, u)
    reaction[op.free] = 0.0
    return dict(zip(FIELDS, (u, n, reaction), strict=True))


def gate(op, force, prediction):
    checks = residuals(op, force, prediction, prediction["axial"])
    if not all(np.isfinite(x) and x <= LIMIT for x in checks.values()):
        raise ValueError(f"Exact-FE physical gate failed: {checks}")
    return checks


def planar_record():
    nodes = [{"id": j, "xyz_m": xyz} for j, xyz in enumerate(
        ([0., 0., 0.], [3., 0., 0.], [1., 2., 0.]), 1)]
    members = [{"id": j, "endpoints": ends, "nominal_area": .0008, "nominal_modulus": 2.1e11,
                "density": 7850., "poisson": .3, "role": "bar"}
               for j, ends in enumerate(([1, 2], [2, 3], [1, 3]), 1)]
    restraints = [(j, "UZ") for j in (1, 2, 3)] + [(1, "UX"), (1, "UY"), (2, "UY")]
    model = {"nodes": nodes, "members": members, "node_dofs": list(DOFS), "family": "planar_triangle",
             "restraints": [{"node": j, "dof": dof} for j, dof in restraints]}
    terms = [[(3, "UY", -1800.)], [(3, "UY", -300.)], [(3, "UX", 500.)], [(3, "UX", -500.)],
             [(3, "UY", 500.)], [(3, "UY", -500.)], [(3, "UY", -440.)]]
    for member in members:
        a, b = member["endpoints"]
        length = np.linalg.norm(np.subtract(nodes[a-1]["xyz_m"], nodes[b-1]["xyz_m"]))
        half = -0.5 * G * member["density"] * member["nominal_area"] * length
        terms[0].extend((j, "UY", half) for j in (a, b))
    basis = [{"id": name, "includes_self_weight": i == 0, "loads": aggregate_loads(terms[i])}
             for i, name in enumerate(BASIS)]
    record = {"schema_version": VERSION, "case_id": "p1_a4_planar_triangle",
              "units": SCHEMA["properties"]["units"]["const"], "model": model, "split_role": "unassigned",
              "mother_geometry_id": geometry_id(model), "load_basis_id": load_id(basis),
              "physics": {"basis": basis, "combinations": combinations(),
                          "self_weight_mode": "explicit_nodal_in_D_only_no_solver_gravity"},
              "state": state_from([]), "provenance": {"kind": "new_planar_fixture"},
              "capability_profile": {"damage_mechanism": list(MECHANISMS), "quality_level": "probe_only"}}
    validate(record)
    return record


def apdl_archive():
    """C06 was the last, freshly assembled independent solve in the A3a archive."""
    source = A3 / "_ansys_tmp/grid_625"
    record = read_json(A3 / "grid_625.json")
    validate(record)
    op = SparseTruss(record)
    nodes = list(op.rows)
    elements = [m["id"] for m in record["model"]["members"]]
    references = {
        "displacement": apdl.read_table(source, "u08.txt", nodes, 3).ravel(),
        "axial": apdl.read_table(source, "element08.txt", elements, 4)[:, 0],
        "reaction": apdl.read_table(source, "rf08.txt", nodes, 3).ravel(),
    }
    c06 = load_vector(op, record, "C06")
    checks = response_errors(exact_response(op, c06), references, elements)
    if any(checks[field]["tier"] != "pass" for field in FIELDS):
        raise ValueError(f"Archived C06 cross-solver check failed: {checks}")
    monitor = (source / "a3a.mntr").read_text(encoding="ascii")
    rows = re.findall(r"^\s*1\s+1\s+1\s+1\s+1\s+1\.0000\s+1\.0000\s+(\S+)", monitor, re.M)
    single_solve, = map(float, rows)
    archive = read_json(source / "run_timing.json")
    a3_metrics = read_json(A3 / "metrics.json")
    # Timing comes from the original solver launch and archived parser, using eight RHS.
    timing = a3_metrics["mothers"]["grid_625"]["timing"]["apdl"]
    apdl_timing = {**archive, "archived_parse_8_cases_s": timing["parse_s"],
                   "archived_8_case_end_to_end_s": sum((archive["deck_render_and_write_s"],
                                                        archive["process_wall_s"], timing["parse_s"])),
                   "C06_single_solve_monitor_wall_s": single_solve,
                   "C06_single_case_end_to_end_s": None,
                   "vendor_batch_phases_s": timing["vendor_phase_s_rounded_to_0_1"]}
    return {"case": "grid_625/C06", "checks": checks, "timing": apdl_timing,
            "files": {p.name: sha(p) for p in (source / "a3a.mntr", source / "solve.inp",
                                               source / "run_timing.json", source / "rf08.txt")}}


def exact_timing(record, combo_id, repeat):
    """Cold assembly, one sparse LU, one primal with recovery, and one transpose adjoint."""
    samples = []
    for i in range(repeat + 3):
        t0 = perf_counter()
        op = SparseTruss(record)
        force = load_vector(op, record, combo_id)
        t1 = perf_counter()
        factor = op.factor()
        t2 = perf_counter()
        # Independent endpoint recovery is used by the physical gate, outside this benchmark.
        response = op.response(force[:, None], factor)
        t3 = perf_counter()
        # The common differentiation target is RMS-normalized sum of all displacements.
        rhs = np.full(len(op.free), 1.0 / np.sqrt(op.ndof))
        adjoint = np.zeros(op.ndof)
        adjoint[op.free] = factor.solve(rhs, trans="T")
        gradient = op.ea_over_l * (op.b @ adjoint) * (op.b @ response["displacement"][:, 0])
        t4 = perf_counter()
        if not np.isfinite(gradient).all():
            raise ValueError("Non-finite adjoint")
        if i >= 3:
            samples.append((t1-t0, t2-t1, t3-t2, t4-t3, t3-t0, t4-t0))
    return samples
