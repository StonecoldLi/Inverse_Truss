"""Generate separate mother partitions and seal the L1 input before training."""
from __future__ import annotations

from math import sin

import numpy as np

from physics_loss_sanity import A3, HERE, SparseTruss, gate, exact_response, load_vector, planar_record
from physics_loss_sanity import apdl_archive, read_json, require_environment, sha, write_json
from neutral_load_combo_schema import geometry_id, reject_split_leakage, validate
from verify_multiload_three_way import make_record
from benchmarks import Element, Model, dofs, supports_321

SEED = 642031
SEAL_SEED = 92664057
SEALED = HERE / "sealed_extrap_geometry.json"
MANIFEST = HERE / "sealed_extrap_manifest.json"
L0_RECORDS = HERE / "l0_mothers.json"
PREFLIGHT = HERE / "preflight.json"
PLAN = HERE / "sealed_run_plan.json"
ARCHIVES = ("gr1_01", "airport_roof", "grid_625")
SOURCE_PATHS = ("physics_loss_sanity.py", "seal_extrapolation_geom.py",
                "coupling_ablation_probe.py", "render_report.py", "run_p1_a4.ps1", "tests/test_p1_a4.py")
CASES = {"train": 96, "validation": 24, "test": 24}
L1_MARGIN = .05
EPOCHS = 2
BATCH_SIZE = 8
MAX_ARM_SECONDS = 600


def geometry(name, shape, rng, extrapolate=False):
    nx, ny = shape
    xspan = rng.uniform(18., 21.) if extrapolate else rng.uniform(5.4, 8.8)
    yspan = rng.uniform(11., 14.) if extrapolate else rng.uniform(4.2, 6.6)
    depth = rng.uniform(1.65, 1.95) if extrapolate else rng.uniform(.8, 1.3)
    top, lower, nodes = {}, {}, {}
    panel_x = np.r_[0., np.cumsum(rng.uniform(.8, 1.2, nx-1))]
    panel_y = np.r_[0., np.cumsum(rng.uniform(.8, 1.2, ny-1))]
    panel_x /= panel_x[-1]
    panel_y /= panel_y[-1]
    for layer, drop in ((top, 0), (lower, 1)):
        for i in range(nx-drop):
            for j in range(ny-drop):
                s = float(np.mean(panel_x[i:i+drop+1]))
                t = float(np.mean(panel_y[j:j+drop+1]))
                idx = layer[i, j] = len(nodes) + 1
                profile = 1.6 * (1 - abs(2*s-1)) + .25 * t if extrapolate else .10 * sin(np.pi*s) * sin(np.pi*t)
                x = xspan * s + (1.1 * t if extrapolate else 0.)
                y = yspan * (t * (1 - .13*s) if extrapolate else t)
                z = depth * (1-drop) + profile + rng.uniform(-.035, .035)
                nodes[idx] = (float(x), float(y), float(z))
    elements, roles = [], {}

    def join(a, b, role):
        index = len(elements) + 1
        base = .0008 if role == "web" else .0012
        area = base * rng.uniform(.78, 1.22) * (1.7 if extrapolate else 1.)
        elements.append(Element(index, index, (a, b), float(area)))
        roles[index] = role

    for layer, role in ((top, "upper_chord"), (lower, "lower_chord")):
        for (i, j), node in layer.items():
            for delta in ((1, 0), (0, 1), (1, 1), (1, -1)):
                k, l = i + delta[0], j + delta[1]
                if (k, l) not in layer:
                    continue
                if not extrapolate and delta[0] and delta[1]:
                    cell_even = (i + min(j, l)) % 2 == 0
                    if cell_even != (delta[1] == 1):
                        continue
                join(node, layer[k, l], role)
    for (i, j), node in lower.items():
        for offset in ((0, 0), (1, 0), (0, 1), (1, 1)):
            join(node, top[i+offset[0], j+offset[1]], "web")
        if extrapolate:
            far = i + 2 if i % 2 == 0 else i - 1
            if (far, j+1) in top:
                join(node, top[far, j+1], "web")
    if extrapolate:
        supports = supports_321(lower[0, 0], lower[nx-2, 0], lower[0, ny-2])
        supports += dofs(lower[nx-2, ny-2], (2,)) + dofs(lower[1, ny-2], (2,)) + dofs(lower[4, 0], (2,))
    else:
        supports = supports_321(top[0, 0], top[nx-1, 0], top[0, ny-1]) + dofs(top[nx-1, ny-1], (2,))
    family = "double_layer_staggered_gabled" if extrapolate else "double_layer_staggered_shallow"
    model = Model(name, family, nodes, tuple(elements), supports, (), 0, roles)
    return make_record(model, {"upper_mesh": [nx, ny], "plan_axes_m": [float(xspan), float(yspan)],
                               "nominal_depth_m": float(depth), "support_layer": "lower" if extrapolate else "upper"})


def describe_geometry(record):
    model = record["model"]
    return {"id": record["case_id"], "role": record["split_role"],
            "geometry_sha256": record["mother_geometry_id"], "basis_sha256": record["load_basis_id"],
            "node_count": len(model["nodes"]), "member_count": len(model["members"]),
            "restraints": model["restraints"], **record["provenance"]}


def verify_isolation(sealed, l0, archives):
    records = [*l0, sealed, *archives]
    for record in records:
        validate(record)
    reject_split_leakage(records)
    summaries = [describe_geometry(record) for record in records]
    for key in ("id", "geometry_sha256", "basis_sha256"):
        if len({row[key] for row in summaries}) != len(records):
            raise ValueError(f"Duplicate mother/load partition fingerprint: {key}")
    # Different graph order and/or size prove non-isomorphism even after relabeling/scaling.
    signature = lambda row: (row["node_count"], row["member_count"])
    if signature(summaries[len(l0)]) in {signature(row) for i, row in enumerate(summaries) if i != len(l0)}:
        raise ValueError("Sealed graph structure is not demonstrably novel by node/member counts")
    return summaries


def prepare():
    require_environment()
    if any(path.exists() for path in (SEALED, MANIFEST, L0_RECORDS, PREFLIGHT, PLAN)):
        raise FileExistsError("P1-A4 inputs have already been generated")
    rng = np.random.default_rng(SEED)
    shapes = [(3, 3), (3, 4), (4, 3), (4, 4)]
    l0 = []
    for i in range(24):
        record = geometry(f"p1_a4_l0_{i+1:02}", shapes[i % len(shapes)], rng)
        record["split_role"] = "train" if i < 20 else "validation"
        l0.append(record)
    checks = {}
    for record in (planar_record(), *l0[20:]):
        op = SparseTruss(record)
        force = load_vector(op, record, "C06")
        checks[record["case_id"]] = gate(op, force, exact_response(op, force))
    apdl = apdl_archive()
    archives = [read_json(A3 / f"{name}.json") for name in ARCHIVES]
    sealed = geometry("p1_a4_l1_gabled_7x5", (7, 5), np.random.default_rng(SEAL_SEED), extrapolate=True)
    sealed["split_role"] = "test"
    summaries = verify_isolation(sealed, l0, archives)
    if not 280 <= len(sealed["model"]["members"]) <= 400:
        raise ValueError("Sealed member count outside the approved range")

    write_json(SEALED, sealed)
    write_json(L0_RECORDS, l0)
    write_json(PREFLIGHT, {"exact_gate": checks, "apdl_archive": apdl})
    write_json(MANIFEST, {"file": SEALED.name, "sha256": sha(SEALED), "independent_seed": SEAL_SEED,
                          "sealed_mother": summaries[len(l0)], "train_validation_mothers": summaries[:len(l0)],
                          "excluded_archived_mothers": summaries[len(l0)+1:],
                          "l0_manifest_sha256": sha(L0_RECORDS), "l1_access": "after all checkpoint hashes freeze"})
    write_json(PLAN, {"seed": SEED, "epochs": EPOCHS, "batch_cases": BATCH_SIZE, "cases_per_mother": CASES,
                      "training_limit_s": MAX_ARM_SECONDS, "l1_improvement_both_relative_rmse": L1_MARGIN,
                      "preflight_sha256": sha(PREFLIGHT), "l0_sha256": sha(L0_RECORDS),
                      "source_sha256": {name: sha(HERE / name) for name in SOURCE_PATHS}})
    print(f"Exact-FE preflight passed on 2D/3D; new L1 sealed: {len(sealed['model']['members'])} members")


if __name__ == "__main__":
    prepare()
