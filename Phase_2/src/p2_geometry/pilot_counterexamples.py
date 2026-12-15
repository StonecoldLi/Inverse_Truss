"""Astra B4/B5 micro-inputs, replayed against the hash-pinned Gate C implementation.

No geometry is generated. The spectral substitutions are exact eigenpairs of
tiny diagonal matrices, injected only for the duration of each offline call.
"""

from contextlib import contextmanager
import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
from scipy import sparse

from ..p2_schema.gate_guard import GateError
from . import pilot_geometry, pilot_kinematics


_RUN = "20261214T235423_e9ba3dd7"
_GATE = "24CB307607BED8B92F09275AFDE4EE165B60443DDBE651F10EDFDA3EA5729EC2"
_PREFIX = "_gate_c_b4_b5_pinned"
_SOURCES = (
    "__init__.py",
    "p2_schema/__init__.py", "p2_geometry/__init__.py",
    "p2_schema/io_adapters.py", "p2_schema/dedup.py", "p2_schema/gate_guard.py", "p2_schema/schema.py",
    "p2_geometry/geometry_checks.py", "p2_geometry/grid_templates.py",
    "p2_geometry/pilot_geometry.py", "p2_geometry/pilot_kinematics.py",
)
_CONTROLLER = (
    "p2_schema/budget_guard.py", "p2_schema/acceptance.py", "pilot.py",
    "p2_geometry/manual_gate.py", "p2_geometry/run_p2_1a.py",
    "p2_geometry/pilot_review.py", "p2_geometry/pilot_sampler.py", "p2_geometry/pilot_control.py",
)


@contextmanager
def _reference(run, include_controller=False):
    run = Path(run)
    gate_bytes = (run / "gate_pending.json").read_bytes()
    if run.name != _RUN or sha256(gate_bytes).hexdigest().upper() != _GATE:
        raise GateError("counterexample_reference_gate_changed")
    gate = json.loads(gate_bytes)
    if gate["run_id"] != _RUN or gate["task"] != "p2_1b":
        raise GateError("counterexample_reference_identity")
    if any(key == _PREFIX or key.startswith(_PREFIX + ".") for key in sys.modules):
        raise GateError("counterexample_reference_namespace_busy")
    sources, hashes = {}, {}
    for name in _SOURCES + (_CONTROLLER if include_controller else ()):
        local = "snapshot/Phase_2/src/" + name
        raw = (run / local).read_bytes()
        digest = sha256(raw).hexdigest().upper()
        if digest != gate["sealed_sha256"].get(local):
            raise GateError("counterexample_reference_changed " + local)
        sources[name] = raw
        hashes[local] = digest
    # Empty package paths prevent discovery of additional code or stale pyc
    # files. Only the exact in-memory bytes verified above are compiled.
    loaded = {}
    try:
        for name, raw in sources.items():
            path = Path(name)
            package = path.name == "__init__.py"
            parts = path.parent.parts if package else path.with_suffix("").parts
            key = ".".join((_PREFIX, *parts))
            mod = ModuleType(key)
            mod.__file__ = str(run / "snapshot/Phase_2/src" / name)
            mod.__package__ = key if package else key.rpartition(".")[0]
            if package:
                mod.__path__ = []
            loaded[key] = sys.modules[key] = mod
            if parts:
                setattr(loaded[key.rpartition(".")[0]], parts[-1], mod)
            exec(compile(raw, mod.__file__, "exec", dont_inherit=True), mod.__dict__)
        geometry = loaded[_PREFIX + ".p2_geometry.pilot_geometry"]
        spectra = loaded[_PREFIX + ".p2_geometry.pilot_kinematics"]
        yield geometry, spectra, hashes
    finally:
        for key in reversed(loaded):
            sys.modules.pop(key, None)


def _gap(old):
    xyz = np.array([[0., 0., 0.], [49 / 64, 21 / 8, 0.], [3 / 4, 2., 0.], [3 / 4, 2., 3.]])
    edges = np.array([[0, 1], [2, 3]])
    diameters = np.array([0.159, 0.159])
    exact = abs(24 * Fraction(3, 4) - 7 * 2) / 25
    before, after = [module.clearance(xyz.copy(), edges.copy(), diameters.copy(), ["1", "2"])
                     for module in (old, pilot_geometry)]
    reproduced = before["status"] == "accept" and before["minimum_margin"]["margin_m"] > 0
    proof, = after["boundary_proofs"]
    resolved = (after["status"] == "tube_clearance_violation" and proof["sign"] == 0
                and Fraction(proof["distance_squared_m2"]) == exact**2
                and Fraction(proof["nominal_limit_m"]) == exact == Fraction(4, 25)
                and Fraction(proof["s"]) == Fraction(3408, 4375) and Fraction(proof["t"]) == 0)
    return {"case": "B4", "scenario": "two 159 mm tubes at exactly 160 mm axis separation",
            "xyz_m": xyz.tolist(), "edges": edges.tolist(), "diameters_m": diameters.tolist(),
            "exact_axis_m": str(exact), "old": before, "new": after,
            "old_actual": before["status"], "new_actual": after["status"],
            "reproduced": bool(reproduced), "passed": bool(resolved)}


def _injected(module, matrix, diagonal, indices):
    outputs = [(np.array([diagonal[i]]), np.eye(4)[:, i:i+1]) for i in indices]
    with patch.object(module.spla, "eigsh", side_effect=outputs) as solver:
        metrics, evidence = module._spectrum(matrix.copy(), True, np.ones(4))
    calls = [call.kwargs["which"] for call in solver.call_args_list]
    if calls != ["SA", "LA"]:
        raise GateError("counterexample_eigenpair_injection_failed")
    return {"metrics": metrics, "evidence": evidence, "calls": calls}


def _endpoint(old, side):
    diagonal = [1e-9, 1., 2., 4.] if side == "low" else [1., 2., 3., 1e11]
    indices = (1, 3) if side == "low" else (0, 2)
    matrix = sparse.diags(diagonal, format="csr")
    before = _injected(old, matrix, diagonal, indices)
    after = _injected(pilot_kinematics, matrix, diagonal, indices)
    measured, revised = before["metrics"], after["metrics"]
    expected = "spectrum_review_required" if side == "low" else "mechanism_or_nonpositive_stiffness"
    # Independent dense recomputation after restoring eigsh, using the original input matrix.
    dense, details = pilot_kinematics._spectrum(matrix, False)
    reproduced = (measured["spectral_status"] == "pass" and measured["max_eigen_residual"] == 0
                  and measured["positive_pivots"] == 4)
    resolved = (revised["spectral_status"] == f"spectrum_{side}_endpoint_unresolved"
                and revised["max_eigen_residual"] == 0 and revised["spectrum_review_required"]
                and not revised[side + "_certified"] and dense["spectral_status"] == expected
                and dense["lambda_min_n_per_m"] == diagonal[0] and dense["lambda_max_n_per_m"] == diagonal[-1]
                and dense["low_certified"] and dense["high_certified"])
    return {"case": "B5_" + side, "scenario": "injected exact eigenpairs with omitted " + side + " endpoint",
            "diagonal": diagonal, "injected_indices_zero_based": list(indices),
            "old": before, "new": after, "recomputed": {"metrics": dense, "evidence": details},
            "old_actual": measured["spectral_status"], "new_actual": revised["spectral_status"],
            "recomputed_actual": dense["spectral_status"], "reproduced": bool(reproduced),
            "passed": bool(resolved)}


def probe(run):
    """Read the sealed C run. Return observations to the budget-owning caller."""
    with _reference(run) as (geometry, spectra, hashes):
        rows = [_gap(geometry), _endpoint(spectra, "low"), _endpoint(spectra, "high")]
    return {"run_id": _RUN, "gate_sha256": _GATE, "source_sha256": hashes,
            "count": len(rows), "reproduced": sum(row["reproduced"] for row in rows),
            "passed": all(row["passed"] for row in rows), "rows": rows}


def _csv_payload(rows):
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def _table_probe(run, control, review, counts, case, *, fresh_digest=True):
    # All overlays are bound to the isolated snapshot's readers. Leave the
    # live controller and filesystem untouched, including the pending gate.
    original_table = control.read_table
    original_json = control.ctl.read_json
    original_hash = review.fingerprint
    manifest = run / "pilot_manifest.csv"
    candidate = run / "geometries/seat_01_k01/result.json"
    spectrum = run / "spectra.csv"
    selection = run / "manual_selection.json"
    info = {"case": case, "scope": "check_existing before the outer seal"}
    interceptions = []

    if case == "B2_role":
        rows = original_table(manifest)
        if len(rows) != 36 or [r["seat_id"] for r in rows[1:3]] != ["seat_01", "seat_02"]:
            raise GateError("counterexample_manifest_inputs")
        for key in ("role", "use"):
            if rows[1][key] == rows[2][key]:
                raise GateError("counterexample_identical_uses")
            rows[1][key], rows[2][key] = rows[2][key], rows[1][key]
        info.update(input="pilot_manifest.csv", seats=["seat_01", "seat_02"],
                    modified=[{key: r[key] for key in ("seat_id", "role", "use")} for r in rows[1:3]])
    elif case == "B2_stream":
        model = original_json(candidate)
        key = (22, 1, 1, 1)
        generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence(20261213, spawn_key=key)))
        first, second = float(generator.random()), float(generator.random())
        if model["key"] != list(key) or model["U"] != first or first == second:
            raise GateError("counterexample_stream_inputs")
        spacing = 2.6 + 0.6 * second
        model.update(U=second, a_m=spacing, a_hex=spacing.hex())
        info.update(input=candidate.relative_to(run).as_posix(), key=list(key), first_U=first,
                    modified={k: model[k] for k in ("U", "a_m", "a_hex")})
    elif case == "B2_spectrum":
        rows = original_table(spectrum)
        initial = original_hash(spectrum)
        # Preserve the original CSV representation (including BOM and CRLF).
        if (len(rows) != 36 or rows[1]["seat_id"] != "seat_01" or
                sha256(_csv_payload(rows)).hexdigest().upper() != initial["sha256"]):
            raise GateError("counterexample_spectra_inputs")
        prior = rows[1]["kappa"]
        rows[1]["kappa"] = str(float(prior) + 1.0)
        data = _csv_payload(rows)
        digest = sha256(data).hexdigest().upper()
        info.update(input="spectra.csv", seat="seat_01", original_kappa=prior,
                    modified_kappa=rows[1]["kappa"], original_sha256=initial["sha256"],
                    modified_sha256=digest, generated_packet_hash=fresh_digest)
    else:
        raise GateError("counterexample_unknown_case")

    def table(path):
        if case == "B2_role" and path == manifest:
            interceptions.append("pilot_manifest.csv")
            return rows
        if case == "B2_spectrum" and path == spectrum:
            interceptions.append("spectra.csv")
            return rows
        return original_table(path)

    def read_json(path):
        if case == "B2_stream" and path == candidate:
            interceptions.append("result.json")
            return model
        result = original_json(path)
        if case == "B2_spectrum" and fresh_digest and path == selection:
            # At creation, the review packet binds the exported table, even
            # if one of that table's scalar values was wrong at export.
            interceptions.append("manual_selection.json.spectra_sha256")
            result["spectra_sha256"] = digest
        return result

    def fingerprint(path):
        if case == "B2_spectrum" and path == spectrum:
            interceptions.append("spectra.csv.sha256")
            return {"present": True, "bytes": len(data), "sha256": digest}
        return original_hash(path)

    with patch.object(control, "read_table", table), patch.object(control.ctl, "read_json", read_json), \
            patch.object(review, "fingerprint", fingerprint):
        try:
            control.check_existing(run, counts)
        except control.GateError as error:
            actual = str(error)
        else:
            actual = "accepted"
    if not interceptions:
        raise GateError("counterexample_injection_not_exercised")
    info.update(old_actual=actual, reproduced=actual == "accepted", observations=interceptions)
    return info


def legacy_tables(run):
    """B2. In-memory pre-seal export faults and a stale packet hash control."""
    run = Path(run).resolve()
    with _reference(run, include_controller=True) as (_, _, hashes):
        control = sys.modules[_PREFIX + ".p2_geometry.pilot_control"]
        review = sys.modules[_PREFIX + ".p2_geometry.pilot_review"]
        # __file__ now points inside the snapshot. Bind the original controller's
        # two read roots to the same project and booked run tree as at execution.
        control.ctl.ROOT = run.parents[4]
        control.ctl.RUNS = run.parents[1]
        counts = control.ctl.read_json(run / "measurements.json")
        control.check_existing(run, counts)
        rows = [_table_probe(run, control, review, counts, case)
                for case in ("B2_role", "B2_stream", "B2_spectrum")]
        stale = _table_probe(run, control, review, counts, "B2_spectrum", fresh_digest=False)
        stale["scope"] = "changed CSV with unchanged review packet hash"
    return {"run_id": _RUN, "gate_sha256": _GATE, "source_sha256": hashes, "baseline": "accepted",
            "count": len(rows), "reproduced": sum(row["reproduced"] for row in rows),
            "rows": rows, "stale_packet_control": stale}
