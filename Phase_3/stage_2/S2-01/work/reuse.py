"""Convenience loader for S2-01/A0/1.0.0. No evaluation data access."""
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
import threshold as api


def load_calibration(spec, noise="main", projection="raw", directory=None):
    """Read the validated nominal cut only. No automatic recalibration or fallback."""
    path = Path(directory or Path(__file__).parent).resolve()
    model = api.prepare(spec, noise, projection)
    with (path / "cuts.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if
                (r["version"], r["model_id"], r["noise"], r["projection"]) ==
                (api.VERSION, model["model_id"], noise, projection)]
    api.require(len(rows) == 2 and {r["line"] for r in rows} == {"mc", "union"}, "NO_MATCH")
    api.require(rows[0]["evidence"] == rows[1]["evidence"], "EVIDENCE")
    evidence = (path / rows[0]["evidence"]).resolve()
    api.require(evidence.parent == path / "calibration" and evidence.suffix == ".npz", "EVIDENCE")
    payload = evidence.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    api.require(all(r["sha256"] == digest for r in rows), "DIGEST")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        cuts = api.table(model, data["score"])
    api.require(all(float(r["cut"]) == cuts[r["line"]] and int(r["dim"]) == model["dim"]
                    for r in rows), "CUT_MISMATCH")
    api.check_model(model, cuts)
    return model, cuts


def current_case(spec, observation, noise="main", projection="raw", line="mc", directory=None):
    """Fail closed if the requested frozen calibration or input is unavailable."""
    try:
        model, cuts = load_calibration(spec, noise, projection, directory)
        return api.infer(model, cuts, observation, line)
    except api.Invalid as exc:
        return api.reject(str(exc))
    except (OSError, KeyError, ValueError, TypeError, IndexError, ArithmeticError, np.linalg.LinAlgError):
        return api.reject("INPUT_OR_EVIDENCE")
