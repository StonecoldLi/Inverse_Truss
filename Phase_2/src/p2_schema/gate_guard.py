"""Bind each in-scope task to the work order and the authority observed for its run."""

import hashlib
import json
import re
from pathlib import Path

VERSION = "P2-PILOT-V1.2"
SPEC = Path("Phase_2/03_task_spec_pilot_v1.2_final.md")
SPEC_DIGEST = "746E223E68E060E74ED209A3533FD68B7F1F19DC6656D8420E3013BFDB950E70"
REVIEWS = Path("Phase_2/reviews/1.2")
APPROVAL = REVIEWS / "pi_approval_record.md"
REVIEW_NAMES = ("lead_pre.md", "astra_pre.md")
LIMITS = {"mapdl_starts": 15, "mapdl_s": 2700, "cpu_s": 14400, "gpu_s": 7200, "disk_bytes": 4294967296}
TASK = "p2_0"
CARDS_TASK = "p2_1a"
DEVELOPMENT_TASK = "p2_1b"
MECHANICS_TASK = "p2_2a"
SANITY_TASK = "p2_3_sanity"
WRITE_AREAS = ["Phase_2/src", "Phase_2/tests", "Phase_2/configs", "Phase_2/runs/1.2"]


class GateError(RuntimeError):
    pass


def fingerprint(path):
    path = Path(path)
    if not path.is_file():
        return {"present": False, "bytes": None, "sha256": None}
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"present": True, "bytes": path.stat().st_size, "sha256": digest.hexdigest().upper()}


def path_record(root, relative):
    return {"path": Path(relative).as_posix(), **fingerprint(root / relative)}


def validate_approval(record, spec, reviews, task=TASK):
    if not isinstance(record, dict) or record.get("decision") != "APPROVED":
        raise GateError("approval_not_explicit")
    if record.get("version") != VERSION:
        raise GateError("approval_wrong_version")
    if not isinstance(record.get("work_order"), dict) or record["work_order"].get("path") != SPEC.as_posix():
        raise GateError("approval_wrong_path")
    if record.get("work_order") != spec:
        raise GateError("approval_wrong_fingerprint")
    if (record.get("reviews") != reviews or len(reviews) != 2
            or not all(row["present"] for row in reviews)
            or reviews[0]["sha256"] == reviews[1]["sha256"]):
        raise GateError("approval_review_binding")
    if (record.get("limits") != LIMITS or record.get("write_areas") != WRITE_AREAS
            or not isinstance(record.get("tasks"), list)
            or task not in record["tasks"] or not record.get("hard_stop")
            or not all(record.get(key) for key in ("pi", "date", "origin"))):
        raise GateError("approval_scope_missing")


def archive_bindings(root, approval, task):
    if task not in (TASK, CARDS_TASK, DEVELOPMENT_TASK, MECHANICS_TASK, SANITY_TASK):
        raise GateError("unsupported_task")
    if Path(approval).is_absolute() or Path(approval) != APPROVAL:
        raise GateError("approval_wrong_path")
    spec = path_record(root, SPEC)
    if spec["sha256"] != SPEC_DIGEST or spec["bytes"] != 68648:
        raise GateError("work_order_changed")
    files = [path_record(root, REVIEWS / name) for name in REVIEW_NAMES]
    approval_file = path_record(root, APPROVAL)
    return {"work_order": spec, "approval": approval_file, "reviews": files,
            "task": task, "limits": LIMITS}


def authorization(root, approval, direct_request=None, task=TASK):
    if direct_request is not None:
        raise GateError("direct_authorization_not_reusable")
    bindings = archive_bindings(root, approval, task)
    try:
        raw = (root / APPROVAL).read_text(encoding="utf-8-sig")
        # Accept a JSON record, including a fenced JSON record in the Markdown archive.
        block = re.search(r"\x60{3}json\s*(.*?)\s*\x60{3}", raw, re.DOTALL)
        record = json.loads(block[1] if block else raw)
    except (OSError, ValueError) as error:
        raise GateError("archive_approval_unreadable") from error
    validate_approval(record, bindings["work_order"], bindings["reviews"], task)
    result = {**bindings, "mode": "record_validated", "archive_passed": True, "archive_findings": []}
    if task == SANITY_TASK:
        result["sanity_runs"] = record.get("sanity_runs", [])
    return result


def validate_seal(path, expected_task=TASK):
    seal = json.loads((path / "gate.json").read_text(encoding="utf-8"))
    if seal.get("technical_status") != "通过":
        raise GateError("upstream_unsealed")
    if seal.get("task") != expected_task or seal.get("run_id") != path.name:
        raise GateError("seal_identity_mismatch")
    entries = seal.get("sealed_sha256")
    if not isinstance(entries, dict) or not entries:
        raise GateError("seal_empty")
    required = {"manifest.json", "authority.json", "measurements.json", "failures.csv", "report.md",
                "registered_tests.json", "test_inventory.csv", "pytest.xml", "environment.json"}
    if expected_task == TASK:
        required.update(("group_checks.csv", "projection_checks.csv", "schema/legacy_records.json",
                         "configs/source_map.csv", "configs/ranges.csv", "configs/load_templates.json"))
    if not required <= entries.keys():
        raise GateError("seal_missing_required")
    for name, expected in entries.items():
        item = Path(name)
        if (item.is_absolute() or ".." in item.parts or not (path / item).resolve().is_relative_to(path.resolve())
                or not expected or fingerprint(path / item)["sha256"] != expected):
            raise GateError("seal_fingerprint_mismatch")
    actual_files = {file.relative_to(path).as_posix() for file in path.rglob("*")
                    if file.is_file() and file != path / "gate.json"}
    if entries.keys() != actual_files:
        raise GateError("seal_file_set_mismatch")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("version") != VERSION or manifest.get("run_id") != path.name
            or manifest.get("task") != expected_task):
        raise GateError("seal_manifest_identity")
    return seal
