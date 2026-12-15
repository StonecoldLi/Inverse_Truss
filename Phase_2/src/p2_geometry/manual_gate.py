"""Bind Gate B to the designated reviewer's original and the exact rendered cards."""

import copy
import json
import re
from datetime import date
from pathlib import Path

from ..p2_schema.gate_guard import REVIEWS, SPEC_DIGEST, VERSION, GateError, fingerprint

REQUIRED_CHECKS = ("node_id", "coordinate", "incident_members", "layer")
ROW_FIELDS = ("card", "node_id", "figure_id", "png_path", "png_sha256", "geometry_path",
              "geometry_sha256", "incident_member_ids", "layer", "xyz_m", "position")
CARD_NAMES = {"F1", "C1", "C2"}


def identity(row):
    return row["card"], str(row["node_id"])


def audit_path(run_id):
    return REVIEWS / "manual" / "p2_1a" / run_id / "audit.md"


def make_template(run_id, rows):
    return {
        "version": VERSION, "work_order_sha256": SPEC_DIGEST, "run_id": run_id,
        "reviewer": "", "reviewer_role": "", "review_date": "", "human_review": False,
        "reviews": [
            {**{field: row[field] for field in ROW_FIELDS}, "decision": "",
             "checked": dict.fromkeys(REQUIRED_CHECKS, False), "observations": ""}
            for row in rows
        ],
    }


def template_markdown(run_id, rows):
    return "\n".join((
        "# P2.1-A 人工核图记录模板",
        "",
        "核图人应由主审或 PI 指定。请按原四联图、局部图及几何 JSON 核查 18 项。",
        "将填写后的原件保存至项目根下的 " + audit_path(run_id).as_posix() + "。",
        "保留所列的节点、相连杆、坐标、层位、图号和文件摘要。每行现场核对后用其实际结论填写。",
        "签核时填写姓名、角色（主审或 PI指定核图人）、北京时间日期（YYYY-MM-DD），并将 human_review 设为 true。",
        "每行使用四个 checked 布尔字段及 decision（通过或返工），可补观察记录。",
        "",
        "\x60\x60\x60json",
        json.dumps(make_template(run_id, rows), ensure_ascii=False, indent=2),
        "\x60\x60\x60",
        "",
    ))


def parse_audit(path):
    if not path.is_file():
        raise GateError("manual_original_missing")
    block = re.search(r"\x60{3}json\s*(.*?)\s*\x60{3}", path.read_text(encoding="utf-8-sig"), re.DOTALL)
    if not block:
        raise GateError("manual_original_no_bound_json")
    try:
        record = json.loads(block[1])
    except ValueError as error:
        raise GateError("manual_original_json_invalid") from error
    if not isinstance(record, dict):
        raise GateError("manual_original_json_invalid")
    return record


def verify_card_assets(rows, file_hash):
    for row in rows:
        for relative_key, hash_key in (("png_path", "png_sha256"), ("geometry_path", "geometry_sha256")):
            relative = Path(row[relative_key])
            if relative.is_absolute() or ".." in relative.parts or file_hash(relative) != row[hash_key]:
                raise GateError("manual_packet_asset_changed")


def validate_audit(record, rows, run_id, first_date, last_date, file_hash):
    if record.get("version") != VERSION or record.get("work_order_sha256") != SPEC_DIGEST:
        raise GateError("manual_work_order_mismatch")
    if record.get("run_id") != run_id:
        raise GateError("manual_run_mismatch")
    reviewer = record.get("reviewer", "")
    if (record.get("human_review") is not True or not isinstance(reviewer, str) or not reviewer.strip()
            or record.get("reviewer_role") not in ("主审", "PI指定核图人")):
        raise GateError("manual_reviewer_missing")
    try:
        review_date = date.fromisoformat(record.get("review_date", ""))
    except (TypeError, ValueError) as error:
        raise GateError("manual_date_invalid") from error
    if not first_date <= review_date <= last_date:
        raise GateError("manual_date_stale")
    actual = record.get("reviews")
    if (not isinstance(actual, list) or len(actual) != 18 or len(rows) != 18
            or any(not isinstance(row, dict) for row in actual)):
        raise GateError("manual_review_count")
    expected_by_node = {identity(row): row for row in rows}
    if len(expected_by_node) != 18 or {name for name, _ in expected_by_node} != CARD_NAMES:
        raise GateError("manual_packet_denominator")
    for card in CARD_NAMES:
        positions = [row["position"] for row in rows if row["card"] == card]
        if positions.count("boundary") != 3 or positions.count("interior") != 3:
            raise GateError("manual_packet_denominator")
    seen = set()
    for row in actual:
        if any(field not in row for field in ROW_FIELDS):
            raise GateError("manual_row_binding")
        key = identity(row)
        if key in seen or key not in expected_by_node:
            raise GateError("manual_row_binding")
        seen.add(key)
        if any(row[k] != expected_by_node[key][k] for k in ROW_FIELDS):
            raise GateError("manual_row_binding")
        checked = row.get("checked")
        if (row.get("decision") != "通过" or not isinstance(checked, dict)
                or any(checked.get(field) is not True for field in REQUIRED_CHECKS)):
            raise GateError("manual_row_not_signed_pass")
    verify_card_assets(rows, file_hash)
    return {"reviewer": reviewer, "reviewer_role": record["reviewer_role"],
            "review_date": review_date.isoformat(), "signed_count": len(seen)}


def fixture_cases():
    item_date = date(2026, 12, 13)
    run = "20261213T000000_fixture"
    rows = [{"card": name, "node_id": i + 10, "figure_id": f"{name}-{i}",
             "png_path": f"cards/{name}/image-{i}.png", "png_sha256": "P" + name,
             "geometry_path": f"cards/{name}/geometry.json", "geometry_sha256": "G" + name,
             "incident_member_ids": [i, i + 1], "layer": "upper",
             "xyz_m": [float(i), 0.0, 1.5], "position": "boundary" if i < 3 else "interior"}
            for name in ("F1", "C1", "C2") for i in range(6)]
    hashes = {row[path]: row[sha] for row in rows
              for path, sha in (("png_path", "png_sha256"), ("geometry_path", "geometry_sha256"))}
    audit = make_template(run, rows)
    audit.update(reviewer="offline fixture", reviewer_role="主审", review_date=item_date.isoformat(),
                 human_review=True)
    for row in audit["reviews"]:
        row.update(decision="通过", checked=dict.fromkeys(REQUIRED_CHECKS, True))

    def check(expected, change=None, changed_hash=None):
        record = copy.deepcopy(audit)
        if change:
            change(record)
        def present(relative):
            return hashes[relative.as_posix()] if relative.as_posix() != changed_hash else "changed fixture"
        try:
            result = validate_audit(record, rows, run, item_date, item_date, present)
            actual = "accepted"
        except GateError as error:
            result = {}
            actual = str(error)
        return {"expected": expected, "actual": actual, "passed": actual == expected, "metrics": result}

    return {
        "B-SEAL-01": lambda: check("accepted"),
        "B-SEAL-02": lambda: check("manual_packet_asset_changed", changed_hash="cards/F1/geometry.json"),
        "B-SEAL-03": lambda: check("manual_review_count", lambda a: a["reviews"].pop()),
        "B-SEAL-04": lambda: check("manual_work_order_mismatch", lambda a: a.update(work_order_sha256="bad")),
        "B-SEAL-05": lambda: check("manual_run_mismatch", lambda a: a.update(run_id="a_different_run")),
        "B-SEAL-06": lambda: check("manual_packet_asset_changed", changed_hash="cards/F1/image-2.png"),
        "B-SEAL-07": lambda: check("manual_row_not_signed_pass", lambda a: a["reviews"][0]["checked"].update(layer=False)),
        "B-SEAL-08": lambda: check("manual_date_stale", lambda a: a.update(review_date="2026-12-12")),
        "B-SEAL-09": lambda: check("manual_row_binding", lambda a: a["reviews"][0].update(
            geometry_path=a["reviews"][6]["geometry_path"], geometry_sha256=a["reviews"][6]["geometry_sha256"])),
        "B-SEAL-10": lambda: check("manual_reviewer_missing", lambda a: a.update(reviewer="")),
    }
