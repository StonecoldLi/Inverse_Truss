"""Gate C candidate selection and verification of externally authored originals."""

from copy import deepcopy
import csv
from datetime import date, datetime
import json
from pathlib import Path
import re

from .. import pilot as ctl
from ..p2_schema.gate_guard import GateError, REVIEWS, SPEC, SPEC_DIGEST, VERSION, fingerprint, path_record


_TASK = "p2_1b"
_STARS = (0, 4, 8, 12, 16, 20, 24, 28, 34)
_HEAD = ("version", "work_order_sha256", "task", "run_id", "ledger_sha256", "spectra_sha256")
_CHECKS = {"audit": ("identity", "geometry_and_supports", "local_connectivity", "candidate_decision"),
           "spectrum": ("matrix_identity", "constraints", "roots_and_residuals", "condition_number")}
_FENCE = chr(96) * 3


def _require(ok, code):
    if not ok:
        raise GateError(code)


def _original(run_id, kind):
    return REVIEWS / "manual" / _TASK / run_id / (kind + ".md")


def _hash(run, relative):
    name = Path(relative)
    _require(not name.is_absolute() and ".." not in name.parts and
             (run / name).resolve().is_relative_to(run.resolve()), "manual_asset_path")
    ctl.check_path(run / name)
    digest = fingerprint(run / name)["sha256"]
    _require(bool(digest), "manual_packet_asset_changed")
    return digest


def _selected(rows):
    """Rebuild the compulsory review set independently of the sampler's counts."""
    index, attempt = 0, 1
    output = []
    for row in rows:
        key = f"seat_{index:02d}"
        _require(index < 36 and row["seat_id"] == key and row["candidate"] == f"{key}_k{attempt:02d}"
                 and row["attempt"] == attempt and 1 <= attempt <= 20
                 and row["star"] is (index in _STARS)
                 and row["accepted"] is (row["primary_reason"] == "accepted")
                 and row["accepted"] is (not row["errors"]), "manual_packet_denominator")
        reasons = []
        if row["star"]:
            reasons.append("★")
        if not row["accepted"]:
            reasons.append("拒收")
        if attempt > 1:
            reasons.append("补样")
        if row.get("outside_depth_reference"):
            reasons.append("厚度比偏离参考")
        if row.get("spectrum_review_required"):
            reasons.append("异常谱")
        if reasons:
            output.append((row, reasons))
        if row["accepted"]:
            index += 1
            attempt = 1
        else:
            attempt += 1
    _require(index == 36 and attempt == 1, "manual_packet_denominator")
    return output


def _local(run, item):
    if not item["selected_node_id"]:
        _require(not item["accepted"] and not item["node_ids"] and not item["member_ids"],
                 "manual_local_identity")
        return
    g = ctl.read_json(run / item["geometry_path"])["l1"]
    node = item["selected_node_id"]
    xyz = dict(zip(g["node_ids"], g["xyz_m"], strict=True))
    ends = [(r["id"], b if a == node else a)
            for r in sorted(g["members"], key=lambda m: int(m["id"]))
            for a, b in (r["ends"],) if node in (a, b)]
    _require(node in xyz and len(ends) > 0 and item["member_ids"] == [e[0] for e in ends]
             and item["node_ids"] == [node, *(e[1] for e in ends)], "manual_local_identity")
    item["xyz_m"] = xyz[node]


def _selection(run, rows):
    data = {"version": VERSION, "work_order_sha256": SPEC_DIGEST, "run_id": run.name, "task": _TASK,
            "ledger_sha256": _hash(run, "rejection_ledger.csv"), "spectra_sha256": _hash(run, "spectra.csv"),
            "rows": [], "spectrum_rows": []}
    for raw, reasons in _selected(rows):
        item = {key: raw[key] for key in ("seat_id", "candidate", "family", "scale", "coarse", "star",
                "attempt", "accepted", "primary_reason", "errors", "figure_id", "selected_node_id",
                "node_ids", "member_ids", "png_sha256")}
        base = "geometries/" + item["candidate"] + "/"
        geometry = raw.get("geometry_path", base + "input.json")
        _require(geometry == base + "geometry.json" or (not item["accepted"] and geometry == base + "input.json"),
                 "manual_asset_path")
        _require(raw["png"] == "atlas/" + item["candidate"] + ".png", "manual_asset_path")
        item.update(review_reasons=reasons, png_path=raw["png"], geometry_path=geometry,
                    geometry_sha256=_hash(run, geometry), result_path=base + "result.json",
                    result_sha256=_hash(run, base + "result.json"))
        if geometry.endswith("/geometry.json"):
            _require(item["geometry_sha256"] == raw["geometry_sha256"], "manual_packet_asset_changed")
        _local(run, item)
        if raw.get("spectrum_review_required"):
            item.update(matrix_id=raw["matrix_id"], kappa=raw["kappa"], kinematics_path=base + "kinematics.json",
                        kinematics_sha256=_hash(run, base + "kinematics.json"))
            data["spectrum_rows"].append(item)
        data["rows"].append(item)
    return data


def _assets(selection, read_hash):
    for file, name in (("rejection_ledger.csv", "ledger_sha256"), ("spectra.csv", "spectra_sha256")):
        _require(read_hash(file) == selection[name], "manual_packet_asset_changed")
    for item in selection["rows"]:
        for key in ("png", "geometry", "result", "kinematics"):
            if key == "kinematics" and "matrix_id" not in item:
                continue
            _require(read_hash(item[key + "_path"]) == item[key + "_sha256"], "manual_packet_asset_changed")


def _template(selection, kind):
    items = selection["rows" if kind == "audit" else "spectrum_rows"]
    return {**{field: selection[field] for field in _HEAD}, "kind": kind,
            "reviewer": "", "reviewer_role": "", "review_date": "", "human_review": False,
            "reviews": [{**row, "checked": dict.fromkeys(_CHECKS[kind], False),
                         "decision": "", "observations": ""} for row in items]}


def _guide(selection, kind):
    run_id = selection["run_id"]
    form = _template(selection, kind)
    title = "核图" if kind == "audit" else "异常谱复核"
    lines = [f"# P2.1-B {title}记录模板", "",
             f"[待确认] {run_id} 共有 {len(form['reviews'])} 项待人工{title}。本文件尚未签核。",
             "", "[图册](atlas/index.html) · [九格总览](atlas/overview.png) · [候选台账](rejection_ledger.csv) · [谱表](spectra.csv)",
             "", "|形态与档位|核查原因|图号|抽点|入射杆|原件|", "|---|---|---|---|---|---|"]
    for row in form["reviews"]:
        refs = [f"[几何或原参数]({row['geometry_path']})", f"[候选记录]({row['result_path']})"]
        if "kinematics_path" in row:
            refs.append(f"[谱证据]({row['kinematics_path']})")
        lines.append(f"|{row['family']} · {row['scale']}|{'、'.join(row['review_reasons'])}"
                     f"|[{row['figure_id']}]({row['png_path']})|{row['selected_node_id'] or '无有效几何'}"
                     f"|{'、'.join(row['member_ids']) or '见示意'}|{' · '.join(refs)}|")
    lines += ["", "## 核查要求", ""]
    if kind == "audit":
        lines += ["核对图号、席位、尝试序号、几何投影、层位及支承方向。对照抽点坐标、邻点与入射杆号，逐项核对接收、拒收或补样依据。",
                  "无法成图的拒收项按失败位置示意和原参数核实。其签核仅确认拒收依据，不改变该候选的处置。",
                  "★ 表示形态与粗规模的指定席位。夹角不超过 45° 的优选提示另见 [检查表](geometry_checks.csv)，不单独触发异常核图。"]
    else:
        lines += ["核对矩阵标识、支承方向和谱表摘要。复核最小与最大代数根、残差及条件数，并在 observations 中记录依据。"]
    lines += ["", "## 原件提交", "",
              "请主审或 PI 指定核图人将下方完整 JSON 代码块另存到项目根目录下的",
              "", chr(96) + _original(run_id, kind).as_posix() + chr(96), "",
              "填写 reviewer、reviewer_role（主审或 PI指定核图人）、review_date（北京时间 YYYY-MM-DD）。实际核查后将 human_review 设为 true。",
              "请逐行填写 checked 中各项布尔值、decision（通过或返工）及 observations。保留全部绑定字段，不改写运行目录中的模板或图片。",
              "", _FENCE + "json", json.dumps(form, ensure_ascii=False, indent=2), _FENCE, ""]
    return "\n".join(lines)


def packet(run, rows):
    selection = _selection(run, rows)
    _assets(selection, lambda path: _hash(run, path))
    ctl.dumped(run / "manual_selection.json", selection)
    ctl.write(run / "manual_template.md", _guide(selection, "audit"))
    if selection["spectrum_rows"]:
        ctl.write(run / "spectrum_template.md", _guide(selection, "spectrum"))
    return selection


def _read_original(path):
    _require(path.is_file(), "manual_original_missing")
    matches = re.findall(_FENCE + r"json\s*(.*?)\s*" + _FENCE, path.read_text(encoding="utf-8-sig"), re.DOTALL)
    _require(len(matches) == 1, "manual_original_no_bound_json")

    def unique(pairs):
        obj = dict(pairs)
        _require(len(obj) == len(pairs), "manual_original_duplicate_field")
        return obj

    try:
        record = json.loads(matches[0], object_pairs_hook=unique)
    except ValueError as exc:
        raise GateError("manual_original_json_invalid") from exc
    _require(isinstance(record, dict), "manual_original_json_invalid")
    return record


def _validate(record, selection, kind, first_date, today):
    _require(record.get("version") == VERSION and record.get("work_order_sha256") == SPEC_DIGEST,
             "manual_work_order_mismatch")
    _require(record.get("run_id") == selection["run_id"] and record.get("task") == _TASK
             and record.get("kind") == kind, "manual_run_mismatch")
    _require(all(record.get(k) == selection[k] for k in ("ledger_sha256", "spectra_sha256")),
             "manual_packet_asset_changed")
    name = record.get("reviewer")
    _require(isinstance(name, str) and name.strip() and record.get("human_review") is True and
             record.get("reviewer_role") in ("主审", "PI指定核图人"), "manual_reviewer_missing")
    try:
        reviewed = date.fromisoformat(record.get("review_date", ""))
    except (TypeError, ValueError) as exc:
        raise GateError("manual_date_invalid") from exc
    _require(first_date <= reviewed <= today, "manual_date_stale")
    expected = selection["rows" if kind == "audit" else "spectrum_rows"]
    actual = record.get("reviews")
    _require(isinstance(actual, list) and len(actual) == len(expected) > 0, "manual_review_count")
    lookup = {item["candidate"]: item for item in expected}
    _require(len(lookup) == len(expected), "manual_packet_denominator")
    for row in actual:
        _require(isinstance(row, dict) and isinstance(row.get("candidate"), str), "manual_row_binding")
        item = lookup.pop(row["candidate"], None)
        _require(item is not None and item.keys() <= row.keys() and
                 json.dumps({k: row[k] for k in item}, sort_keys=True) == json.dumps(item, sort_keys=True),
                 "manual_row_binding")
        checked = row.get("checked")
        _require(row.get("decision") == "通过" and isinstance(checked, dict) and
                 all(checked.get(k) is True for k in _CHECKS[kind]), "manual_row_not_signed_pass")


def check_originals(run):
    """Return immutable references only. Do not copy reviewer data into the run."""
    _require(fingerprint(ctl.ROOT / SPEC)["sha256"] == SPEC_DIGEST, "manual_work_order_mismatch")
    selection = ctl.read_json(run / "manual_selection.json")
    _assets(selection, lambda path: _hash(run, path))
    with (run / "rejection_ledger.csv").open(encoding="utf-8-sig", newline="") as stream:
        ids = [r["candidate"] for r in csv.DictReader(stream)]
    _require(all(re.fullmatch(r"seat_\d{2}_k\d{2}", key) for key in ids), "manual_asset_path")
    rows = [ctl.read_json(run / "geometries" / key / "result.json") for key in ids]
    _require(selection == _selection(run, rows), "manual_packet_denominator")
    manifest = ctl.read_json(run / "manifest.json")
    first = datetime.fromisoformat(manifest["end"]).date()
    today = datetime.fromisoformat(ctl.now()).date()
    refs = {"audit": None, "spectrum": None}
    for kind in ("audit", "spectrum"):
        if kind == "spectrum" and not selection["spectrum_rows"]:
            continue
        relative = _original(run.name, kind)
        path = ctl.ROOT / relative
        ctl.check_path(path)
        refs[kind] = path_record(ctl.ROOT, relative)
        _validate(_read_original(path), selection, kind, first, today)
    _require(all(not ref or ref == path_record(ctl.ROOT, ref["path"]) for ref in refs.values()),
             "manual_original_changed_during_seal")
    return refs


def _fixture(number, expected):
    # The synthetic signatures below live only in memory and cannot bind any real run.
    fixture_rows = []
    for i in range(36):
        for k in range(1, 3 if i == 1 else 2):
            ok = i != 1 or k == 2
            key = f"seat_{i:02d}_k{k:02d}"
            fixture_rows.append(dict(seat_id=f"seat_{i:02d}", candidate=key, attempt=k, star=i in _STARS,
                                     accepted=ok, primary_reason="accepted" if ok else "upstream_duplicate",
                                     errors=[] if ok else ["upstream_duplicate"], spectrum_review_required=i == 0))
    wanted = _selected(fixture_rows)
    _require(len(wanted) == 11 and sum("★" in reasons for _, reasons in wanted) == 9,
             "manual_packet_denominator")
    hashes = {"spectra.csv": "spec-fixture", "rejection_ledger.csv": "ledger-fixture"}
    selection = {"version": VERSION, "work_order_sha256": SPEC_DIGEST, "task": _TASK,
                 "run_id": "20261214T000000_fixture", "ledger_sha256": hashes["rejection_ledger.csv"],
                 "spectra_sha256": hashes["spectra.csv"], "rows": [], "spectrum_rows": []}
    for raw, reasons in wanted:
        row = {**raw, "review_reasons": reasons, "member_ids": ["23", "38"], "node_ids": ["1", "2", "3"]}
        for key in ("png", "geometry", "result", "kinematics"):
            path = raw["candidate"] + "/" + key
            hashes[path] = "offline-" + path
            row[key + "_path"] = path
            row[key + "_sha256"] = hashes[path]
        if raw["spectrum_review_required"]:
            row["matrix_id"] = "offline-matrix"
            selection["spectrum_rows"].append(row)
        selection["rows"].append(row)
    kind = "spectrum" if number in (12, 13) else "audit"
    audit = deepcopy(_template(selection, kind))
    at = date(2026, 12, 14)
    audit.update(reviewer="offline fixture", reviewer_role="主审", review_date=at.isoformat(), human_review=True)
    rows = audit["reviews"]
    for row in rows:
        row.update(checked=dict.fromkeys(_CHECKS[kind], True), decision="通过")
    if number == 2:
        rows.pop()
    elif number == 3:
        rows[-1] = deepcopy(rows[0])
    elif number == 4:
        audit["run_id"] = "different"
    elif number == 5:
        audit["work_order_sha256"] = "stale"
    elif number == 6:
        hashes[rows[0]["png_path"]] = "different"
    elif number == 7:
        hashes[rows[0]["geometry_path"]] = "different"
    elif number == 8:
        rows[0]["member_ids"][0] = "42"
    elif number == 9:
        rows[0]["decision"] = "返工"
    elif number == 10:
        audit["review_date"] = "2026-12-13"
    elif number == 11:
        audit["reviewer"] = ""
    elif number == 12:
        rows[0]["matrix_id"] = "different"
    elif number == 13:
        hashes["spectra.csv"] = "different"
    elif number == 14:
        rows[:] = [r for r in rows if r["attempt"] == 1]
    try:
        _assets(selection, hashes.__getitem__)
        _validate(audit, selection, kind, at, at)
        actual = "accepted"
    except GateError as exc:
        actual = str(exc)
    return {"expected": expected, "actual": actual, "passed": actual == expected,
            "kind": kind, "fixture_only": True, "actual_count": len(rows),
            "expected_count": len(selection["spectrum_rows" if kind == "spectrum" else "rows"])}


def fixture_cases():
    from functools import partial
    codes = ("accepted", "manual_review_count", "manual_row_binding", "manual_run_mismatch",
             "manual_work_order_mismatch", "manual_packet_asset_changed", "manual_packet_asset_changed",
             "manual_row_binding", "manual_row_not_signed_pass", "manual_date_stale", "manual_reviewer_missing",
             "manual_row_binding", "manual_packet_asset_changed", "manual_review_count")
    return {f"C-SEAL-{i:02d}": partial(_fixture, i, code) for i, code in enumerate(codes, 1)}
