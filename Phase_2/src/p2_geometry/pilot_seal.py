"""Read-only preconditions for sealing Gate C. No execution or signing authority here."""

from collections import Counter
from datetime import datetime
from functools import partial
from pathlib import Path

from .. import pilot as ctl
from ..p2_schema import gate_guard as guard
from ..p2_schema.review_probes import BASELINE_RUN, BASELINE_GATE, CARDS_GATE
from . import manual_gate, pilot_review
from .pilot_sampler import A_ID, B_ID, TASK, require


SUPPLEMENT = guard.REVIEWS / "pi_approval_record_supplement_20261215_P2.1A.md"
SUPPLEMENT_HASH = "34673558C2E5C760638F9B7A56A3258E46E60DEC1C716F5C5AAE2BFCD31B1741"
B_ROOT = ctl.RUNS / guard.CARDS_TASK / B_ID
A_ROOT = ctl.RUNS / guard.TASK / A_ID
ORIGINAL_A_ROOT = ctl.RUNS / guard.TASK / BASELINE_RUN


def _ref(path):
    ctl.check_path(path)
    return guard.path_record(ctl.ROOT, path.relative_to(ctl.ROOT))


def _parents():
    parent = ctl.read_json(B_ROOT / "dependencies.json")
    prior = _ref(ORIGINAL_A_ROOT / "gate.json")
    require(prior["sha256"] == BASELINE_GATE and parent.get("id") == BASELINE_RUN
            and parent.get("task") == guard.TASK and parent.get("status") == "通过"
            and prior in parent.get("verified", [])
            and [parent] == ctl.read_json(B_ROOT / "manifest.json")["dependencies"],
            "b_original_parent_mismatch")
    guard.validate_seal(ORIGINAL_A_ROOT)
    return parent


def _b_record():
    original = ctl.ROOT / manual_gate.audit_path(B_ID)
    before = _ref(original)
    parsed = manual_gate.parse_audit(original)
    require(parsed == pilot_review._read_original(original) and _ref(original) == before,
            "manual_original_changed_during_seal")
    return before, parsed


def _b_original():
    """Independently join each of the 18 signed rows back to the selected card node and bars."""
    before, parsed = _b_record()
    packet = ctl.read_json(B_ROOT / "manual_selection.json")
    first = datetime.fromisoformat(ctl.read_json(B_ROOT / "manifest.json")["end"]).date()
    today = datetime.fromisoformat(ctl.now()).date()
    checked = manual_gate.validate_audit(parsed, packet["rows"], B_ID, first, today,
                                       lambda path: _ref(B_ROOT / path)["sha256"])
    figures = {figure["path"]: figure for figure in packet["figures"]}
    require(len(figures) == len(packet["figures"]) == 21, "b_figure_denominator")
    for name, figure in figures.items():
        asset = _ref(B_ROOT / name)
        require(asset["sha256"] == figure["sha256"] and asset["bytes"] == figure["bytes"],
                "b_figure_changed")
    for family in sorted(manual_gate.CARD_NAMES):
        g = ctl.read_json(B_ROOT / "cards" / family / "geometry.json")["l1"]
        coords = dict(zip(g["node_ids"], g["xyz_m"], strict=True))
        top = {str(1+i*6+j): "boundary" if i in (0, 6) or j in (0, 5) else "interior"
               for i in range(7) for j in range(6)}
        for row in (r for r in packet["rows"] if r["card"] == family):
            key = row["node_id"]
            incident = [member["id"] for member in g["members"] if key in member["ends"]]
            require(row["geometry_path"] == f"cards/{family}/geometry.json"
                    and row["geometry_id"] == g["geometry_id"] and row["xyz_m"] == coords[key]
                    and row["layer"] == "upper" and row["position"] == top[key]
                    and Counter(row["incident_member_ids"]) == Counter(incident)
                    and row["overview_png_path"] == f"cards/{family}/four_views.png"
                    and row["overview_png_sha256"] == figures[row["overview_png_path"]]["sha256"]
                    and row["png_sha256"] == figures[row["png_path"]]["sha256"]
                    and row["figure_id"] == figures[row["png_path"]]["figure_id"]
                    and figures[row["png_path"]]["node_id"] == key, "b_manual_node_binding")
    require(before == _ref(ctl.ROOT / before["path"]), "manual_original_changed_during_seal")
    return before | checked


def _attachment_records(obj):
    if isinstance(obj, list):
        for value in obj:
            yield from _attachment_records(value)
    elif isinstance(obj, dict):
        if set(obj) == {"path", "bytes", "sha256", "present"}:
            yield obj
        else:
            for value in obj.values():
                yield from _attachment_records(value)


def approval_facts():
    """Verify the PI supplement and original attachments, never mint a seal or permission."""
    from . import pilot_control

    supplement = _ref(ctl.ROOT / SUPPLEMENT)
    require(supplement["sha256"] == SUPPLEMENT_HASH, "result_supplement_hash")
    doc = pilot_review._read_original(ctl.ROOT / SUPPLEMENT)
    require(doc.get("record_type") == "result_approval_supplement"
            and doc["version"] == guard.VERSION and doc["decision"] == "APPROVED"
            and doc["work_order"] == _ref(ctl.ROOT / guard.SPEC)
            and doc["work_order"]["sha256"] == guard.SPEC_DIGEST
            and doc["tasks"] == [guard.TASK, guard.CARDS_TASK]
            and doc["authorize_new_execution"] is False and doc["authorize_next_task"] is False
            and doc["original_work_order_terms"]["limits"] == guard.LIMITS
            and doc["original_work_order_terms"]["write_areas"] == guard.WRITE_AREAS,
            "result_supplement_scope")
    attachments = list(_attachment_records(doc))
    for row in attachments:
        path = Path(row["path"])
        require(not path.is_absolute() and ".." not in path.parts
                and row == _ref(ctl.ROOT / path), "result_attachment_mismatch")
    a, b = doc["results"]
    require((a["task"], a["run_id"], a["summary_id"]) == (guard.TASK, A_ID, "20261214T215458_14f9e3ec")
            and (b["task"], b["run_id"], b["summary_id"]) == (guard.CARDS_TASK, B_ID, "20261213T225951_866fd84d")
            and a["decision"] == b["decision"] == "APPROVED"
            and a["gate"] == _ref(A_ROOT / "gate.json")
            and b["gate_at_transcription"] == _ref(B_ROOT / "gate_pending.json")
            and b["gate_at_transcription"]["sha256"] == CARDS_GATE
            and b["original_parent_gate"] == _ref(ORIGINAL_A_ROOT / "gate.json")
            and b["original_parent_run_id"] == _parents()["id"]
            and b["manual_selection"] == _ref(B_ROOT / "manual_selection.json"),
            "result_supplement_run")
    guard.validate_seal(A_ROOT)
    status = pilot_control.verify_cards(B_ROOT)
    audit = _b_original()
    require(audit["signed_count"] == b["checked_nodes"] == b["passed_nodes"] == 18
            and audit["reviewer"] == doc["pi"] and audit["review_date"] == doc["date"]
            and all(audit[key] == value for key, value in b["manual_audit"].items())
            and _ref(ctl.ROOT / SUPPLEMENT) == supplement, "result_supplement_manual_binding")
    return {"signed_count": audit["signed_count"], "supplement": supplement,
            "attachments": attachments, "manual_audit": b["manual_audit"],
            "reviewer": audit["reviewer"], "review_date": audit["review_date"],
            "A": A_ID, "B": B_ID, "B_original_A": BASELINE_RUN, "B_on_disk": status,
            "decision": doc["decision"], "scope": doc["scope"], "hard_stop": doc["hard_stop"],
            "authorize_new_execution": False, "authorize_next_task": False, "authorize_seal": False}


def _b_seal():
    require((B_ROOT / "gate.json").is_file(), "upstream_B_unsealed")
    gate = guard.validate_seal(B_ROOT, guard.CARDS_TASK)
    prior = ctl.read_json(B_ROOT / "gate_pending.json")
    refs = {name: _ref(B_ROOT / name) for name in ("gate.json", "manual_audit_ref.json", "gate_pending.json")}
    sealed = prior["sealed_sha256"] | {k: refs[k]["sha256"] for k in ("manual_audit_ref.json", "gate_pending.json")}
    require(refs["gate_pending.json"]["sha256"] == CARDS_GATE and gate["sealed_sha256"] == sealed
            and gate.get("authorize_next_task") is False and gate["review_expected"] == gate["review_done"] == 18,
            "upstream_B_seal_binding")
    return refs, ctl.read_json(B_ROOT / "manual_audit_ref.json")


def _packet(run, authority, current):
    manifest = ctl.read_json(run / "manifest.json")
    old = ctl.read_json(run / "authority.json")
    prior = ctl.read_json(run / "dependencies.json")
    pending = ctl.read_json(run / "gate_pending.json")
    require(manifest["task"] == pending["task"] == old["task"] == TASK
            and manifest["version"] == pending["version"] == guard.VERSION
            and manifest["run_id"] == pending["run_id"] == run.name
            and pending["technical_status"] == "待复核" and pending["review_done"] == 0
            and pending["authorize_next_task"] is False and old == manifest["authority"]
            and old["work_order"] == authority["work_order"]
            and pending["archive_approval_passed"] is old["archive_passed"],
            "c_execution_identity")
    require(manifest["dependencies"] == prior
            and prior["A"] == current["A"] == A_ID and prior["B"] == current["B"] == B_ID
            and prior["A_technical_status"] == current["A_technical_status"] == "通过"
            and prior["B_original_A"] == current["B_original_A"] == _parents()
            and all(row in current["originals"] for row in prior["originals"]),
            "c_upstream_changed")
    # Compare the original waiting package as well as the eventual final seal.
    # The only files added by sealing itself are excluded from this projection.
    entries = {p.relative_to(run).as_posix(): _ref(p)["sha256"] for p in run.rglob("*") if p.is_file()
               and p not in (run / "gate.json", run / "gate_pending.json", run / "manual_audit_ref.json")}
    require(pending["sealed_sha256"] == entries, "c_pending_binding")
    manual = ctl.read_json(run / "manual_selection.json")
    require(pending["review_expected"] == manifest["accounting"]["audit_expected"] == len(manual["rows"]) > 0,
            "manual_packet_denominator")
    return {"pending": _ref(run / "gate_pending.json"), "selection": _ref(run / "manual_selection.json"),
            "review_count": len(manual["rows"]), "spectrum_count": len(manual["spectrum_rows"]),
            "archive_passed_at_execution": old["archive_passed"], "run_id": run.name}


def prerequisites(run, authority):
    """Check all existing prerequisites before the first append, or on later verification."""
    from . import pilot_control

    run = Path(run)
    ctl.check_path(run)
    require(run.parent == ctl.RUNS / TASK and ctl.new_id(run.name) == run.name, "c_folder_out_of_scope")
    current = guard.authorization(ctl.ROOT, guard.APPROVAL, None, TASK)
    require(current["archive_passed"] is True and current == authority, "approval_binding_changed")
    dependency = pilot_control.upstream(current)
    verified = dependency["B_on_disk"]
    require(verified["run_id"] == B_ID and verified["technical_status"] == "通过"
            and verified["manual_signed"] == verified["manual_expected"] == 18, "upstream_B_unsealed")
    c_checks = _packet(run, current, dependency)
    b_files, saved_ref = _b_seal()
    audit = _b_original()
    require(saved_ref == audit and audit["signed_count"] == 18, "b_manual_reference_mismatch")
    refs = pilot_review.check_originals(run)
    require(refs["audit"] and refs["audit"]["present"] and bool(refs["spectrum"]) == bool(c_checks["spectrum_count"]),
            "c_manual_reference_mismatch")
    require(current == guard.authorization(ctl.ROOT, guard.APPROVAL, None, TASK), "approval_binding_changed")
    return {"run_id": run.name, "seal_authority": current, "execution_authority_ref": _ref(run / "authority.json"),
            "upstream": dependency, "B": {"files": b_files, "audit": audit}, "C": c_checks, "refs": refs}


def _fixture(mode, expected):
    """Exercise the production prerequisite path using read-only boundary test doubles.

    No signed file, gate, new summary, synthetic reviewer item or approval is persisted.
    The original B review and its packet are read and checked by the real validators.
    """
    import sys
    from datetime import date
    from unittest.mock import patch
    from . import pilot_control

    if mode == "facts":
        facts = approval_facts()
        assert facts["signed_count"] == 18 and not facts["authorize_seal"] and not facts["authorize_new_execution"]
        return {"expected": expected, "actual": "accept", "passed": expected == "accept",
                "supplement": facts["supplement"], "B_signed": facts["signed_count"],
                "attachment_count": len(facts["attachments"]), "authorize_seal": False}

    module = sys.modules[__name__]
    run = ctl.RUNS / TASK / "20261214T235423_e9ba3dd7"
    authority = {"task": TASK, "archive_passed": True, "mode": "offline_test_double",
                 "work_order": _ref(ctl.ROOT / guard.SPEC)}
    dependency = ctl.read_json(run / "dependencies.json")
    b_status = dependency["B_on_disk"]
    b_status.update(technical_status="待复核" if mode == "pending" else "通过",
                    manual_signed=0 if mode == "pending" else 18)
    before, b_source = _b_record()
    b_reference = before | {key: b_source[key] for key in ("reviewer", "reviewer_role", "review_date")}
    b_reference.update(signed_count=18)
    if mode == "b17":
        b_source["reviews"].pop()
    elif mode == "run":
        b_source["run_id"] = "20261213T000000_wrong"
    elif mode == "hash":
        b_reference["sha256"] = "0" * 64

    # Only the shape of the C selection matters for this count test. The sealed
    # packet ID and reviewer identities are never used as dummy attestations.
    def c_originals(_run):
        fake = {"task": TASK, "run_id": "20261214T000000_fixture", "version": guard.VERSION,
                "work_order_sha256": guard.SPEC_DIGEST, "ledger_sha256": "fixture", "spectra_sha256": "fixture",
                "rows": [{"candidate": f"fixture_{i}"} for i in range(11)]}
        record = pilot_review._template(fake, "audit")
        record.update(human_review=True, reviewer="offline test", reviewer_role="主审", review_date="2026-12-15")
        for item in record["reviews"]:
            item.update(decision="通过", checked=dict.fromkeys(item["checked"], True))
        if mode == "c10":
            record["reviews"].pop()
        pilot_review._validate(record, fake, "audit", date(2026, 12, 14), date(2026, 12, 15))
        return {"audit": {"present": True, "path": "fixture"}, "spectrum": None}

    with (patch.object(guard, "authorization", return_value=authority) as auth,
          patch.object(pilot_control, "upstream", return_value=dependency) as upstream,
          patch.object(module, "_b_seal", return_value=({}, b_reference)),
          patch.object(module, "_b_record", return_value=(before, b_source)),
          patch.object(pilot_review, "check_originals", side_effect=c_originals) as c_check,
          patch.object(ctl, "write", side_effect=AssertionError("unexpected seal write")) as writes):
        try:
            checked = prerequisites(run, authority)
            assert checked["C"]["review_count"] == 11 and checked["B"]["audit"]["signed_count"] == 18
            assert checked["seal_authority"] == authority and auth.call_count == 2
            actual = "accept"
        except guard.GateError as exc:
            actual = str(exc)
        assert upstream.call_count == 1 and c_check.call_count == int(mode in ("ok", "c10"))
        assert writes.call_count == 0
        return {"expected": expected, "actual": actual, "passed": actual == expected, "offline": True,
                "authorization_checks": auth.call_count, "upstream_checks": upstream.call_count,
                "c_review_checks": c_check.call_count, "writes": writes.call_count}


def fixture_cases():
    return {"C-SEAL-OK": partial(_fixture, "ok", "accept"),
            "C-SEAL-PENDING": partial(_fixture, "pending", "upstream_B_unsealed"),
            "C-SEAL-B17": partial(_fixture, "b17", "manual_review_count"),
            "C-SEAL-B-RUN": partial(_fixture, "run", "manual_run_mismatch"),
            "C-SEAL-B-HASH": partial(_fixture, "hash", "b_manual_reference_mismatch"),
            "C-SEAL-C10": partial(_fixture, "c10", "manual_review_count"),
            "C-SEAL-FACTS": partial(_fixture, "facts", "accept")}
