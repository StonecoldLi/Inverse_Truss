"""Gate C write-ahead attempt records. Recovery accounts for unfinished work and never resumes it."""
from functools import partial
import os
from pathlib import Path
import subprocess
import sys

from .. import pilot as ctl
from ..p2_schema.budget_guard import encode
from ..p2_schema.gate_guard import GateError, VERSION, fingerprint


def _check(condition, message):
    if not condition:
        raise GateError(message)


def _publish(path, write):
    # Windows rename publishes an entire file atomically and refuses an existing
    # destination. The controller is the sole owner of this run directory.
    ctl.check_path(path)
    temp = path.with_name("." + path.name + ".tmp")
    # A killed writer may have left a partial ledger. Keep it as evidence and
    # publish the parent's reconstruction through a different staging file.
    serial = 0
    while temp.exists():
        serial += 1
        temp = path.with_name(f".{path.name}.{serial}.tmp")
    ctl.check_path(temp)
    _check(not path.exists(), "attempt_output_already_published")
    write(temp)
    with temp.open("r+b") as handle:
        os.fsync(handle.fileno())
    os.rename(temp, path)


def publish_json(path, data):
    _publish(path, lambda tmp: ctl.write(tmp, encode(data)))


def publish_table(path, rows):
    _publish(path, lambda tmp: ctl.table(tmp, rows, None if rows else
             ("candidate", "key", "attempt", "accepted", "primary_reason", "attempt_status")))


def _hash(path):
    return fingerprint(path)["sha256"]


def _identity(seat, k):
    index = seat["index"]
    _check(type(index) is int and 0 <= index < 36 and seat["seat_id"] == f"seat_{index:02d}"
           and type(k) is int and 1 <= k <= 20, "invalid_attempt_identity")
    return dict(**seat, candidate=f"seat_{index:02d}_k{k:02d}", attempt=k, key=[22, 1, index, k])


def _bound(record, identity):
    return all(record.get(key) == value for key, value in identity.items())


def exception_row(exc, prior=(), code="trial_exception"):
    """Identifiers come from the control flow, never the text of an exception."""
    errors = list(prior) + [code]
    return dict(accepted=False, decision_source="exception", primary_reason=errors[0],
                errors=errors, exception=type(exc).__name__, exception_message=str(exc),
                exception_code=str(getattr(exc, "code", "")))


class AttemptJournal:
    """A started key is consumed even if power is lost before a single draw."""

    def __init__(self, run):
        self.run = Path(run)
        self.root = self.run / "attempt_events"
        ctl.check_path(self.root)
        _check(not self.root.exists() and not any((self.run / name).exists() for name in
               ("gate.json", "gate_pending.json", "manifest.json", "interruption.json")),
               "attempt_run_not_reusable")
        self.root.mkdir(exist_ok=False)
        self.previous, self.sequence, self.active = None, 0, None

    def begin(self, seat, k):
        _check(self.active is None and not (self.run / "interruption.json").exists(),
               "attempt_run_not_reusable")
        identity = _identity(seat, k)
        name = identity["candidate"]
        self.directory = self.run / "geometries" / name
        self.start = self.root / (name + ".start.json")
        start = dict(version=VERSION, run_id=self.run.name, sequence=self.sequence, at=ctl.now(),
                     previous_verdict_sha256=self.previous, seat=seat, identity=identity, status="started")
        publish_json(self.start, start)
        self.active = identity

    def finish(self, row):
        _check(self.active is not None, "attempt_not_started")
        identity = self.active
        for key, value in identity.items():
            _check(row.setdefault(key, value) == value, "result_not_bound_to_attempt")
        row.setdefault("geometry_ok", False)
        row.setdefault("kinematics_ok", False)
        row.setdefault("split_ok", False)
        row.setdefault("process_peak_bytes", 0)
        row["attempt_status"] = "accepted" if row["accepted"] else "rejected"
        source = self.directory / "input.json"
        if source.exists():
            _check(_bound(ctl.read_json(source), identity), "input_not_bound_to_attempt")
        else:
            _check(row["disposition"] == "exception_no_retry", "attempt_input_missing")
        result = self.directory / "result.json"
        publish_json(result, row)
        stamp = dict(version=VERSION, at=ctl.now(), run_id=self.run.name, sequence=self.sequence,
                     key=identity["key"], candidate=identity["candidate"], start_sha256=_hash(self.start),
                     input_sha256=_hash(source), result_sha256=_hash(result),
                     disposition=row["disposition"], status=row["attempt_status"])
        path = self.root / (identity["candidate"] + ".verdict.json")
        publish_json(path, stamp)
        self.previous = _hash(path)
        self.sequence += 1
        self.active = None


def started_count(run):
    """Include pre-draw starts and older packages which only recorded inputs."""
    run = Path(run)
    started = {path.name.removesuffix(".start.json") for path in (run / "attempt_events").glob("*.start.json")}
    started.update(path.parent.name for path in run.glob("geometries/*/input.json"))
    return len(started)


def _rows(run):
    root = run / "attempt_events"
    _check(root.is_dir(), "attempt_journal_missing")
    starts = sorted(root.glob("*.start.json"))
    expected, previous, pending = set(), None, False
    rows = []
    for seq, path in enumerate(starts):
        _check(not pending, "attempt_after_pending")
        start = ctl.read_json(path)
        identity = start["identity"]
        name = identity["candidate"]
        _check(start["run_id"] == run.name and start["version"] == VERSION and start["status"] == "started"
               and identity == _identity(start["seat"], identity["attempt"])
               and path.name == name + ".start.json" and start["sequence"] == seq
               and start["previous_verdict_sha256"] == previous, "attempt_chain_mismatch")
        if rows:
            prior = rows[-1]
            advance = prior["disposition"] == "accept"
            _check((advance or prior["disposition"] == "retry") and
                   identity["index"] == prior["index"] + int(advance) and
                   identity["attempt"] == (1 if advance else prior["attempt"] + 1),
                   "attempt_schedule_gap")
        else:
            _check(identity["attempt"] == 1, "attempt_schedule_gap")
        directory = run / "geometries" / name
        expected.add(name)
        input_path, output = directory / "input.json", directory / "result.json"
        verdict_path = root / (name + ".verdict.json")
        source = ctl.read_json(input_path) if input_path.is_file() else None
        result = ctl.read_json(output) if output.is_file() else None
        _check(source is None or _bound(source, identity), "attempt_source_changed")
        _check(result is None or _bound(result, identity), "attempt_result_changed")
        if not verdict_path.is_file():
            # Even a complete-looking result cannot serve as the decision.
            pending = True
            row = dict(result or source or identity)
            row.update(accepted=False, attempt_status="pending", disposition="frozen",
                       primary_reason="attempt_interrupted", provisional_errors=row.get("errors", []),
                       errors=["attempt_interrupted"], input_present=source is not None,
                       result_present=result is not None, input_sha256=_hash(input_path),
                       uncommitted_result_sha256=_hash(output), start_sha256=_hash(path))
        else:
            verdict = ctl.read_json(verdict_path)
            _check(result is not None and type(result["accepted"]) is bool
                   and (source is not None or result["disposition"] == "exception_no_retry")
                   and verdict["sequence"] == seq and verdict["key"] == identity["key"]
                   and verdict["version"] == VERSION and verdict["run_id"] == run.name
                   and verdict["candidate"] == name and verdict["start_sha256"] == _hash(path)
                   and verdict["input_sha256"] == _hash(input_path) and verdict["result_sha256"] == _hash(output)
                   and verdict["status"] == result["attempt_status"] == ("accepted" if result["accepted"] else "rejected")
                   and verdict["disposition"] == result["disposition"]
                   and (verdict["disposition"] == "accept") == result["accepted"], "attempt_verdict_mismatch")
            previous, row = _hash(verdict_path), result
        rows.append(row)
    _check(all(item.name.removesuffix(".verdict.json") in expected for item in root.glob("*.verdict.json"))
           and all(item.parent.name in expected for file in ("input.json", "result.json")
                   for item in run.glob("geometries/*/" + file)), "attempt_without_start")
    return rows


def committed_rows(run):
    """Reconcile in draw order before publishing the final ledger or accepting a fresh run."""
    run = Path(run)
    _check(not (run / "interruption.json").exists(), "attempt_run_frozen")
    rows = _rows(run)
    _check(rows and not any(r["attempt_status"] == "pending" for r in rows), "unsettled_attempts")
    return rows


def export_interrupted(run, reason):
    """Parent process only, after the worker has stopped and before sealing a failed run."""
    run = Path(run)
    _check(not any((run / f).exists() for f in ("gate.json", "gate_pending.json", "interruption.json")),
           "attempt_run_not_reusable")
    rows = _rows(run)
    pending = [row["key"] for row in rows if row["attempt_status"] == "pending"]
    ledger = run / "rejection_ledger.csv"
    if not ledger.exists():
        publish_table(ledger, rows)
    else:
        _check(not pending, "premature_attempt_ledger")
    report = dict(status="pending_attempt_frozen" if pending else "run_frozen",
                  attempts=len(rows), accepted=sum(r["attempt_status"] == "accepted" for r in rows),
                  rejected=sum(r["attempt_status"] == "rejected" for r in rows),
                  pending=len(pending), pending_keys=pending, released=0, reason=str(reason), at=ctl.now(),
                  ledger_path=ledger.name, ledger_sha256=_hash(ledger), resume_allowed=False)
    _check(report["attempts"] == report["accepted"] + report["rejected"] + report["pending"]
           == started_count(run), "interrupted_attempt_count")
    publish_json(run / "interruption.json", report)
    return report


# This script is used only in disposable pytest directories. It exercises the real
# scheduler and stops the worker without unwinding Python stack frames.
_INTERRUPT = """
import os
import sys
from pathlib import Path
from Phase_2.src.p2_geometry import pilot_sampler as sampler, pilot_journal as journal
run = Path(sys.argv[1])
mode = sys.argv[2]
items = [{"index":i, "seat_id":f"seat_{i:02d}", "family":"F1"} for i in range(2)]
original = journal.publish_json
def terminate_at_boundary(path, data):
    original(path, data)
    if path.name == "seat_01_k01.start.json" and mode == "start":
        os._exit(86)
    if path.parent.name == "seat_01_k01" and path.name == mode + ".json":
        os._exit(86)
journal.publish_json = terminate_at_boundary
def trial(seat, k):
    ident = journal._identity(seat,k)
    directory = run / "geometries" / ident["candidate"]
    journal.publish_json(directory / "input.json", ident | {"simulated": True, "a_m": 3.0})
    return ident | {"simulated":True, "accepted":True, "errors":[], "primary_reason":"accepted",
                    "a_m":3.0, "decision_source":"split"}
sampler.schedule(items,trial,run=run)
raise RuntimeError("fault injection was not reached")
"""


def _interrupt_case(mode, tmp_path):
    from .pilot_sampler import read_table
    run = tmp_path / "offline"
    ctl.check_path(run)
    run.mkdir(exist_ok=False)
    proc = subprocess.run([sys.executable, "-B", "-c", _INTERRUPT, str(run), mode], cwd=ctl.ROOT,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=25, check=False)
    ctl.write(run / "fault.log", proc.stdout)
    assert proc.returncode == 86, proc.stdout.decode("utf-8", "replace")[-800:]
    hashes = {file.relative_to(run).as_posix(): _hash(file) for file in run.rglob("*") if file.is_file()}
    report = export_interrupted(run, "deliberate test worker interruption after " + mode)
    rows = read_table(run / report["ledger_path"])
    assert [r["attempt_status"] for r in rows] == ["accepted", "pending"]
    assert report["attempts"] == 2 and report["accepted"] == 1 and report["pending"] == 1
    assert report["released"] == report["rejected"] == 0 and report["pending_keys"] == [[22, 1, 1, 1]]
    assert rows[1]["accepted"] == "False" and rows[1]["input_present"] == str(mode != "start")
    assert rows[1]["result_present"] == str(mode == "result")
    assert all(_hash(run/file) == digest for file, digest in hashes.items())
    denied = []
    for check in (committed_rows, AttemptJournal):
        try:
            check(run)
        except GateError as error:
            denied.append(str(error))
    assert denied == ["attempt_run_frozen", "attempt_run_not_reusable"]
    return {"actual": report["status"], "passed": True, "detail": report,
            "input_present": rows[1]["input_present"], "result_present": rows[1]["result_present"],
            "uncommitted_result_sha256": rows[1]["uncommitted_result_sha256"], "frozen": denied,
            "worker_exit": proc.returncode, "post_recovery_hashes_identical": True}


def _stop_case(mode, tmp_path):
    from .pilot_sampler import schedule
    run = tmp_path / "offline"
    ctl.check_path(run)
    run.mkdir(exist_ok=False)
    calls = []
    seats = [{"index": i, "seat_id": f"seat_{i:02d}", "family": "F1"} for i in range(3)]

    def trial(seat, k):
        calls.append([seat["index"], k])
        identity = _identity(seat, k)
        publish_json(run / "geometries" / identity["candidate"] / "input.json",
                     identity | {"simulated": True, "a_m": 3.0})
        error = "tube_clearance_violation"
        if mode == "exception":
            raise ValueError(error)
        if k == 2:
            return dict(accepted=True, errors=[], primary_reason="accepted", simulated=True)
        row = dict(accepted=False, errors=[error], primary_reason=error, simulated=True,
                   decision_source="geometry")
        if mode == "repeat":
            row.update(min_clearance_margin_m=-0.001, min_margin_member_a="1", min_margin_member_b="2")
        return row

    accepted, outcome = schedule(seats, trial, run=run)
    rows = committed_rows(run)
    assert len(calls) == len(rows) == started_count(run)
    if mode == "repeat":
        assert calls == [[0, 1], [0, 2], [1, 1]] and len(accepted) == 1
        assert rows[-1]["repeated_defect"] == "tube_clearance_violation"
        assert rows[-1]["previous_defect_seat"] == "seat_00"
        assert [row["disposition"] for row in rows[:2]] == ["retry", "accept"]
    else:
        assert calls == [[0, 1]] and not accepted
        if mode == "exception":
            assert rows[0]["exception_message"] == "tube_clearance_violation"
            assert rows[0]["decision_source"] == "exception" and rows[0]["errors"] == ["trial_exception"]
    return dict(actual=outcome, passed=True, detail={"calls": calls, "accepted": len(accepted),
                                                    "last_record": rows[-1]})


def fixture_cases():
    """Each fixture receives the controller's isolated pytest tmp_path."""
    return {"C-J-START": partial(_interrupt_case, "start"),
            "C-J-INPUT": partial(_interrupt_case, "input"),
            "C-J-RESULT": partial(_interrupt_case, "result"),
            "C-J-EXCEPTION": partial(_stop_case, "exception"),
            "C-J-BARE": partial(_stop_case, "bare"),
            "C-J-REPEAT": partial(_stop_case, "repeat")}
