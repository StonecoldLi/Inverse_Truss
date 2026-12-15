"""Offline controls for the P2.0 entry and resource guards."""

import json
import subprocess
import sys

from .budget_guard import BudgetError, BudgetGuard, mapdl_timeout
from .gate_guard import GateError, LIMITS, SPEC, TASK, VERSION, WRITE_AREAS, path_record, validate_seal


def expect(error_type, expected, action):
    try:
        action()
    except error_type as error:
        if str(error) != expected:
            raise AssertionError(f"Expected {expected}; got {error}") from error
        return {"expected": expected, "actual": str(error), "passed": True}
    raise AssertionError(f"Expected {expected}; accepted")


def controller_attempt(tmp, issue, expected):
    """Drive the real preflight, but replace the process-launching outlet with a counter."""
    from .. import pilot
    from argparse import Namespace
    from unittest.mock import patch
    from .gate_guard import APPROVAL, REVIEWS, REVIEW_NAMES

    run_id, summary_id = "20261214T010101_f001", "20261214T010101_f002"
    runs = tmp / "Phase_2/runs/1.2"
    (tmp / REVIEWS).mkdir(parents=True)
    (tmp / SPEC).write_bytes((pilot.ROOT / SPEC).read_bytes())
    for name in REVIEW_NAMES:
        (tmp / REVIEWS / name).write_text("offline fixture " + name, encoding="utf-8")
    record = dict(decision="APPROVED", version=VERSION, work_order=path_record(tmp, SPEC),
                  reviews=[path_record(tmp, REVIEWS / name) for name in REVIEW_NAMES], limits=LIMITS,
                  write_areas=WRITE_AREAS, tasks=[TASK], hard_stop="P2.0", pi="fixture",
                  date="2026-12-14", origin="offline negative control")
    if issue == "unsigned":
        record["decision"] = "PENDING"
    elif issue == "old":
        record["version"] = "P2-PILOT-V1.1"
    elif issue == "path":
        record["work_order"]["path"] = "other.md"
    (tmp / APPROVAL).write_text(json.dumps(record), encoding="utf-8")
    with BudgetGuard(runs) as ledger:
        ledger.initialize()
    old = runs / ("summary" if issue == "summary" else TASK) / (summary_id if issue == "summary" else run_id)
    if issue in ("summary", "run"):
        old.mkdir(parents=True)
        (old / "prior.json").write_bytes(b"original")
    args = Namespace(command="run", approval=APPROVAL, direct_authorization="prior user text" if issue == "reuse" else None,
                     task=TASK, id=run_id, summary_id=summary_id, retry_from=None, parent=None, recover_budget=False)

    def snapshot():
        return {item.relative_to(runs).as_posix(): path_record(runs, item.relative_to(runs))["sha256"]
                for item in runs.rglob("*") if item.is_file()}

    before = snapshot()
    with patch.object(pilot, "ROOT", tmp), patch.object(pilot, "RUNS", runs), \
            patch.object(pilot, "run_application", side_effect=AssertionError("unexpected launch")) as outlet:
        result = expect(GateError, expected, lambda: pilot.dispatch(args))
    after = snapshot()
    assert before == after and outlet.call_count == 0
    return {**result, "launch_count": outlet.call_count, "new_events": 0, "before": before, "after": after}


def seal_fault(tmp, code):
    from pathlib import Path
    from .review_probes import BASELINE_RUN

    directory = tmp / BASELINE_RUN
    directory.mkdir()
    baseline = Path(__file__).resolve().parents[2] / "runs/1.2/p2_0" / BASELINE_RUN
    seal = json.loads((baseline / "gate.json").read_text(encoding="utf-8"))
    if code == "seal_empty":
        seal["sealed_sha256"] = {}
    elif code == "seal_identity_mismatch":
        seal["run_id"] = "different"
    elif code == "seal_missing_required":
        del seal["sealed_sha256"]["manifest.json"]
    else:
        name = "authority.json"
        data = (baseline / name).read_bytes()
        (directory / name).write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        seal["sealed_sha256"] = {name: seal["sealed_sha256"][name], **seal["sealed_sha256"]}
    (directory / "gate.json").write_text(json.dumps(seal), encoding="utf-8")
    return expect(GateError, code, lambda: validate_seal(directory))


def overwrite_file(tmp):
    from ..pilot import write

    path = tmp / "old.txt"
    write(path, "old")
    try:
        write(path, "new")
    except FileExistsError:
        assert path.read_text(encoding="utf-8") == "old"
        return {"expected": "FileExistsError", "actual": "FileExistsError", "passed": True}
    raise AssertionError("prior file overwritten")


def budget_damage(tmp, defect, expected):
    with BudgetGuard(tmp) as guard:
        guard.initialize()
        guard.reserve("prior", {"cpu_s": 12}, 512)
        guard.start("prior")
        guard.settle("prior", cpu_s=10)
        if defect == "tail":
            # Delete only the last event of this disposable offline fixture.
            (guard.events_dir / "00000004.json").unlink()
        elif defect == "conflict":
            path = guard.events_dir / "00000004.json"
            event = json.loads(path.read_text(encoding="utf-8"))
            event["actual"]["cpu_s"] = 1
            path.write_text(json.dumps(event), encoding="utf-8")
        else:
            manifest = tmp / "p2_0/missing_run/manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("{}", encoding="utf-8")
        before = path_record(tmp, guard.ledger.relative_to(tmp))
        result = expect(BudgetError, expected, guard.recover)
        after = path_record(tmp, guard.ledger.relative_to(tmp))
        assert before == after
        return {**result, "before": before, "after": after}


def mapdl_allowance(tmp, scale, seconds, expected, starts=1, core=0):
    with BudgetGuard(tmp) as book:
        book.initialize()
        if starts == 12 or core:
            book.reserve("used", {"mapdl_starts": 12, "mapdl_s": 12}, 2048, scale="S1")
            book.settle("used", mapdl_starts=12, mapdl_s=12)
        def attempt():
            book.reserve("offline", {"mapdl_starts": starts, "mapdl_s": seconds}, 2048,
                         mapdl_core_reserve=core, scale=scale)
        if expected == "accepted":
            attempt()
            assert book.pending()["offline"]["mapdl_s"] == seconds
            book.settle("offline", mapdl_starts=0, mapdl_s=0)
            result = {"expected": expected, "actual": "accepted", "passed": True}
        else:
            result = expect(BudgetError, expected, attempt)
        return {**result, "scale": scale, "request_s": seconds, "planned_starts": starts,
                "core_reserve": core, "simulated_spent": book.spent(), "real_starts": 0}


def registration_fault(expected):
    from .acceptance import reconcile

    planned = [{"case_id": "fixture", "expected": "bounded"}]
    entry = {"case_id": "fixture", "status": "passed", "result": {"actual": "bounded"}}
    if expected == "empty_registry":
        return expect(ValueError, expected, lambda: reconcile([], []))
    if expected == "wrong_outcome":
        entry["result"]["actual"] = "other_error"
    if expected == "empty_measurement":
        entry["result"] = {}
    if expected == "unregistered":
        entry["case_id"] = "unexpected"
    observed = [] if expected == "missing" else [entry] * (2 if expected == "duplicate" else 1)
    checked = reconcile(planned, observed)
    assert not any(row["status"] == "passed" for row in checked)
    return {"expected": expected, "actual": checked[0]["status"],
            "passed": checked[0]["status"] == expected, "results": checked}


def mapdl_window(_tmp, left):
    return expect(BudgetError, "mapdl_no_start_window", lambda: mapdl_timeout(left, 240))


def budget_recover(tmp):
    with BudgetGuard(tmp) as book:
        book.initialize()
        book.reserve("attempt", {"cpu_s": 5}, 4096)
        book.start("attempt")
    with BudgetGuard(tmp) as reopened:
        evidence = expect(BudgetError, "budget_unsettled", reopened.open)
        reopened.recover()
        assert reopened.spent()["cpu_s"] == 5
        assert not reopened.pending()
    evidence.update(charged_cpu_s=5, pending_after_recovery=0)
    return evidence


def missing_budget(tmp):
    with BudgetGuard(tmp) as book:
        book.initialize()
        book.ledger.unlink()
        return expect(BudgetError, "budget_snapshot_missing", book.open)


def denied_resource(tmp, resource):
    with BudgetGuard(tmp) as book:
        book.initialize()
        if resource == "disk":
            return expect(BudgetError, "disk_reserve_exceeded",
                          lambda: book.reserve("attempt", {"cpu_s": 1}, LIMITS["disk_bytes"]))
        book.reserve("first", {"gpu_s": 7200}, 4096)
        book.settle("first", gpu_s=7200)
        return expect(BudgetError, "gpu_s_reserve_exceeded",
                      lambda: book.reserve("attempt", {"gpu_s": 1}, 4096))


def race_one_start(tmp):
    with BudgetGuard(tmp) as book:
        book.initialize()
        book.reserve("first", {"mapdl_starts": 14, "mapdl_s": 14}, 4096, scale="S1")
        book.settle("first", mapdl_starts=14, mapdl_s=14)
    # Tiny control process performs only offline ledger operations.
    snippets = """
import sys
import time
from Phase_2.src.p2_schema.budget_guard import BudgetGuard, BudgetError
try:
    with BudgetGuard(sys.argv[1]) as book:
        book.open()
        book.reserve(sys.argv[2], {"mapdl_starts": 1, "mapdl_s": 1}, 4096, scale="S1")
        time.sleep(0.25)
        book.settle(sys.argv[2], mapdl_starts=1, mapdl_s=1)
    print("accepted")
except BudgetError as error:
    print(str(error))
"""
    procs = []
    try:
        for rid in ("race_a", "race_b"):
            procs.append(subprocess.Popen([sys.executable, "-B", "-c", snippets, str(tmp), rid],
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        outputs = []
        for process in procs:
            stdout, stderr = process.communicate(timeout=8)
            assert process.returncode == 0, stderr
            outputs.append(stdout.strip())
    finally:
        for process in procs:
            if process.poll() is None:
                process.kill()
                process.communicate()
    assert outputs.count("accepted") == 1 and all(
        item in ("accepted", "budget_lock_busy", "mapdl_starts_reserve_exceeded") for item in outputs)
    with BudgetGuard(tmp) as book:
        book.open()
        assert book.spent()["mapdl_starts"] == 15
    return {"expected": "one offline reservation", "actual": "one offline reservation",
            "workers": outputs, "total_simulated_starts": 15, "passed": True}


CONTROLS = {
    "A-CTRL-UNSIGNED": lambda p: controller_attempt(p, "unsigned", "approval_not_explicit"),
    "A-CTRL-OLD": lambda p: controller_attempt(p, "old", "approval_wrong_version"),
    "A-CTRL-PATH": lambda p: controller_attempt(p, "path", "approval_wrong_path"),
    "A-CTRL-TAMPER": lambda p: seal_fault(p, "seal_fingerprint_mismatch"),
    "A-BUDGET-RACE": race_one_start,
    "A-BUDGET-60": lambda p: mapdl_window(p, 60),
    "A-BUDGET-20": lambda p: mapdl_window(p, 20),
    "A-BUDGET-RECOVER": budget_recover,
    "A-BUDGET-MISSING": missing_budget,
    "A-BUDGET-DISK": lambda p: denied_resource(p, "disk"),
    "A-BUDGET-GPU": lambda p: denied_resource(p, "gpu"),
    "A-BUDGET-IMMUTABLE": lambda p: controller_attempt(p, "run", "duplicate_run_or_summary_id"),
    "A-BUDGET-SUMMARY": lambda p: controller_attempt(p, "summary", "duplicate_run_or_summary_id"),
    "A-BUDGET-WRITE": overwrite_file,
    "A-CTRL-REPLAY": lambda p: controller_attempt(p, "reuse", "direct_authorization_not_reusable"),
    "A-CTRL-EMPTY": lambda p: seal_fault(p, "seal_empty"),
    "A-CTRL-MISSING": lambda p: seal_fault(p, "seal_missing_required"),
    "A-CTRL-WRONG-RUN": lambda p: seal_fault(p, "seal_identity_mismatch"),
    "A-BUDGET-TAIL": lambda p: budget_damage(p, "tail", "budget_history_truncated"),
    "A-BUDGET-CONFLICT": lambda p: budget_damage(p, "conflict", "budget_history_conflict"),
    "A-BUDGET-MISSING-RUN": lambda p: budget_damage(p, "missing", "budget_history_run_missing"),
    "A-BUDGET-12": lambda p: mapdl_allowance(p, "S1", 12, "mapdl_starts_reserve_exceeded", starts=12),
    "A-BUDGET-CORE": lambda p: mapdl_allowance(p, "S1", 1, "mapdl_starts_reserve_exceeded", core=3),
    "A-BUDGET-S4": lambda p: mapdl_allowance(p, "S4", 241, "mapdl_seconds_reserve_exceeded"),
    "A-BUDGET-S5": lambda p: mapdl_allowance(p, "S5", 480, "accepted"),
    "A-BUDGET-S5-OVER": lambda p: mapdl_allowance(p, "S5", 481, "mapdl_seconds_reserve_exceeded"),
    "A-BUDGET-S1": lambda p: mapdl_allowance(p, "S1", 240, "accepted"),
    "A-REG-DROP": lambda p: registration_fault("missing"),
    "A-REG-REPLACE": lambda p: registration_fault("unregistered"),
    "A-REG-REASON": lambda p: registration_fault("wrong_outcome"),
    "A-REG-EMPTY": lambda p: registration_fault("empty_measurement"),
    "A-REG-DUP": lambda p: registration_fault("duplicate"),
    "A-REG-ZERO": lambda p: registration_fault("empty_registry"),
}
