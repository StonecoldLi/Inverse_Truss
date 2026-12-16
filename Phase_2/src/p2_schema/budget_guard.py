"""An append-only, exclusive P2.0 budget journal. MAPDL/GPU branches are guards only."""

import hashlib
import json
import msvcrt
import math
import os
import time
import uuid
from datetime import datetime
from pathlib import Path

from .gate_guard import LIMITS

RESOURCE_KEYS = ("cpu_s", "gpu_s", "mapdl_s", "mapdl_starts")
ZERO = dict.fromkeys(RESOURCE_KEYS, 0)
CLOSING_BYTES = 1024 * 1024


class BudgetError(RuntimeError):
    pass


def logical_bytes(path):
    """One physical traversal. Reparse points cannot create aliases into the tree.

    On Windows scandir already has sizes and file attributes. Avoid opening
    thousands of paths during each heartbeat. Transient solver files may vanish.
    """
    base = Path(path)
    if not base.exists():
        return 0
    if getattr(base.lstat(), "st_file_attributes", 0) & 1024:
        raise BudgetError("reparse_point_in_budget_tree")
    stack=[base]
    size=0
    while stack:
        current=stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        stat=entry.stat(follow_symlinks=False)
                        if getattr(stat, "st_file_attributes", 0) & 1024 or entry.is_symlink():
                            raise BudgetError("reparse_point_in_budget_tree")
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        else:
                            size+=stat.st_size
                    except FileNotFoundError:
                        continue
        except FileNotFoundError:
            if current==base:
                raise
    return size


def encode(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


class BudgetGuard:
    def __init__(self, run_root, limits=None):
        self.run_root = Path(run_root)
        self.base = self.run_root / "_budget"
        self.events_dir = self.base / "events"
        self.ledger = self.base / "budget_ledger.json"
        self.limits = LIMITS if limits is None else limits
        self.lock = None
        self.events = []
        self.peak = 0

    def __enter__(self):
        self.base.mkdir(parents=True, exist_ok=True)
        self.lock = (self.base / "exclusive.lock").open("a+b")
        self.lock.seek(0)
        try:
            msvcrt.locking(self.lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            self.lock.close()
            raise BudgetError("budget_lock_busy") from error
        return self

    def __exit__(self, *_):
        self.lock.seek(0)
        try:
            msvcrt.locking(self.lock.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self.lock.close()

    def initialize(self):
        if self.ledger.exists() or any(self.events_dir.glob("*.json")):
            raise BudgetError("budget_already_initialized")
        if any(entry.name not in {"_budget", "summary"} for entry in self.run_root.iterdir()):
            raise BudgetError("budget_missing_with_run_history")
        self.ensure_disk(CLOSING_BYTES)
        self.events_dir.mkdir(exist_ok=True)
        self.add("initialize", limits=self.limits)

    def _load_events(self):
        try:
            paths = sorted(self.events_dir.glob("*.json"))
            self.events = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        except (OSError, ValueError) as error:
            raise BudgetError("budget_corrupt") from error
        if not self.events or self.events[0].get("kind") != "initialize" or self.events[0].get("limits") != self.limits:
            raise BudgetError("budget_limits_or_history_invalid")
        chain = hashlib.sha256()
        for n, (event, path) in enumerate(zip(self.events, paths, strict=True)):
            if event.get("seq") != n or path.name != f"{n:08d}.json":
                raise BudgetError("budget_event_gap")
            if "previous_digest" in event and event["previous_digest"] != chain.hexdigest():
                raise BudgetError("budget_event_chain_mismatch")
            chain.update(encode(event))
        self.peak = max(event["disk_bytes"] for event in self.events)

    def _read_ledger(self):
        if not self.ledger.is_file():
            raise BudgetError("budget_snapshot_missing")
        try:
            return json.loads(self.ledger.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise BudgetError("budget_corrupt") from error

    def open(self):
        saved = self._read_ledger()
        self._load_events()
        if saved != self.snapshot():
            raise BudgetError("budget_snapshot_mismatch")
        if self.pending():
            raise BudgetError("budget_unsettled")

    def recover(self):
        """Reconcile a complete, numbered event chain with conservative reservations."""
        if self.lock is None or self.lock.closed:
            raise BudgetError("budget_exclusive_lock_required")
        saved = self._read_ledger()
        self._load_events()
        count = saved.get("events", 0)
        if not 0 < count <= len(self.events):
            raise BudgetError("budget_history_truncated")
        complete = self.events
        self.events = complete[:count]
        if self.snapshot() != saved:
            raise BudgetError("budget_history_conflict")
        self.events = complete
        known_runs = {event["run"] for event in self.events if event["kind"] == "reserve"}
        for path in self.run_root.glob("*/*/manifest.json"):
            if path.parent.parent == self.base:
                continue
            manifest = json.loads(path.read_text(encoding="utf-8-sig"))
            if manifest.get("kind") != "preflight_only" and path.parent.name not in known_runs:
                raise BudgetError("budget_history_run_missing")
        for run, request in self.pending().items():
            self.add("recover", run=run, actual=request, reason="full reservation charged")
        self.add("reconciled")

    def pending(self):
        pending = {}
        for row in self.events:
            if row["kind"] == "reserve":
                pending[row["run"]] = row["request"]
            elif row["kind"] in {"settle", "recover"}:
                pending.pop(row["run"])
        return pending

    def snapshot(self):
        return {"limits": self.limits, "spent": self.spent(), "pending": self.pending(),
                "events": len(self.events),
                "event_digest": hashlib.sha256(b"".join(encode(e) for e in self.events)).hexdigest(),
                "disk_peak_bytes": max((e["disk_bytes"] for e in self.events), default=0)}

    def spent(self):
        total = ZERO.copy()
        for event in self.events:
            if event["kind"] in {"settle", "recover"}:
                for key in RESOURCE_KEYS:
                    total[key] += event["actual"].get(key, 0)
        return total

    def add(self, kind, **fields):
        if self.lock is None or self.lock.closed:
            raise BudgetError("budget_exclusive_lock_required")
        current = logical_bytes(self.run_root)
        self.peak = max(self.peak, current)
        event = dict(seq=len(self.events), at=datetime.now().astimezone().isoformat(), kind=kind,
                     disk_bytes=self.peak, previous_digest=self.snapshot()["event_digest"], **fields)
        # The previous ledger remains on disk until the fully written temporary
        # ledger is replaced. Include both it and the new event at the peak.
        self.events.append(event)
        try:
            while True:
                contents = encode(event)
                updated = encode(self.snapshot())
                simultaneous = current + len(contents) + len(updated)
                if simultaneous > self.limits["disk_bytes"]:
                    raise BudgetError("journal_write_disk_exceeded")
                if simultaneous <= event["disk_bytes"]:
                    break
                event["disk_bytes"] = simultaneous
        finally:
            self.events.pop()
        self.peak = event["disk_bytes"]
        path = self.events_dir / f"{event['seq']:08d}.json"
        with path.open("xb") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        self.events.append(event)
        temporary = self.base / f".ledger-{uuid.uuid4().hex}.tmp"
        with temporary.open("xb") as stream:
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.ledger)

    def ensure_disk(self, provision):
        now = logical_bytes(self.run_root)
        self.peak = max(self.peak, now)
        if now + provision + CLOSING_BYTES > self.limits["disk_bytes"]:
            raise BudgetError("disk_reserve_exceeded")

    def reserve(self, run, request, max_new_bytes, mapdl_core_reserve=0, *, scale=None):
        if (not request or request.keys() - ZERO.keys()
                or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in request.values())
                or type(request.get("mapdl_starts", 0)) is not int or type(mapdl_core_reserve) is not int
                or mapdl_core_reserve < 0 or type(max_new_bytes) is not int or max_new_bytes < 0):
            raise BudgetError("budget_invalid_request")
        self.add("request", run=run, request=request, max_new_bytes=max_new_bytes, scale=scale)
        if self.pending():
            raise BudgetError("budget_unsettled")
        spent = self.spent()
        for kind in RESOURCE_KEYS:
            amount = request.get(kind, 0)
            overhead = mapdl_core_reserve if kind == "mapdl_starts" else 0
            if amount < 0 or spent[kind] + amount + overhead > self.limits[kind]:
                raise BudgetError(f"{kind}_reserve_exceeded")
        if request.get("mapdl_starts", 0):
            if scale not in ("S1", "S2", "S3", "S4", "S5"):
                raise BudgetError("mapdl_scale_required")
            seconds = mapdl_timeout(self.limits["mapdl_s"] - spent["mapdl_s"], 480 if scale == "S5" else 240)
            if not 0 < request.get("mapdl_s", 0) <= seconds:
                raise BudgetError("mapdl_seconds_reserve_exceeded")
        self.ensure_disk(max_new_bytes)
        self.add("reserve", run=run, request=request)

    def start(self, run):
        if run not in self.pending():
            raise BudgetError("budget_unreserved")
        self.add("start", run=run)
        return time.monotonic()

    def settle(self, run, **actual):
        reserved = self.pending().get(run)
        if reserved is None:
            raise BudgetError("budget_unreserved")
        if (not actual or actual.keys() - reserved.keys()
                or any(type(v) not in (int, float) or v < 0 or not math.isfinite(v) for v in actual.values())):
            raise BudgetError("budget_invalid_settlement")
        if reserved.get("mapdl_starts") and any(e["kind"] == "start" and e["run"] == run for e in self.events):
            if actual.get("mapdl_starts", 0) < 1:
                raise BudgetError("budget_started_count_missing")
        self.add("settle", run=run, actual=actual)
        if any(amount > reserved.get(key, 0) for key, amount in actual.items()):
            raise BudgetError("budget_actual_exceeded_reservation")


def mapdl_timeout(seconds_left, item_limit):
    timeout = min(item_limit, seconds_left - 60)
    if timeout <= 0:
        raise BudgetError("mapdl_no_start_window")
    return timeout
