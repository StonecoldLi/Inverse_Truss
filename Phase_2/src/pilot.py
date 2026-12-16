"""Phase 2 pilot controller and read-only evidence verification."""

import argparse
import csv
import importlib.metadata as metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .p2_schema.budget_guard import BudgetError, BudgetGuard, encode, logical_bytes
from .p2_schema.gate_guard import CARDS_TASK, LIMITS, TASK, VERSION, GateError, authorization, path_record
from .p2_schema.acceptance import PLAN, inventory_summary, load_plan, parse_junit
from .p2_schema.gate_guard import DEVELOPMENT_TASK, MECHANICS_TASK, SANITY_TASK

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "Phase_2/runs/1.2"
PYTHON = Path("D:/anaconda/envs/truss/python.exe")
TEST = "Phase_2/tests/test_p2_0_contract.py"
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
PACKAGES = {"numpy": "2.2.6", "scipy": "1.15.3", "torch": "2.5.1+cu121",
            "torch-geometric": "2.8.0.post1"}
FAILURE_COLUMNS = ("task_id", "model_or_state_id", "load_id", "expected", "actual",
                   "quarantine_scope", "root_cause", "fix_run_id", "regression_evidence", "reviewer")
CPU_RESERVATION = 420
DISK_RESERVATION = 96 * 1024 * 1024
PREVIOUS_ID = "20261213T222115_dc1c6f78"
CHINA = timezone(timedelta(hours=8))


def now():
    return datetime.now(CHINA).isoformat()


def new_id(value):
    if not re.fullmatch(r"\d{8}T\d{6}_[A-Za-z0-9]{4,24}", value):
        raise ValueError("invalid_run_id")
    return value


def check_path(path):
    path = Path(path)
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError("write_path_outside_project")
    for item in (path, *path.parents):
        if item == ROOT:
            break
        if item.exists() and getattr(item.lstat(), "st_file_attributes", 0) & 1024:
            raise ValueError("write_path_reparse_point")


def write(path, contents):
    check_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(contents if isinstance(contents, bytes) else contents.encode("utf-8"))


def dumped(path, data):
    write(path, encode(data))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path, rows, columns=None):
    check_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(columns or dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (list, dict, tuple))
                             else v for k, v in row.items()})


def snapshot_files():
    sources = sorted(path for path in (ROOT / "Phase_2/src").rglob("*.py") if path.is_file())
    return sources + [ROOT / TEST, ROOT / PLAN, ROOT / "Phase_2/configs/ranges.csv",
                      ROOT / "Phase_2/configs/load_templates.json"]


def source_and_config(target):
    paths = snapshot_files()
    for path in paths:
        relative = path.relative_to(ROOT)
        check_path(path)
        write(target / "snapshot" / relative, path.read_bytes())
    return [path_record(target / "snapshot", path.relative_to(ROOT)) for path in paths]


def bootstrap_environment():
    if Path(sys.executable).resolve() != PYTHON.resolve() or not sys.dont_write_bytecode:
        raise GateError("locked_interpreter_or_B_mismatch")
    if platform.python_version() != "3.10.21":
        raise GateError("locked_python_version_mismatch")
    os.environ.pop("PYTHONUTF8", None)
    os.environ.update(dict.fromkeys(THREADS, "1"))
    actual = {name: metadata.version(name) for name in PACKAGES}
    if actual != PACKAGES:
        raise GateError("locked_dependency_mismatch: " + repr(actual))
    return {"python": sys.executable, "version": platform.python_version(), "system": platform.platform(),
            "packages": actual, "pytest": metadata.version("pytest"), "threads": dict.fromkeys(THREADS, "1"),
            "bytecode": False, "pythonutf8": None, "compute_device": "CPU",
            "gpu_compute": False, "mapdl_process": False}


def environment_details(environment):
    try:
        driver = subprocess.run(["nvidia-smi.exe", "--query-gpu=name,driver_version,memory.total",
                                 "--format=csv,noheader"], timeout=8, capture_output=True,
                                text=True, encoding="utf-8", check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        driver = f"unavailable: {error}"
    environment.update(gpu_driver_metadata=driver, mpmath=metadata.version("mpmath"),
                       psutil=metadata.version("psutil"),
                       networkx=metadata.version("networkx"), solver="not invoked",
                       free_disk_bytes=shutil.disk_usage(RUNS).free)
    return environment


def monitor_test(command, run, budget, started, block_limit):
    import psutil

    error = None
    peak_rss = 0
    with (run / "pytest.log").open("xb") as stdout:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=subprocess.STDOUT)
        try:
            watched = psutil.Process(process.pid)
            while process.poll() is None:
                if time.monotonic() - started > CPU_RESERVATION - 30:
                    raise BudgetError("cpu_reserve_stop")
                disk = logical_bytes(RUNS)
                if disk > block_limit:
                    raise BudgetError("disk_reserve_stop")
                budget.peak = max(budget.peak, disk)
                try:
                    peak_rss = max(peak_rss, watched.memory_info().rss)
                except psutil.NoSuchProcess:
                    break
                time.sleep(0.12)
        except BaseException as failure:
            error = failure
            process.kill()
        finally:
            process.wait(timeout=15)
    if error:
        raise error
    return process.returncode, peak_rss


def completed_inventory(run, registered):
    if registered and "cohort" in registered[0]:
        rows = parse_junit(run / "pytest.xml", registered)
        passed = sum(row["status"] == "passed" for row in rows)
        table(run / "test_inventory.csv", rows)
        return rows, passed, 0 < len(registered) == len(rows) == passed
    tree = ET.parse(run / "pytest.xml")
    tests = tree.findall(".//testcase")
    result = []
    ids = {item["case_id"]: item for item in registered}
    seen = set()
    for node in tests:
        properties = {prop.attrib["name"]: prop.attrib["value"] for prop in node.findall("properties/property")}
        default_id = node.attrib["name"].partition("[")[2].rstrip("]")
        case = properties.get("case_id", default_id)
        issue = next((node.find(name) for name in ("failure", "error", "skipped") if node.find(name) is not None), None)
        actual = json.loads(properties.get("result_json", "{}"))
        result.append(dict(**ids.get(case, dict(case_id=case, layer="unregistered", fixture="",
                                                 expected="registered test")),
                           status="passed" if issue is None and actual else "failed",
                           result=actual if issue is None else {"type": issue.tag, "details": issue.attrib.get("message")},
                           elapsed_s=float(node.attrib["time"]), log=f"pytest.xml#{case}"))
        seen.add(case)
    for key in ids.keys() - seen:
        result.append(dict(**ids[key], status="missing", result={}, elapsed_s=0, log="pytest.log"))
    table(run / "test_inventory.csv", result)
    passed = sum(entry["status"] == "passed" for entry in result)
    ok = passed == len(ids) == len(tests) == len(seen) and seen == ids.keys()
    return result, passed, ok


def inherited_failures(prior_run):
    prior = RUNS / TASK / prior_run / "failures.csv"
    rows = []
    if prior.exists():
        with prior.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if not row["regression_evidence"].startswith(("summary/", "p2_0/")):
                    row["regression_evidence"] = f"{TASK}/{prior_run}/" + row["regression_evidence"]
                rows.append(row)
    return rows


def fail(rows, name, actual, expected="通过适用验收", quarantine="P2.0"):
    rows.append(dict(zip(FAILURE_COLUMNS, (TASK, name, "", expected, actual, quarantine,
                                           actual, "", "raw_exception.log" if name == "RUN" else "test_inventory.csv", ""))))


def run_application(args, authority, environment, budget):
    from .p2_schema.run_p2_0 import historical_step, metrics_step
    from .p2_schema.review_probes import BASELINE_RUN, probe_review_baseline, recheck_cards, review_inputs, review_output

    run_id = new_id(args.id)
    run = RUNS / TASK / run_id
    check_path(run)
    if run.exists():
        raise GateError("duplicate_run_id")
    existing_bytes = logical_bytes(RUNS)
    budget.reserve(run_id, {"cpu_s": CPU_RESERVATION}, DISK_RESERVATION)
    started_at = now()
    started = budget.start(run_id)
    run.mkdir(parents=True, exist_ok=False)
    failures = inherited_failures(args.retry_from or BASELINE_RUN)
    test_rows = []
    accounting = {"tests_pass": 0, "tests_expected": 0, "test_cpu_s": 0.0, "historic_cpu_s": 0.0}
    recorded_sources = []
    dependencies = []
    snapshot = []
    technical_pass = False
    try:
        dumped(run / "authority.json", authority)
        dumped(run / "environment.json", environment_details(environment))
        snapshot = source_and_config(run)
        dependencies = review_inputs(ROOT, RUNS)
        if not authority["archive_passed"] and snapshot != authority["review_repair"]["snapshot"]:
            raise GateError("repair_snapshot_changed")
        registered = load_plan(run / "snapshot")
        accounting["tests_expected"] = len(registered)
        dumped(run / "registered_tests.json", registered)
        prior = RUNS / TASK / BASELINE_RUN
        baseline = read_json(prior / "registered_tests.json")
        if {row["case_id"] for row in registered if row["cohort"] == "original"} != {row["case_id"] for row in baseline}:
            raise GateError("historical_case_set_changed")
        t0 = time.monotonic()
        baseline_rows = probe_review_baseline(RUNS)
        accounting["baseline_s"] = time.monotonic() - t0
        accounting["baseline_probes"] = len(baseline_rows)
        accounting["baseline_reproduced"] = sum(int(row["reproduced"]) for row in baseline_rows)
        table(run / "review_baseline.csv", baseline_rows)
        budget.add("heartbeat", run=run_id, step="baseline_probes", cpu_s=time.monotonic() - started)
        command = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", TEST,
                   "--basetemp", str(run / "pytest_tmp"), "--junitxml", str(run / "pytest.xml"),
                   "-o", "junit_family=xunit1"]
        dumped(run / "commands.json", {"controller": sys.argv, "pytest": command,
                                        "project_dir": str(ROOT), "started_at": started_at})
        t0 = time.monotonic()
        code, rss = monitor_test(command, run, budget, started, existing_bytes + DISK_RESERVATION)
        accounting["test_cpu_s"] = time.monotonic() - t0
        accounting["pytest_peak_observed_rss_bytes"] = rss
        test_rows, count, test_ok = completed_inventory(run, registered)
        accounting["tests_pass"] = count
        accounting["inventory"] = inventory_summary(test_rows)
        metrics_step(run, test_rows)
        for row in test_rows:
            if row["status"] != "passed":
                fail(failures, row["case_id"], str(row["result"]), row["expected"])
        if code or not test_ok:
            raise RuntimeError(f"fixture_gate_failed: {count}/{len(registered)}, exit={code}")
        budget.add("heartbeat", run=run_id, step="fixtures", cpu_s=time.monotonic() - started)
        t1 = time.monotonic()
        historical = historical_step(ROOT, run, path_record)
        accounting["historic_cpu_s"] = time.monotonic() - t1
        accounting.update(historical["counts"])
        recorded_sources = historical["sources"]
        if not historical["passed"]:
            raise RuntimeError("historical_regression_failed")
        t2 = time.monotonic()
        card_rows = recheck_cards(RUNS)
        table(run / "card_compatibility.csv", card_rows)
        accounting["existing_cards_rechecked"] = sum(row["passed"] for row in card_rows)
        accounting["card_compatibility_s"] = time.monotonic() - t2
        accounting["card_max_abs_m"] = max(row["max_abs_coordinate_diff_m"] for row in card_rows)
        dependencies += [path_record(ROOT, (RUNS / "p2_1a" / row["source_run"] /
                         "cards" / row["card"] / "geometry.json").relative_to(ROOT)) for row in card_rows]
        if accounting["existing_cards_rechecked"] != 3:
            raise GateError("card_contract_compatibility")
        if snapshot != [path_record(ROOT, path.relative_to(ROOT)) for path in snapshot_files()]:
            raise GateError("controller_inputs_changed")
        review_output(run, baseline_rows, test_rows, accounting)
        for row in failures:
            if not row["fix_run_id"] and row["regression_evidence"].startswith(TASK + "/"):
                if row["model_or_state_id"] not in ("PRE-REVIEW", "PRE-PI", "ARCHIVE-AUTHORITY"):
                    row["fix_run_id"] = run_id
        if time.monotonic() - started > CPU_RESERVATION - 10 or logical_bytes(RUNS) > existing_bytes + DISK_RESERVATION:
            raise BudgetError("runtime_guard_exceeded")
        technical_pass = True
    except BaseException as error:
        write(run / "raw_exception.log", traceback.format_exc())
        fail(failures, "RUN", str(error))
    table(run / "failures.csv", failures, FAILURE_COLUMNS)
    elapsed = time.monotonic() - started
    # Sealing files and preparing the reporting inputs are part of the task.
    dumped(run / "measurements.json", accounting | {"task_compute_wall_s": elapsed})
    records = [path_record(run, path.relative_to(run)) for path in sorted(run.rglob("*"))
               if path.is_file()]
    random_stream_path = run / "random_streams.json"
    random_streams = read_json(random_stream_path) if random_stream_path.is_file() else []
    dumped(run / "manifest.json", {"version": VERSION, "run_id": run_id,
                                  "task": TASK, "start": started_at, "end": now(),
                                  "random_streams": random_streams,
                                  "authority": authority, "accounting": accounting,
                                  "configuration_and_source": snapshot, "inputs": recorded_sources,
                                  "outputs": records, "dependencies": dependencies,
                                  "previous_preflight": f"summary/{PREVIOUS_ID}/manifest.json"})
    stage = "通过" if technical_pass else "返工"
    write(run / "report.md", f"# P2.0 {run_id}\n\n[事实] 技术状态 {stage}。夹具 {accounting['tests_pass']}/{accounting['tests_expected']}。实测分母和误差见 measurements.json、group_checks.csv（如已执行）、projection_checks.csv 与 test_inventory.csv。授权和归档差异见 authority.json。\n")
    write(run / "reproduce_verify.ps1", retrieval_script(run, compute=False, delegated=True))
    sealed = {path.relative_to(run).as_posix(): path_record(run, path.relative_to(run))["sha256"]
              for path in sorted(run.rglob("*")) if path.is_file()}
    dumped(run / "gate.json", {"task": TASK, "run_id": run_id, "technical_status": stage,
                              "archive_approval_passed": authority["archive_passed"],
                              "authorize_next_task": False, "sealed_sha256": sealed})
    budget.settle(run_id, cpu_s=time.monotonic() - started)
    return run, accounting, failures, technical_pass

def retrieval_script(folder, compute=False, delegated=False):
    if compute:
        return """[CmdletBinding()]
param([switch]$ConfirmCompute, [string]$NewRunId, [string]$NewSummaryId)
$ErrorActionPreference = 'Stop'
if (!$ConfirmCompute) { return }
if (!$NewRunId -or !$NewSummaryId) { throw 'An explicit new run and new summary ID are required.' }
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../../..')).Path
Push-Location -LiteralPath $root
try {
    $params = @('-B', '-m', 'Phase_2.src.pilot', 'run', '--task', 'p2_0',
        '--approval', 'Phase_2/reviews/1.2/pi_approval_record.md', '--id', $NewRunId,
        '--summary-id', $NewSummaryId)
    & 'D:/anaconda/envs/truss/python.exe' @params
    if ($LASTEXITCODE) { throw ('Controller exited ' + $LASTEXITCODE) }
} finally { Pop-Location }
"""
    relative = folder.relative_to(ROOT).as_posix()
    return f"""$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../../..')).Path
Push-Location -LiteralPath $root
try {{
    & 'D:/anaconda/envs/truss/python.exe' -B -m Phase_2.src.pilot verify --folder '{relative}'
    if ($LASTEXITCODE) {{ throw ('Verification exited ' + $LASTEXITCODE) }}
}} finally {{ Pop-Location }}
"""


def summary(run, summary_id, accounting, failures, technical_pass, budget, authority):
    directory = RUNS / "summary" / new_id(summary_id)
    check_path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    started = budget.start(summary_id)
    recorded = budget.snapshot()
    stat = "技术检查通过" if technical_pass else "返工"
    run_relative = run.relative_to(RUNS).as_posix()
    from .p2_schema.review_probes import summary_text
    write(directory / "pilot_summary.md", summary_text(run, run_relative, stat, authority, failures))
    if (run / "review_response.md").exists():
        write(directory / "review_response.md", (run / "review_response.md").read_bytes())
    table(directory / "failures.csv", failures, FAILURE_COLUMNS)
    table(directory / "apdl_budget_ledger.csv", [],
          ("event_id", "run_id", "state_id", "load_steps", "analysis_segments", "mapdl_starts", "retry",
           "license_wait_s", "elapsed_s", "status"))
    dumped(directory / "budget_at_summary_entry.json", recorded)
    spent = recorded["spent"]
    write(directory / "budget.md", f"""# P2.0 预算

[事实] 预算守卫账本位于 Phase_2/runs/1.2/_budget，CPU 任务墙钟 {spent['cpu_s']:.3f} s，
另单列本交接包生成及核验事件。MAPDL 实际启动 {spent['mapdl_starts']} 次、{spent['mapdl_s']} s，
GPU {spent['gpu_s']} s。累计硬上限分别为 15 次、2700 s、14400 s CPU、7200 s GPU、
4,294,967,296 B 目录逻辑字节。运行阶段目录实测峰值 {recorded['disk_peak_bytes']:,} B。
新母组、状态、载荷步、模态段、许可等待及 MAPDL 重试均为 0。求解器与 GPU 峰值内存无实测。
""")
    write(directory / "reproduce_pilot_verify.ps1", retrieval_script(directory))
    write(directory / "reproduce_pilot_compute.ps1", retrieval_script(directory, compute=True))
    references = [path_record(ROOT, path.relative_to(ROOT)) for path in sorted(run.rglob("*")) if path.is_file()]
    local = [path_record(ROOT, path.relative_to(ROOT)) for path in sorted(directory.iterdir()) if path.is_file()]
    upstream = read_json(run / "manifest.json")
    external = [authority["work_order"], authority["approval"], *authority["reviews"],
                *upstream["dependencies"], *upstream["inputs"]]
    rows = [dict(evidence_id=f"P2A-{i:04d}", **row, reviewed_date="")
            for i, row in enumerate(references + local + external, 1)]
    columns = list(dict.fromkeys(key for row in rows for key in row))
    table(directory / "evidence_index.csv", rows, columns)
    dumped(directory / "manifest.json", {
        "version": "P2-PILOT-V1.2", "task": TASK, "summary_id": summary_id,
        "run_id": run.name, "technical_status": stat, "run_manifest": path_record(ROOT, run.relative_to(ROOT) / "manifest.json"),
        "gate": path_record(ROOT, run.relative_to(ROOT) / "gate.json"), "authority": authority,
        "counts": accounting, "dependencies": upstream["dependencies"], "random_streams": upstream.get("random_streams", []),
        "manual_audits": [], "evidence_rows": len(rows), "index_sha256": path_record(ROOT, directory.relative_to(ROOT) / "evidence_index.csv")["sha256"],
        "recorded_at": now(),
    })
    budget.settle(summary_id, cpu_s=time.monotonic() - started)
    return directory


def verify(folder):
    from .p2_schema.gate_guard import validate_seal

    target = (ROOT / folder).resolve()
    if not target.is_relative_to(RUNS) or len(target.relative_to(RUNS).parts) != 2:
        raise GateError("verify_outside_run_or_summary")
    manifest = read_json(target / "manifest.json")
    if manifest.get("task") == SANITY_TASK:
        if manifest.get("kind")=="e_evidence_revision":
            from .p2_sanity.revision import verify as verify_sanity
        else:
            from .p2_sanity.run_sanity import verify as verify_sanity
        result = verify_sanity(target)
        print(json.dumps(result,ensure_ascii=True))
        return result
    if manifest.get("task") == MECHANICS_TASK:
        if manifest.get("kind") == "read_only_delivery_audit":
            from .p2_apdl.handoff import verify as verify_mechanics
        elif manifest.get("kind") == "d_evidence_revision":
            from .p2_apdl.revision import verify as verify_mechanics
        else:
            from .p2_apdl.run_p2_2a import verify as verify_mechanics
        result=verify_mechanics(target)
        print(json.dumps(result,ensure_ascii=True))
        return result
    if manifest.get("task") == DEVELOPMENT_TASK:
        if manifest.get("kind") == "c_evidence_revision":
            from .p2_geometry.pilot_revision import verify as verify_development
        else:
            from .p2_geometry.pilot_control import verify_folder as verify_development
        result = verify_development(target)
        print(json.dumps(result, ensure_ascii=True))
        return result
    if manifest.get("task") == CARDS_TASK:
        from .p2_geometry.run_p2_1a import verify_folder

        result = verify_folder(target, manifest)
        print(json.dumps(result, ensure_ascii=True))
        return result
    if (target / "gate.json").is_file():
        gate = read_json(target / "gate.json")
        if gate.get("technical_status") == "通过":
            validate_seal(target)
        else:
            for name, sha in gate["sealed_sha256"].items():
                if path_record(target, name)["sha256"] != sha:
                    raise GateError("unsealed_failure_artifact_changed")
        result = manifest["accounting"]
        inventory = target / "test_inventory.csv"
        if inventory.is_file():
            with inventory.open(encoding="utf-8-sig", newline="") as stream:
                tests = list(csv.DictReader(stream))
            if (sum(test["status"] == "passed" for test in tests) != result["tests_pass"]
                    or len({test["case_id"] for test in tests}) < result["tests_expected"]):
                raise GateError("inventory_denominator_mismatch")
            if (target / "snapshot" / PLAN).is_file():
                plan = load_plan(target / "snapshot")
                checked = parse_junit(target / "pytest.xml", plan)
                if (plan != read_json(target / "registered_tests.json")
                        or inventory_summary(checked) != result["inventory"]
                        or len(tests) != len(checked)
                        or any(row["status"] != test["status"] or row["case_id"] != test["case_id"]
                               or row["result"] != json.loads(test["result"])
                               for row, test in zip(checked, tests, strict=True))):
                    raise GateError("registry_junit_mismatch")
                if gate["technical_status"] == "通过":
                    from .p2_schema.run_p2_0 import history_summary
                    history = read_json(target / "regression_inputs.json")
                    summary_data = history_summary(history["groups"], history["closures"])
                    if (any(result[k] != v for k, v in summary_data.items()) or
                            result["tests_pass"] != len(plan) or result["historical_pair_checks_pass"] != 30
                            or result["forced_cross_splits_rejected"] != 6 or result["existing_cards_rechecked"] != 3):
                        raise GateError("measurements_not_reproduced")
    else:
        actual = path_record(target, "evidence_index.csv")
        if actual["sha256"] != manifest["index_sha256"]:
            raise GateError("index_fingerprint_mismatch")
        with (target / "evidence_index.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != manifest["evidence_rows"]:
            raise GateError("index_count_mismatch")
        for row in rows:
            if not row.get("sha256"):
                continue
            path = Path(row["path"])
            if path.is_absolute() or ".." in path.parts or path_record(ROOT, path)["sha256"] != row["sha256"]:
                raise GateError("indexed_artifact_changed: " + row["path"])
        result = verify(Path(manifest["gate"]["path"]).parent)
        saved = read_json(target / "budget_at_summary_entry.json")
        if saved["limits"] != LIMITS or saved["pending"].keys() != {manifest["summary_id"]}:
            raise GateError("summary_budget_snapshot_mismatch")
        budget = BudgetGuard(RUNS)
        budget.open()
        if any(value > LIMITS[key] for key, value in budget.spent().items()) or logical_bytes(RUNS) > LIMITS["disk_bytes"]:
            raise GateError("budget_exceeded")
    print(json.dumps(result, ensure_ascii=True))
    return result


def check_destinations(run_root, run_id, summary_id):
    if new_id(run_id) == new_id(summary_id):
        raise GateError("run_and_summary_id_must_differ")
    for path in (run_root / TASK / run_id, run_root / "summary" / summary_id, run_root / "_budget"):
        check_path(path)
    if (run_root / TASK / run_id).exists() or (run_root / "summary" / summary_id).exists():
        raise GateError("duplicate_run_or_summary_id")


def run_controller(args, authority, environment):
    from .p2_schema.review_probes import review_inputs
    from .p2_schema.gate_guard import archive_bindings
    if args.task != TASK or authority["task"] != TASK:
        raise GateError("wrong_task_for_controller")
    if authority["archive_passed"]:
        if authority != authorization(ROOT, args.approval, None, TASK):
            raise GateError("approval_binding_changed")
    else:
        receipt = authority.get("review_repair", {})
        if (any(authority.get(k) != v for k, v in archive_bindings(ROOT, args.approval, TASK).items())
                or authority.get("mode") != "user_requested_review_repair"
                or receipt.get("reviews_and_seals") != review_inputs(ROOT, RUNS)
                or receipt.get("snapshot") != [path_record(ROOT, x.relative_to(ROOT)) for x in snapshot_files()]
                or not receipt.get("scope") or not receipt.get("request_reference")):
            raise GateError("repair_request_not_bound")
    if not args.summary_id or args.parent:
        raise GateError("p2_0_requires_summary_id_and_has_no_upstream_run")
    run_id, summary_id = args.id, args.summary_id
    check_destinations(RUNS, run_id, summary_id)
    with BudgetGuard(RUNS) as budget:
        check_destinations(RUNS, run_id, summary_id)
        if not budget.ledger.exists() and not any(budget.events_dir.glob("*.json")):
            if not authority["archive_passed"]:
                raise GateError("repair_requires_existing_ledger")
            budget.initialize()
        elif args.recover_budget:
            budget.recover()
            budget.open()
        else:
            budget.open()
        if args.retry_from:
            prior = RUNS / TASK / new_id(args.retry_from)
            if read_json(prior / "gate.json")["technical_status"] != "返工":
                raise GateError("retry_must_reference_failed_attempt")
            verify(prior.relative_to(ROOT))
        if budget.spent()["cpu_s"] + CPU_RESERVATION + 30 > LIMITS["cpu_s"]:
            raise BudgetError("cpu_reserve_for_run_and_summary_exceeded")
        budget.ensure_disk(DISK_RESERVATION + 2 * 1024 * 1024)
        if not authority["archive_passed"]:
            binding = authority["review_repair"]
            if (binding["task"] != TASK or binding["run_id"] != run_id
                    or binding["summary_id"] != summary_id or binding["retry_from"] != args.retry_from
                    or not binding["request_reference"]):
                raise GateError("repair_request_mismatch")
            if any(e.get("request_reference") == binding["request_reference"] for e in budget.events):
                raise GateError("repair_request_already_consumed")
            budget.add("review_repair", run=run_id, summary=summary_id,
                       request_reference=binding["request_reference"], retry_from=args.retry_from)
        run, counts, failures, passed = run_application(args, authority, environment, budget)
        budget.reserve(summary_id, {"cpu_s": 30}, 2 * 1024 * 1024)
        directory = summary(run, summary_id, counts, failures, passed, budget, authority)
        print("RUN=" + str(run.relative_to(ROOT)))
        print("SUMMARY=" + str(directory.relative_to(ROOT)))
        print(json.dumps(counts, ensure_ascii=True))
    return 0 if passed else 1


def development_controller(args, authority):
    if args.task != DEVELOPMENT_TASK or args.command not in ("run","seal"):
        raise GateError("development_scope")
    # The card verifier imports NumPy via schema. OpenBLAS reads its thread
    # settings at library load, so establish the environment before any of them.
    environment = bootstrap_environment()
    if getattr(args,"review_of",None):
        from .p2_geometry import pilot_revision
        return pilot_revision.execute(args,authority,environment)
    from .p2_geometry import pilot_control
    return pilot_control.execute(args, authority, environment)


def mechanics_controller(args,authority):
    environment=bootstrap_environment()
    if args.task!=MECHANICS_TASK or args.command!="run" or args.review_of:
        raise GateError("mechanics_scope")
    from .p2_apdl.run_p2_2a import execute
    return execute(args,authority,environment)


def sanity_controller(args,authority):
    if args.task!=SANITY_TASK or args.command!="run" or args.review_of or args.recover_budget:
        raise GateError("sanity_scope")
    environment=bootstrap_environment()
    from .p2_sanity.run_sanity import execute
    return execute(args,authority,environment)


def dispatch(args):
    if args.command == "verify":
        verify(args.folder)
        return 0
    if args.command == "review-d":
        environment = bootstrap_environment()
        from .p2_apdl.revision import execute
        return execute(args, environment)
    if args.command == "review-e":
        environment = bootstrap_environment()
        from .p2_sanity.revision import execute
        return execute(args, environment)
    if getattr(args,"review_of",None) and args.task!=DEVELOPMENT_TASK:
        raise GateError("review_only_for_development")
    authority = authorization(ROOT, args.approval, args.direct_authorization, args.task)
    if args.task==SANITY_TASK:
        return sanity_controller(args,authority)
    if args.task==MECHANICS_TASK:
        return mechanics_controller(args,authority)
    if args.task == DEVELOPMENT_TASK:
        return development_controller(args, authority)
    environment = bootstrap_environment()
    if args.task == CARDS_TASK:
        from .p2_geometry import run_p2_1a

        if args.command == "seal":
            return run_p2_1a.finalize_review(args, authority)
        if args.recover_budget:
            raise GateError("p2_1a_requires_reconciled_budget")
        return run_p2_1a.execute(args, authority, environment)
    return run_controller(args, authority, environment)


def main():
    parser = argparse.ArgumentParser()
    targets = parser.add_subparsers(dest="command", required=True)
    execute = targets.add_parser("run")
    execute.add_argument("--task", choices=[TASK, CARDS_TASK, DEVELOPMENT_TASK, MECHANICS_TASK, SANITY_TASK], required=True)
    execute.add_argument("--approval", required=True)
    execute.add_argument("--id", required=True)
    execute.add_argument("--summary-id")
    execute.add_argument("--parent")
    execute.add_argument("--retry-from")
    execute.add_argument("--review-of", help="Recheck frozen P2.1-B evidence without sampling")
    execute.add_argument("--direct-authorization")
    execute.add_argument("--recover-budget", action="store_true")
    seal = targets.add_parser("seal")
    seal.add_argument("--task", choices=[CARDS_TASK, DEVELOPMENT_TASK], required=True)
    seal.add_argument("--approval", required=True)
    seal.add_argument("--id", required=True)
    seal.add_argument("--summary-id")
    seal.add_argument("--direct-authorization")
    verifier = targets.add_parser("verify")
    verifier.add_argument("--folder", type=Path, required=True)
    review = targets.add_parser("review-d", help="Bound offline audit of existing D outputs only")
    for arg in ("id", "summary-id", "parent", "review-of", "review-index-sha256", "approval"):
        review.add_argument("--" + arg, required=True)
    review.add_argument("--retry-from")
    review.add_argument("--scope", required=True, choices=["frozen-D-evidence-only"])
    review_e = targets.add_parser("review-e", help="Audit the frozen E evidence without inference or training")
    for arg in ("id","summary-id","parent","review-of","review-index-sha256"):
        review_e.add_argument("--"+arg, required=True)
    review_e.add_argument("--retry-from")
    review_e.add_argument("--scope",required=True,choices=["frozen-E-evidence-only"])
    args = parser.parse_args()
    return dispatch(args)


if __name__ == "__main__":
    raise SystemExit(main())
