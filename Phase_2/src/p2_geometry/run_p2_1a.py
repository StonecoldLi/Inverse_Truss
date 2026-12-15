"""P2.1-A controller steps and evidence package. The reviewer owns the audit original."""

import csv
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from .. import pilot as ctl
from ..p2_schema.budget_guard import BudgetGuard, BudgetError, logical_bytes
from ..p2_schema.gate_guard import CARDS_TASK, GateError, LIMITS, VERSION, authorization, path_record, validate_seal
from ..p2_schema.schema import roundtrip, validate_record
from . import manual_gate

TASK = CARDS_TASK
TEST = "Phase_2/tests/test_p2_1a_cards.py"
TARGETS = "Phase_2/configs/cards_target_6x5.json"
CARD_NAMES = ("F1", "C1", "C2")
PREVIOUS_A = "20261213T224047_2e8fc457"
OLD_GUIDE = "stage_3/3D_SpatialStructures/phase2/pilot_models.py"
BUDGET_CPU = 420
BUDGET_DISK = 96 * 1024 * 1024


def setup_parent(parent_id, authority):
    parent = ctl.RUNS / "p2_0" / ctl.new_id(parent_id)
    ctl.check_path(parent)
    gate = validate_seal(parent)
    saved = ctl.read_json(parent / "manifest.json")
    if (gate["run_id"] != parent_id or gate["task"] != "p2_0"
            or saved["authority"]["work_order"] != authority["work_order"]):
        raise GateError("parent_not_p2_0_from_same_work_order")
    counts = ctl.verify(parent.relative_to(ctl.ROOT))
    if (counts.get("tests_expected", 0) < 1 or counts["tests_pass"] != counts["tests_expected"]
            or counts.get("historical_pair_checks_pass") != 30 or counts.get("historical_merges_pass") != 6
            or counts.get("inputs_present") != 6):
        raise GateError("parent_p2_0_denominator_invalid")
    files = [parent / name for name in ("gate.json", "manifest.json", "test_inventory.csv", "regression_inputs.json")]
    previous_summary = ctl.RUNS / "summary" / PREVIOUS_A
    if previous_summary.is_dir():
        previous_manifest = ctl.read_json(previous_summary / "manifest.json")
        if previous_manifest["run_id"] == parent_id:
            files += [previous_summary / "manifest.json", previous_summary / "evidence_index.csv"]
    return {"task": "p2_0", "id": parent_id, "status": gate["technical_status"],
            "verified": [path_record(ctl.ROOT, path.relative_to(ctl.ROOT)) for path in files]}


def same_group(cards):
    identifiers = {card["l1"]["geometry_id"] for card in cards}
    groups = {card["l1"]["group_id"] for card in cards}
    parents = {card["l0"]["parent_design_id"] for card in cards}
    if (len(cards) != 3 or len(identifiers) != 3 or groups != {"card_std_6x5"}
            or parents != {"card_std_6x5"} or {card["name"] for card in cards} != set(CARD_NAMES)):
        raise GateError("card_parent_or_geometry_id_mismatch")
    return {"group_ids": sorted(groups), "geometry_ids": sorted(identifiers), "independent_parent_count": 1}


def group_fixture(duplicate):
    cards = [{"name": name, "l1": {"geometry_id": name, "group_id": "card_std_6x5"},
              "l0": {"parent_design_id": "card_std_6x5"}} for name in CARD_NAMES]
    if duplicate:
        cards[-1]["l1"]["geometry_id"] = cards[0]["l1"]["geometry_id"]
    expected = "card_parent_or_geometry_id_mismatch" if duplicate else "accepted"
    try:
        info = same_group(cards)
        actual = "accepted"
    except GateError as error:
        actual = str(error)
        info = {}
    return {"expected": expected, "actual": actual, "passed": expected == actual, "metrics": info}


def fixture_sets():
    from . import geometry_checks, minimal_kinematics, render_cards

    return {"geometry": geometry_checks.fixture_cases(),
            "kinematics": minimal_kinematics.fixture_cases(),
            "manual_seal": manual_gate.fixture_cases(),
            "review_selection": render_cards.fixture_cases(),
            "card_identity_and_archive": {
                "B-GROUP-01": lambda: group_fixture(False), "B-GROUP-02": lambda: group_fixture(True),
            }}


def cases_by_id():
    groups = fixture_sets()
    result = {key: (layer, check) for layer, cases in groups.items() for key, check in cases.items()}
    if len(result) != sum(map(len, groups.values())):
        raise GateError("duplicate_b_fixture_id")
    return result


def plan_tests():
    return [dict(case_id=case, layer=layer, fixture=getattr(check, "__name__", ""),
                 expected="see measured predicate in result")
            for case, (layer, check) in cases_by_id().items()]


def snapshot(run):
    phase = ctl.ROOT / "Phase_2"
    paths = [phase / "src/__init__.py", phase / "src/pilot.py", ctl.ROOT / TEST, ctl.ROOT / TARGETS]
    paths += sorted((phase / "src/p2_geometry").glob("*.py"))
    paths += sorted((phase / "src/p2_schema").glob("*.py"))
    for path in paths:
        ctl.check_path(path)
        ctl.write(run / "snapshot" / path.relative_to(ctl.ROOT), path.read_bytes())
    return [path_record(ctl.ROOT, path.relative_to(ctl.ROOT)) for path in paths]


def verify_refs(rows):
    for row in rows:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise GateError("unsafe_evidence_reference")
        if path_record(ctl.ROOT, relative)["sha256"] != (row["sha256"] or None):
            raise GateError("evidence_changed: " + row["path"])


def counts_by_layer(test_rows):
    result = {}
    for row in test_rows:
        details = result.setdefault(row["layer"], {"passed": 0, "planned": 0, "test_case_wall_s": 0.0})
        details["passed"] += row["status"] == "passed"
        details["planned"] += 1
        details["test_case_wall_s"] += row["elapsed_s"]
    return result


def failure_row(case, actual, expect, reviewer="", fix="", evidence=""):
    return dict(zip(ctl.FAILURE_COLUMNS, (TASK, case, "", expect, actual, TASK,
                                        actual, fix, evidence, reviewer)))


def previous_failures(previous):
    rows = []
    if not previous:
        return rows
    run = ctl.RUNS / TASK / ctl.new_id(previous)
    verify_run(run)
    with (run / "failures.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            earlier = row["regression_evidence"]
            row["regression_evidence"] = f"{run.relative_to(ctl.ROOT).as_posix()}/failures.csv / {earlier}"
            rows.append(row)
    return rows


def compute_cards(run, checkpoint):
    from .geometry_checks import validate_card
    from .grid_templates import generate_cards
    from .minimal_kinematics import validate_kinematics

    source = run / "snapshot" / TARGETS
    cards = generate_cards(source)
    group = same_group(cards)
    first = cards[0]
    if any(card["l1"]["members"] != first["l1"]["members"] or
           card["reference_case"] != first["reference_case"] or
           card["node_grid"] != first["node_grid"] for card in cards[1:]):
        raise GateError("cross_card_topology_support_or_load_mismatch")
    group.update(topology_equal=True, reference_case_equal=True)
    ctl.dumped(run / "group_checks.json", group)
    rows = []
    locations = {}
    errors = []
    for card in cards:
        name = card["name"]
        t0 = time.monotonic()
        output = run / "cards" / name
        location = output / "geometry.json"
        ctl.dumped(location, card)
        locations[name] = location
        exported = ctl.read_json(location)
        validate_record(exported, "geometry_only")
        return_check = roundtrip(exported)
        a = time.monotonic()
        geometry = validate_card(exported)
        b = time.monotonic()
        stiffness = validate_kinematics(exported)
        c = time.monotonic()
        ctl.table(output / "coordinates.csv", [row | {"x_m": xyz[0], "y_m": xyz[1], "z_m": xyz[2]}
                                               for row, xyz in zip(exported["node_grid"], exported["l1"]["xyz_m"], strict=True)])
        ctl.table(output / "connectivity.csv", [dict(id=row["id"], start=row["ends"][0], end=row["ends"][1],
                                              role=row["role"]) for row in exported["l1"]["members"]])
        for key, stem in (("targets", "target_checks"), ("cells", "cell_checks"), ("members", "member_checks")):
            data = geometry[key]
            ctl.table(output / (stem + ".csv"), data, None if data else ("item",))
        ctl.dumped(output / "geometry_checks.json", geometry)
        ctl.dumped(output / "kinematics.json", stiffness)
        ok = bool(geometry["passed"] and stiffness["passed"])
        for part, result in (("geometry", geometry), ("kinematics", stiffness)):
            if not result["passed"]:
                errors.append(failure_row(f"{name}/{part}", str(result["errors"]), "全部硬判据通过",
                                          evidence=f"cards/{name}/{part}_checks.json" if part == "geometry"
                                          else f"cards/{name}/kinematics.json"))
        rows.append({"card": name, "geometry_ok": geometry["passed"], "kinematics_ok": stiffness["passed"],
                     "passed": ok, "geometry_s": b-a, "kinematics_s": c-b,
                     "wall_s": time.monotonic()-t0, "geometry_metrics": geometry["summary"],
                     "kinematics_metrics": stiffness["summary"], "roundtrip": return_check})
        checkpoint(f"card/{name}")
    ctl.table(run / "card_checks.csv", rows)
    ctl.dumped(run / "card_metrics.json", rows)
    return rows, locations, errors


def work(args, authority, environment, parent, budget):
    from .render_cards import render_review_packet

    run = ctl.RUNS / TASK / ctl.new_id(args.id)
    ctl.check_path(run)
    if run.exists():
        raise GateError("duplicate_b_run")
    failures = previous_failures(args.retry_from)
    before = logical_bytes(ctl.RUNS)
    begin = ctl.now()
    budget.reserve(run.name, {"cpu_s": BUDGET_CPU}, BUDGET_DISK)
    started = budget.start(run.name)
    run.mkdir(parents=True, exist_ok=False)
    evidence = []
    snapshots = []
    selections = []
    card_rows = []
    accounting = {"tests_pass": 0, "tests_expected": 0, "test_wall_s": 0.0, "cards_pass": 0, "cards_expected": 3,
                  "manual_signed": 0, "manual_expected": 18, "render_wall_s": 0.0, "fixture_layers": {}}
    status = "返工"

    def checkpoint(step):
        consumed = time.monotonic() - started
        budget.add("heartbeat", run=run.name, step=step, cpu_s=consumed)
        if consumed > BUDGET_CPU - 30 or logical_bytes(ctl.RUNS) > before + BUDGET_DISK:
            raise BudgetError("p2_1a_stage_limit")

    try:
        ctl.dumped(run / "authority.json", authority)
        ctl.dumped(run / "dependencies.json", parent)
        environment = ctl.environment_details(environment)
        from importlib.metadata import version
        ctl.dumped(run / "environment.json", environment | {"matplotlib": version("matplotlib")})
        snapshots = snapshot(run)
        failures_archive = {"decision": "记录差异，本轮用户明确批准 P2.1-A", "archival_findings": authority["archive_findings"]}
        if not authority["archive_passed"]:
            ctl.dumped(run / "approval_archive_observation.json", failures_archive)
        registered = plan_tests()
        accounting["tests_expected"] = len(registered)
        ctl.dumped(run / "registered_tests.json", registered)
        command = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", TEST,
                   "--basetemp", str(run / "pytest_tmp"), "--junitxml", str(run / "pytest.xml"),
                   "-o", "junit_family=xunit1"]
        ctl.dumped(run / "commands.json", {"controller": sys.argv, "pytest": command, "project_dir": str(ctl.ROOT)})
        t0 = time.monotonic()
        exit_code, rss = ctl.monitor_test(command, run, budget, started, before + BUDGET_DISK)
        accounting.update(test_wall_s=time.monotonic() - t0, pytest_peak_observed_rss_bytes=rss)
        test_rows, accounting["tests_pass"], ok = ctl.completed_inventory(run, registered)
        accounting["fixture_layers"] = counts_by_layer(test_rows)
        ctl.dumped(run / "counterexamples.json", test_rows)
        for row in test_rows:
            if row["status"] != "passed":
                failures.append(failure_row(row["case_id"], str(row["result"]), row["expected"],
                                           evidence="test_inventory.csv"))
        if exit_code or not ok:
            raise GateError(f"b_fixtures_failed {accounting['tests_pass']}/{accounting['tests_expected']}")
        checkpoint("fixtures")
        t1 = time.monotonic()
        card_rows, locations, card_errors = compute_cards(run, checkpoint)
        accounting.update(card_wall_s=time.monotonic() - t1, cards_pass=sum(row["passed"] for row in card_rows),
                          independent_parent_count=1)
        failures.extend(card_errors)
        if accounting["cards_pass"] != 3:
            raise GateError("b_card_checks_failed")
        t2 = time.monotonic()
        packet = render_review_packet(run, locations)
        selections = packet["rows"]
        if len(selections) != 18 or len({manual_gate.identity(row) for row in selections}) != 18:
            raise GateError("b_manual_selection_denominator")
        ctl.dumped(run / "manual_selection.json", packet)
        ctl.write(run / "audit_template.md", manual_gate.template_markdown(run.name, selections))
        accounting.update(render_wall_s=time.monotonic()-t2, review_packet_items=len(selections),
                          figure_count=len(packet["figures"]))
        checkpoint("manual_packet")
        status = "待复核"
    except BaseException as error:
        ctl.write(run / "raw_exception.log", traceback.format_exc())
        failures.append(failure_row("RUN", str(error), "技术检查及待核包完整", evidence="raw_exception.log"))
    ctl.table(run / "failures.csv", failures, ctl.FAILURE_COLUMNS)
    ctl.dumped(run / "measurements.json", accounting)
    ctl.write(run / "report.md", report(run, status, accounting, card_rows, failures))
    ctl.write(run / "reproduce_verify.ps1", ctl.retrieval_script(run))
    evidence = [path_record(run, path.relative_to(run)) for path in sorted(run.rglob("*")) if path.is_file()]
    payload = {"version": VERSION, "task": TASK, "run_id": run.name, "status": status,
               "start": begin, "end": ctl.now(), "authority": authority, "dependencies": [parent],
               "configuration_and_source": snapshots, "inputs": [path_record(ctl.ROOT, OLD_GUIDE)],
               "outputs": evidence, "accounting": accounting,
               "manual_original": manual_gate.audit_path(run.name).as_posix(),
               "random_streams": packet["streams"] if selections else []}
    ctl.dumped(run / "manifest.json", payload)
    sealed = {row["path"]: row["sha256"] for row in evidence}
    sealed["manifest.json"] = path_record(run, "manifest.json")["sha256"]
    gate = {"task": TASK, "run_id": run.name, "technical_status": status, "authorize_next_task": False,
            "review_done": 0, "review_expected": 18, "sealed_sha256": sealed}
    ctl.dumped(run / ("gate_pending.json" if status == "待复核" else "gate.json"), gate)
    budget.settle(run.name, cpu_s=time.monotonic() - started)
    return run, status, accounting, card_rows, failures


def report(run, status, counts, cards, failures):
    lines = [
        "# P2.1-A 标准三卡", "",
        f"[事实] 运行号 {run.name}。闸 B 当前状态为 **{status}**。",
        f"验收夹具 {counts['tests_pass']}/{counts['tests_expected']}，"
        f"进程墙钟 {counts['test_wall_s']:.3f} s。卡片机器检查 {counts['cards_pass']}/3。",
        f"人工核图 {counts.get('manual_signed', 0)}/18。"
        f"机器生成待核项 {counts.get('review_packet_items', 0)}/18，制图 {counts['render_wall_s']:.3f} s。",
        f"失败表 {len(failures)} 行。逐项见 test_inventory.csv、counterexamples.json 与 card_metrics.json。", "",
        "|夹具范围|通过/计划|用例墙钟合计 s|", "|---|---:|---:|",
    ]
    for name, checks in counts["fixture_layers"].items():
        lines.append(f"|{name}|{checks['passed']}/{checks['planned']}|{checks['test_case_wall_s']:.3f}|")
    if cards:
        lines += ["", "|卡片|几何|参考刚度与反力|几何 s|力学 s|", "|---|---|---|---:|---:|"]
        for row in cards:
            lines.append(f"|{row['card']}|{'通过' if row['geometry_ok'] else '返工'}|"
                         f"{'通过' if row['kinematics_ok'] else '返工'}|{row['geometry_s']:.3f}|{row['kinematics_s']:.3f}|")
        lines += ["", "|卡片|节点／杆|坐标最大归一差|最小夹角 °|最小法向深度 m|非邻杆最小净距余量 m|最小刚度特征值 N/m|反力对称误差|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in cards:
            geom, kine = row["geometry_metrics"], row["kinematics_metrics"]
            values = [f"{geom.get('node_count', '缺')}/{geom.get('member_count', '缺')}",
                      geom.get("coordinate_relative_error"), geom.get("angle", {}).get("min_angle_deg"),
                      geom.get("min_normal_depth_m"), geom.get("clearance", {}).get("minimum_margin_m"),
                      kine.get("lambda_min_n_per_m"), kine.get("max_reaction_symmetry_rel")]
            display = [f"{v:.7g}" if isinstance(v, float) else str(v) if v is not None else "未测" for v in values]
            lines.append("|" + "|".join([row["card"], *display]) + "|")
    lines += [
        "", "[事实] 本步使用 §2.1 的固定参考载荷与独立杆系刚度，只核几何及约束。",
        "三卡使用同一父设计。完整误差、阈值、异常和逐项分母见运行目录机器表。",
        "P2.1-B 的样板生成、APDL/MST 跨端对账、质量模态、损伤增量、梯度、训练及盲测未进入。", "",
    ]
    if status == "待复核":
        lines += ["[待确认] 请由主审或 PI 指定核图人核查四联图及各节点局部图，"
                  f"使用 [模板](audit_template.md) 提交 {manual_gate.audit_path(run.name).as_posix()}。",
                  "模板内已预填 18 项的结构、节点、相连杆及文件摘要。真实人工结论与核图人由复核者填写。", ""]
    return "\n".join(lines)


def verify_run(run):
    from .manual_gate import verify_card_assets

    saved = ctl.read_json(run / "manifest.json")
    if saved["task"] != TASK or saved["run_id"] != run.name:
        raise GateError("b_manifest_identity")
    final = run / "gate.json"
    pending = run / "gate_pending.json"
    gate = ctl.read_json(final if final.is_file() else pending)
    if gate["task"] != TASK or gate["run_id"] != run.name:
        raise GateError("b_gate_identity")
    for item, sha in gate["sealed_sha256"].items():
        path = Path(item)
        if path.is_absolute() or ".." in path.parts or path_record(run, path)["sha256"] != sha:
            raise GateError("b_sealed_fingerprint_mismatch " + item)
    verify_refs(saved["dependencies"][0]["verified"])
    counts = saved["accounting"]
    test_table = run / "test_inventory.csv"
    if test_table.is_file():
        with test_table.open(encoding="utf-8-sig", newline="") as stream:
            tests = list(csv.DictReader(stream))
        by_id = {row["case_id"] for row in tests}
        if (sum(row["status"] == "passed" for row in tests) != counts["tests_pass"]
                or len(by_id) < counts["tests_expected"]):
            raise GateError("b_inventory_denominator")
    if gate["technical_status"] in ("待复核", "通过"):
        if counts["cards_pass"] != 3 or counts["tests_pass"] != counts["tests_expected"]:
            raise GateError("b_machine_gate_denominator")
        packet = ctl.read_json(run / "manual_selection.json")["rows"]
        if len(packet) != 18 or len({manual_gate.identity(row) for row in packet}) != 18:
            raise GateError("b_review_denominator")
        verify_card_assets(packet, lambda relative: path_record(run, relative)["sha256"])
    if gate["technical_status"] == "通过":
        ref = ctl.read_json(run / "manual_audit_ref.json")
        if ref["path"] != manual_gate.audit_path(run.name).as_posix() or ref["signed_count"] != 18:
            raise GateError("b_manual_audit_ref_mismatch")
        verify_refs([ref])
    return {"run_id": run.name, "technical_status": gate["technical_status"], **counts,
            "manual_signed": gate["review_done"]}


def compute_entry():
    return """[CmdletBinding()]
param([switch]$ConfirmCompute, [string]$NewRunId, [string]$NewSummaryId, [string]$Parent)
$ErrorActionPreference = 'Stop'
if (!$ConfirmCompute) { return }
if (!$NewRunId -or !$NewSummaryId -or !$Parent) {
    throw 'A fresh run ID, summary ID, and sealed P2.0 parent are required.'
}
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../../..')).Path
Push-Location -LiteralPath $root
try {
    & 'D:/anaconda/envs/truss/python.exe' -B -m Phase_2.src.pilot run --task p2_1a \x60
        --approval 'Phase_2/reviews/1.2/pi_approval_record.md' --id $NewRunId \x60
        --parent $Parent --summary-id $NewSummaryId
    if ($LASTEXITCODE) { throw ('Controller exited ' + $LASTEXITCODE) }
} finally { Pop-Location }
"""


def summary(run, output_id, status, accounting, cards, failures, budget, seal=False, started=None):
    directory = ctl.RUNS / "summary" / ctl.new_id(output_id)
    ctl.check_path(directory)
    if started is None:
        started = budget.start(output_id)
    directory.mkdir(parents=True, exist_ok=False)
    saved = ctl.read_json(run / "manifest.json")
    source = run.relative_to(ctl.ROOT)
    path_to_run = os.path.relpath(run, directory).replace("\\", "/")
    report_body = report(run, status, accounting, cards, failures)
    report_body = report_body.replace("(audit_template.md)", f"({path_to_run}/audit_template.md)")
    extras = [
        f"[事实] [逐项报告]({path_to_run}/report.md)、[夹具清单]({path_to_run}/test_inventory.csv)"
        f"和[全部证据]({path_to_run}/manifest.json) 对应 {source.as_posix()}。",
    ]
    if status in ("待复核", "通过"):
        cards_block = " · ".join(f"[{name} 四联图]({path_to_run}/cards/{name}/four_views.png)" for name in CARD_NAMES)
        extras.append(f"[事实] {cards_block} · [18 节点清单]({path_to_run}/manual_selection.csv)。")
    ctl.write(directory / "pilot_summary.md", report_body + "\n".join(extras) + "\n")
    ctl.table(directory / "failures.csv", failures, ctl.FAILURE_COLUMNS)
    ctl.table(directory / "apdl_budget_ledger.csv", [],
              ("event_id", "run_id", "state_id", "load_steps", "analysis_segments", "mapdl_starts", "retry",
               "license_wait_s", "elapsed_s", "status"))
    budget_record = budget.snapshot()
    ctl.dumped(directory / "budget_at_summary_entry.json", budget_record)
    spent = budget_record["spent"]
    ctl.write(directory / "budget.md", f"""# P2.1-A 账本

[事实] 共享账本已累计 CPU 墙钟 {spent['cpu_s']:.3f} s。该快照取自总包生成开始，最终结算单列于共享账本。
累计 MAPDL 进程 {spent['mapdl_starts']} 次、许可及启动墙钟 {spent['mapdl_s']} s，GPU 任务墙钟 {spent['gpu_s']} s。
总目录逻辑字节观察峰值 {budget_record['disk_peak_bytes']:,} B。工单硬上限为 14400 s CPU、7200 s GPU、
15 次进程及 2700 s MAPDL，目录峰值 4,294,967,296 B。

[事实] 本轮机器记录母组 {accounting.get('independent_parent_count', 0)} 个、卡片 {len(cards)} 张。
固定参考载荷的独立刚度检查范围见 card_checks.csv。正式状态和求解载荷步、模态段、外部求解器重试及许可等待均为 0。
pytest 单进程观测 RSS 峰值 {accounting.get('pytest_peak_observed_rss_bytes', 0):,} B。
""")
    ctl.write(directory / "reproduce_pilot_verify.ps1", ctl.retrieval_script(directory))
    ctl.write(directory / "reproduce_pilot_compute.ps1", compute_entry())
    authority = saved["authority"]
    roots = [path_record(ctl.ROOT, path.relative_to(ctl.ROOT)) for path in sorted(run.rglob("*")) if path.is_file()]
    local = [path_record(ctl.ROOT, path.relative_to(ctl.ROOT)) for path in sorted(directory.iterdir()) if path.is_file()]
    original = [authority["work_order"], authority["approval"], *authority["reviews"], *saved["inputs"]]
    dependencies = saved["dependencies"][0]["verified"]
    manual = [ctl.read_json(run / "manual_audit_ref.json")] if seal else []
    rows = []
    for group, records in (("run", roots), ("summary", local), ("original", original),
                           ("upstream", dependencies), ("manual_original", manual)):
        for entry in records:
            rows.append({"evidence_id": f"P2B-{len(rows)+1:04d}", "role": group,
                         **entry, "reviewed_date": entry.get("review_date", "")})
    ctl.table(directory / "evidence_index.csv", rows)
    ctl.dumped(directory / "manifest.json", {
        "version": VERSION, "task": TASK, "summary_id": output_id, "run_id": run.name,
        "technical_status": status, "run_relative": source.as_posix(), "authority": authority,
        "dependencies": saved["dependencies"], "counts": accounting, "manual_originals": manual,
        "random_streams": saved["random_streams"], "evidence_rows": len(rows),
        "index_sha256": path_record(directory, "evidence_index.csv")["sha256"], "recorded_at": ctl.now(),
    })
    budget.settle(output_id, cpu_s=time.monotonic() - started)
    return directory


def verify_folder(folder, manifest):
    if folder.parent.name == TASK:
        return verify_run(folder)
    index = path_record(folder, "evidence_index.csv")
    if index["sha256"] != manifest["index_sha256"]:
        raise GateError("b_summary_index_changed")
    with (folder / "evidence_index.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != manifest["evidence_rows"]:
        raise GateError("b_summary_index_denominator")
    verify_refs(rows)
    run = ctl.ROOT / manifest["run_relative"]
    if not run.resolve().is_relative_to(ctl.RUNS / TASK) or run.name != manifest["run_id"]:
        raise GateError("b_summary_run_identity")
    accounting = verify_run(run)
    saved = ctl.read_json(folder / "budget_at_summary_entry.json")
    ledger = BudgetGuard(ctl.RUNS)
    ledger.open()
    if (saved["limits"] != LIMITS or saved["pending"].keys() != {manifest["summary_id"]}
            or any(value > LIMITS[key] for key, value in ledger.spent().items())
            or logical_bytes(ctl.RUNS) > LIMITS["disk_bytes"]):
        raise GateError("b_budget_snapshot_or_remaining")
    return accounting


def execute(args, authority, environment):
    if not args.parent:
        raise GateError("p2_1a_requires_p2_0_parent")
    parent = setup_parent(args.parent, authority)
    run_id = ctl.new_id(args.id)
    output = ctl.new_id(args.summary_id or (run_id + "bsummary"))
    paths = (ctl.RUNS / TASK / run_id, ctl.RUNS / "summary" / output, ctl.RUNS / "_budget")
    for path in paths:
        ctl.check_path(path)
    if any(path.exists() for path in paths[:2]):
        raise GateError("duplicate_b_run_or_summary")
    with BudgetGuard(ctl.RUNS) as budget:
        budget.open()
        if budget.spent()["cpu_s"] + BUDGET_CPU + 30 > LIMITS["cpu_s"]:
            raise BudgetError("p2_1a_reservation_exceeds_remaining")
        budget.ensure_disk(BUDGET_DISK)
        run, state, counts, cards, failures = work(args, authority, environment, parent, budget)
        budget.reserve(output, {"cpu_s": 30}, 4 * 1024 * 1024)
        final = summary(run, output, state, counts, cards, failures, budget)
    print("RUN=" + str(run.relative_to(ctl.ROOT)))
    print("SUMMARY=" + str(final.relative_to(ctl.ROOT)))
    print(json.dumps(counts, ensure_ascii=True))
    return 0 if state == "待复核" else 1


def finalize_review(args, authority):
    import secrets

    run = ctl.RUNS / TASK / ctl.new_id(args.id)
    ctl.check_path(run)
    accounting = verify_run(run)
    if accounting["technical_status"] != "待复核":
        raise GateError("b_run_not_awaiting_review")
    saved = ctl.read_json(run / "manifest.json")
    if saved["authority"]["work_order"] != authority["work_order"]:
        raise GateError("b_seal_work_order_changed")
    output_id = ctl.new_id(args.summary_id or (ctl.now()[:19].replace("-", "").replace(":", "") +
                                               "_" + secrets.token_hex(4)))
    with BudgetGuard(ctl.RUNS) as budget:
        budget.open()
        budget.reserve(output_id, {"cpu_s": 30}, 4 * 1024 * 1024)
        started = budget.start(output_id)
        try:
            rel = manual_gate.audit_path(run.name)
            original = ctl.ROOT / rel
            before = path_record(ctl.ROOT, rel)
            audit = manual_gate.parse_audit(original)
            packet = ctl.read_json(run / "manual_selection.json")["rows"]
            reviewed = manual_gate.validate_audit(audit, packet, run.name,
                                                   datetime.fromisoformat(saved["end"]).date(),
                                                   datetime.fromisoformat(ctl.now()).date(),
                                                   lambda relative: path_record(run, relative)["sha256"])
            if before != path_record(ctl.ROOT, rel):
                raise GateError("manual_original_changed_during_seal")
            reference = before | reviewed
            ref = run / "manual_audit_ref.json"
            if ref.is_file():
                if ctl.read_json(ref) != reference:
                    raise GateError("manual_audit_ref_already_bound")
            else:
                ctl.dumped(ref, reference)
            pending = ctl.read_json(run / "gate_pending.json")
            pending.update(technical_status="通过", review_done=18, seal_at=ctl.now())
            for name in ("manual_audit_ref.json", "gate_pending.json"):
                pending["sealed_sha256"][name] = path_record(run, name)["sha256"]
            ctl.dumped(run / "gate.json", pending)
        except BaseException as error:
            loc = ctl.RUNS / "summary" / output_id
            ctl.check_path(loc)
            ctl.write(loc / "raw_exception.log", traceback.format_exc())
            ctl.table(loc / "failures.csv", [failure_row("SEAL", str(error), "原件完整且 18 项通过",
                                                        evidence="raw_exception.log")], ctl.FAILURE_COLUMNS)
            budget.settle(output_id, cpu_s=time.monotonic()-started)
            print("SEAL_ATTEMPT_LOG=" + str(loc.relative_to(ctl.ROOT)))
            raise
        budget.add("heartbeat", run=output_id, step="seal", cpu_s=time.monotonic()-started)
        with (run / "failures.csv").open(encoding="utf-8-sig", newline="") as stream:
            failures = list(csv.DictReader(stream))
        cards = ctl.read_json(run / "card_metrics.json")
        accounting = verify_run(run)
        final = summary(run, output_id, "通过", accounting, cards, failures, budget, seal=True, started=started)
    print("SEALED_SUMMARY=" + str(final.relative_to(ctl.ROOT)))
    return 0
