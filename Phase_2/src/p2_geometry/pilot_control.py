"""P2.1-B: task accounting, immutable inputs, test gating, supervision and evidence."""
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from uuid import UUID

from .. import pilot as ctl
from ..p2_schema.acceptance import parse_junit
from ..p2_schema.budget_guard import BudgetGuard, BudgetError, LIMITS, logical_bytes
from ..p2_schema.gate_guard import (GateError, SPEC_DIGEST, VERSION, archive_bindings,
                                    authorization, fingerprint, path_record, validate_seal)
from .pilot_sampler import (A_ID, B_ID, CONFIG, PLAN, TASK, TEST, ROLES, SCALES, STARS,
                            read_table, require, registered, check_seats)
from .run_p2_1a import verify_run as verify_cards
from . import pilot_journal, pilot_binding

RESERVE_S = 1200
RESERVE_BYTES = 896*1024**2
CLOSING_BYTES = 12*1024**2
PINNED = {
    "configs/p2_1b_review_acceptance.csv":"C424BD3FB8E1FFC760CEE3F6202186866E32A85B4F4F7868C34F7C1F1A43543D",
    f"runs/1.2/p2_0/{A_ID}/gate.json":"A4552A1126F8F066C1865828191596CF476D22B2979EF72CF9EE30E37FC8A76D",
    f"runs/1.2/p2_1a/{B_ID}/gate_pending.json":"BEFD96506C920ECFE04525C3D5350012B051A3DBB0B0C37F2F08288215C1C280",
    "runs/1.2/summary/20261214T215458_14f9e3ec/evidence_index.csv":"CF16126F068EFD3ECA490137DFD9E6DF7C354EE13DB6719977B865F6E2679856",
    "runs/1.2/summary/20261213T225951_866fd84d/evidence_index.csv":"4D1E51219C359E2E49F6DC0B04D78DD4F4930039C8266FC468484F4C367EDD4B",
    "reviews/P2.1A/astra_result_20261213T225951_866fd84d.md":"4F7CD5EFB9909D910C901F71F1C3BBE4DC18B31E6267E78BCEA1F2F586DCF295",
    "reviews/1.2/astra_result_20261214T215458_14f9e3ec.md":"E25003A72F464F84212811AC5A0783520A0AE84B93454E4921D3A908A12659E5",
    "configs/pilot_36_seats.json":"9BCEE2CDFD951CE61CC3AFC44178E2C0A98F1CC2C90172B2AA66806A0BA916B6",
    "configs/mechanics.json":"B63CA9D5834585AF31CD8331E7EBE15993B2AF23EC798397CBD64C2608CE6236",
    "configs/p2_1b_acceptance.csv":"27C1EFF448AFBB4755776DA3FA73220FDE8CFD500B8CE13E1A437345DA3C205B",
}


def ref(path):
    return path_record(ctl.ROOT, path.relative_to(ctl.ROOT))


def pinned():
    inputs=[]
    for name, expected in PINNED.items():
        record=path_record(ctl.ROOT, "Phase_2/"+name)
        require(record["sha256"]==expected, "c_frozen_input_changed "+name)
        inputs.append(record)
    return inputs


def collect_source():
    base = ctl.ROOT / "Phase_2"
    sources = sorted((base/"src").rglob("*.py")) + [ctl.ROOT/TEST] + sorted((base/"configs").glob("*.*"))
    for file in sources:
        ctl.check_path(file)
    return [ref(p) for p in sources if p.is_file()]


def verify_records(records):
    for row in records:
        path = Path(row["path"])
        require(not path.is_absolute() and ".." not in path.parts and
                (ctl.ROOT/path).resolve().is_relative_to(ctl.ROOT) and
                fingerprint(ctl.ROOT/path)["sha256"] == row["sha256"],
                "dependency_changed "+row["path"])


def upstream(authority):
    inputs=pinned()
    a,b=ctl.RUNS/"p2_0"/A_ID,ctl.RUNS/"p2_1a"/B_ID
    gate=validate_seal(a)
    verified=verify_cards(b)
    counts=ctl.read_json(a/"measurements.json")
    require(counts["tests_expected"]==counts["tests_pass"]==149 and counts["historical_pair_checks_pass"]==30
            and counts["forced_cross_splits_rejected"]==6 and counts["existing_cards_rechecked"]==3,
            "upstream_A_counts")
    require(verified["cards_pass"]==3 and verified["tests_pass"]==verified["tests_expected"]==46 and
            verified["review_packet_items"]==18 and verified["independent_parent_count"]==1, "upstream_B_counts")
    for parent in (a,b):
        require(ctl.read_json(parent/"authority.json")["work_order"]==authority["work_order"],"upstream_spec")
        inputs += [ref(parent/n) for n in ("manifest.json","test_inventory.csv","failures.csv")]
    for name in ("source_map.csv","ranges.csv","load_templates.json"):
        require(fingerprint(a/"configs"/name)==fingerprint(ctl.ROOT/"Phase_2/configs"/name), "a_config_change")
    for name in ("cards_target_6x5.json",):
        require(fingerprint(b/"snapshot/Phase_2/configs"/name)==fingerprint(ctl.ROOT/"Phase_2/configs"/name),
                "b_target_change")
    for parent, namespace, modules in ((a,"p2_schema",("schema","dedup","io_adapters")),
                                      (b,"p2_geometry",("grid_templates","geometry_checks","minimal_kinematics"))):
        for module in modules:
            p=Path("Phase_2/src")/namespace/(module+".py")
            require(fingerprint(parent/"snapshot"/p)==fingerprint(ctl.ROOT/p), "upstream_source_changed "+module)
    legacy_inputs=ctl.read_json(a/"manifest.json")["inputs"]
    verify_records(legacy_inputs)
    inputs.extend(legacy_inputs)
    inputs.extend([ref(a/"schema/legacy_records.json"),ref(a/"card_compatibility.csv"),ref(b/"manual_selection.json")])
    for family in ("F1","C1","C2"):
        inputs.append(ref(b/f"cards/{family}/geometry.json"))
    if authority["archive_passed"]:
        require(verified["technical_status"]=="通过" and verified["manual_signed"]==18, "upstream_B_unsealed")
        inputs.extend([ref(b/"gate.json"),ref(b/"manual_audit_ref.json")])
    else:
        require(authority["session"]["prior_review_confirmed"] is True, "review_confirmation_missing")
    return {"A":A_ID,"B":B_ID,"B_original_A":ctl.read_json(b/"dependencies.json"),
            "A_technical_status":gate["technical_status"],"B_on_disk":verified,
            "originals":inputs, "identity_policy":"Original B retains its A reference. New A is checked separately.",
            "eligibility":"C geometry only. No L3/L4, mass, loads, training or validation of engineering performance."}


def budget_guard(args, authority, budget, run, directory):
    require(not run.exists() and not directory.exists() and run.name!=directory.name,"c_overwrite_refused")
    require(args.parent==B_ID and not args.recover_budget and not args.direct_authorization,"c_parent_or_scope")
    require(all(authority.get(key)==value for key,value in archive_bindings(ctl.ROOT,args.approval,TASK).items()),
            "c_work_order_or_archive_mismatch")
    if authority["archive_passed"]:
        require(authority==authorization(ctl.ROOT,args.approval,None,TASK),"approval_binding_changed")
    else:
        entry=authority["session"]
        require(authority["mode"]=="human_directed_C_only" and entry["task"]==TASK and
                entry["id"]==args.id and entry["summary_id"]==args.summary_id and entry["parent"]==args.parent
                and entry["retry_from"]==args.retry_from and entry["prior_review_confirmed"] is True
                and entry["scope"] and entry["pinned"]==pinned() and entry["source"]==collect_source()
                and UUID(entry["request_reference"]).version==4, "c_session_scope")
        require(not any(e.get("request_reference")==entry["request_reference"] for e in budget.events),
                "c_request_consumed")
    if args.retry_from:
        previous=run.parent/ctl.new_id(args.retry_from)
        if getattr(args,"review_of",None):
            from .pilot_revision import verify
            prior=verify(previous,open_book=False)
        else:
            prior=verify_folder(previous, open_book=False)
        require(prior["technical_status"]=="返工","retry_requires_failed_run")
    require(budget.spent()["cpu_s"]+RESERVE_S+45+9000 <= LIMITS["cpu_s"],"c_downstream_time_reserve")
    budget.ensure_disk(RESERVE_BYTES + CLOSING_BYTES + 2*1024**3)
    if not authority["archive_passed"]:
        budget.add("development_request",run=run.name,summary=directory.name,
                   request_reference=entry["request_reference"],retry_from=args.retry_from)


def fail(case, expected, actual, evidence, scope="P2.1-B"):
    return dict(zip(ctl.FAILURE_COLUMNS,[TASK, case, "", expected, actual, scope, actual, "", evidence, ""]))


def supervise(command, run, budget, start, limit, accounting):
    import psutil
    feed = json.dumps({"id":run.name,"authorization":fingerprint(run/"authority.json")["sha256"],
                       "tests":fingerprint(run/"test_inventory.csv")["sha256"]}).encode("ascii")
    peak=0
    last=time.monotonic()
    with (run/"sampling.log").open("xb") as log:
        proc=subprocess.Popen(command,stdin=subprocess.PIPE,cwd=ctl.ROOT,stdout=log,stderr=subprocess.STDOUT)
        try:
            watched=psutil.Process(proc.pid)
            proc.stdin.write(feed)
            proc.stdin.close()
            while proc.poll() is None:
                now=time.monotonic()
                if now-start>RESERVE_S-60 or logical_bytes(ctl.RUNS)>limit-24*1024**2:
                    raise BudgetError("c_supervision_threshold")
                try:
                    peak=max(peak,watched.memory_info().peak_wset)
                except psutil.NoSuchProcess:
                    break
                if now-last>=10:
                    budget.add("heartbeat",run=run.name,step="sampling",cpu_s=now-start,
                               finished_candidates=len(list(run.glob("geometries/*/result.json"))),peak_rss_bytes=peak)
                    last=now
                time.sleep(.45)
        finally:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    proc.kill()
            proc.wait(timeout=12)
            accounting["worker_peak_bytes"]=peak
    return proc.returncode


def test_stats(rows, plan):
    counts={}
    for layer in sorted(set(item["layer"] for item in plan)):
        subset=[r for r in rows if r["layer"]==layer]
        counts[layer]=dict(total=sum(r["layer"]==layer for r in plan),
                           passed=sum(r["status"]=="passed" for r in subset),
                           elapsed_s=sum(r["elapsed_s"] for r in subset),
                           issues=dict(Counter(r["status"] for r in subset if r["status"]!="passed")))
    return counts


def compute(args, run, authority, inputs, env, budget):
    start_at=ctl.now()
    limit=logical_bytes(ctl.RUNS)+RESERVE_BYTES
    budget.reserve(run.name,{"cpu_s":RESERVE_S},RESERVE_BYTES)
    start=budget.start(run.name)
    run.mkdir(parents=True,exist_ok=False)
    prior=run.parent/args.retry_from if args.retry_from else None
    failures=read_table(prior/"failures.csv") if prior else ctl.inherited_failures(A_ID)
    if prior:
        for row in failures:
            if row["task_id"]==TASK and not row["regression_evidence"].startswith(TASK+"/"):
                row["regression_evidence"]=f"{TASK}/{prior.name}/"+row["regression_evidence"]
                if prior.name=="20261214T235317_4bd45334":
                    causes={"B-KIN-02":"旧支承检查返回一个错误码组成的列表，清单按标量核对。保留原列表并严格验证只有一项后取值。",
                            "C-KIN-03":"原矩阵有零列，稀疏 SA 返回了 10 的非零特征对。补零列证据和独立惯性检查，另以耦合零方向验证。",
                            "RUN":"前置验收 101/103，未抽取样板。"}
                    row["root_cause"]=causes.get(row["model_or_state_id"],row["root_cause"])
    counts={"tests_pass":0,"tests_expected":0,"test_wall_s":0,"sampling_wall_s":0}
    source=collect_source()
    status="返工"
    pytest=[sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider",TEST,"--basetemp",str(run/"pytest_tmp"),
            "--junitxml",str(run/"pytest.xml"),"-o","junit_family=xunit1"]
    worker=[sys.executable,"-B","-c","from Phase_2.src.p2_geometry.pilot_sampler import worker; worker()"]
    try:
        ctl.dumped(run/"authority.json",authority)
        ctl.dumped(run/"environment.json",ctl.environment_details(env)|{"Pillow":ctl.metadata.version("Pillow")})
        ctl.dumped(run/"commands.json",dict(controller=sys.argv,pytest=pytest,worker=worker,cwd=str(ctl.ROOT),
                                          launch="controller provides budget reservation and task digests on stdin"))
        ctl.dumped(run/"dependencies.json",inputs)
        for item in source:
            p=Path(item["path"])
            ctl.write(run/"snapshot"/p,(ctl.ROOT/p).read_bytes())
            require(fingerprint(run/"snapshot"/p)["sha256"]==item["sha256"],"snapshot_mismatch")
        require(collect_source()==source and (authority["archive_passed"] or
                source==authority["session"]["source"]), "source_changed_before_tests")
        plan=registered(run/"snapshot")
        counts["tests_expected"]=len(plan)
        ctl.dumped(run/"registered_tests.json",plan)
        budget.add("heartbeat",run=run.name,step="freeze",config=fingerprint(run/"snapshot"/CONFIG)["sha256"],
                   registered=len(plan),plan_sha256=fingerprint(run/"snapshot"/PLAN)["sha256"])
        tick=time.monotonic()
        exit_code,peak=ctl.monitor_test(pytest,run,budget,start,limit)
        counts.update(test_wall_s=time.monotonic()-tick,pytest_peak_bytes=peak)
        rows=parse_junit(run/"pytest.xml",plan)
        ctl.table(run/"test_inventory.csv",rows)
        counts.update(tests_pass=sum(row["status"]=="passed" for row in rows),test_layers=test_stats(rows,plan))
        for row in rows:
            if row["status"]!="passed":
                failures.append(fail(row["case_id"],row["expected"],row["status"]+" "+str(row["result"])[:800],row["log"]))
        require(exit_code==0 and counts["tests_pass"]==len(rows)==len(plan)>0,"development_fixture_gate_failed")
        require(collect_source()==source,"inputs_changed_before_sampling")
        budget.add("heartbeat",run=run.name,step="fixtures",passed=len(rows),cpu_s=time.monotonic()-start)
        tick=time.monotonic()
        try:
            code=supervise(worker,run,budget,start,limit,counts)
        finally:
            counts["sampling_wall_s"]=time.monotonic()-tick
        require(code==0, "development_sampling_failed")
        require(collect_source()==source, "inputs_changed_during_sampling")
        verify_records(inputs["originals"])
        counts["audit_expected"]=len(ctl.read_json(run/"manual_selection.json")["rows"])
        require(counts["audit_expected"]>=9 and (run/"atlas/overview.png").is_file()
                and (run/"atlas/index.html").is_file(), "missing_atlas_or_packet")
        counts["sample"]=ctl.read_json(run/"sampling_counts.json")
        check_existing(run,counts)
        binding,_,replayed=pilot_binding.audit(run,replay=True)
        ctl.table(run/"replay_checks.csv",replayed)
        counts["binding"]=binding
        status="待复核"
    except BaseException as error:
        ctl.write(run/"raw_exception.log",traceback.format_exc())
        failures.append(fail("RUN","complete technical checks",str(error),"raw_exception.log"))
        if (run/"attempt_events").is_dir():
            try:
                counts["interruption"]=pilot_journal.export_interrupted(run,error)
                for key in counts["interruption"]["pending_keys"]:
                    failures.append(fail(str(key),"committed decision","pending_attempt_frozen","interruption.json"))
            except Exception as failure:
                ctl.write(run/"recovery_exception.log",traceback.format_exc())
                failures.append(fail("JOURNAL","complete interrupted ledger",str(failure),"recovery_exception.log"))
    if (run/"sampling_counts.json").exists():
        counts["sample"]=ctl.read_json(run/"sampling_counts.json")
    if (run/"random_streams.json").exists():
        counts["random_streams"]=len(ctl.read_json(run/"random_streams.json"))
    archives=sorted(run.glob("geometries/*/result.json"))
    counts["attempts_current"]=pilot_journal.started_count(run)
    counts["attempts_across_runs"]=sum(pilot_journal.started_count(p) for p in run.parent.iterdir() if p.is_dir())
    for item in archives:
        row=ctl.read_json(item)
        if not row["accepted"]:
            failures.append(fail(row["candidate"],"eligible geometry, spectrum and independent group",
                                 " | ".join(row["errors"]),item.relative_to(run).as_posix(),row["seat_id"]))
    if status=="待复核" and prior:
        for row in failures:
            if row["task_id"]==TASK and not row["fix_run_id"] and row["regression_evidence"].startswith(TASK+"/"):
                row["fix_run_id"]=run.name
    ctl.table(run/"failures.csv",failures,ctl.FAILURE_COLUMNS)
    counts["work_wall_s"]=time.monotonic()-start
    ctl.dumped(run/"measurements.json",counts)
    ctl.write(run/"report.md",report(run,status,counts,len(failures),authority))
    ctl.write(run/"reproduce_verify.ps1",ctl.retrieval_script(run))
    manifest=dict(version=VERSION,task=TASK,run_id=run.name,summary_id=args.summary_id,start=start_at,end=ctl.now(),
                  technical_status=status,authority=authority,dependencies=inputs,configuration_and_source=source,
                  accounting=counts,random_streams="random_streams.json" if "random_streams" in counts else None,
                  retry_from=args.retry_from,outputs=[path_record(run,p.relative_to(run)) for p in sorted(run.rglob("*")) if p.is_file()])
    ctl.dumped(run/"manifest.json",manifest)
    gate=dict(task=TASK,version=VERSION,run_id=run.name,technical_status=status,authorize_next_task=False,
              archive_approval_passed=authority["archive_passed"],review_expected=counts.get("audit_expected",0),review_done=0,
              sealed_sha256={p.relative_to(run).as_posix():fingerprint(p)["sha256"] for p in sorted(run.rglob("*")) if p.is_file()})
    ctl.dumped(run/("gate_pending.json" if status=="待复核" else "gate.json"),gate)
    budget.settle(run.name,cpu_s=time.monotonic()-start)
    return status,counts,failures


def report(run,status,c,failures,authority):
    sample=c.get("sample",{})
    split=sample.get("partition",{})
    stages=sample.get("times_s",{})
    lines=[]
    for key,label in (("upstream","上游编号与三卡补验"),("geometry","几何与配置"),
                      ("kinematics","支承、截面与刚度"),("sampling","抽样与隔离"),
                      ("registry","漏收与错因"),("review","核图绑定"),("binding","用途与原始记录"),
                      ("journal","中断和裁决"),("clearance","临界净距"),("endpoints","双端谱"),
                      ("seal","封口前置")):
        info=c.get("test_layers",{}).get(key)
        if info:
            lines.append(f"|{label}|{info['passed']}/{info['total']}|{info['elapsed_s']:.3f}|{info['issues'] or '无'}|")
    layers="\n".join(lines)
    links=f"../../{TASK}/{run.name}"
    details=""
    if sample.get("accepted"):
        selected=read_table(run/"pilot_manifest.csv")
        outside=[r["seat_id"] for r in selected if r.get("outside_depth_reference")=="True"]
        limits=[]
        for key,label,units in (("max_coordinate_error_m","坐标反算最大欧氏差","m"),
                ("max_coordinate_error_rel","最大坐标差与较大平面跨度之比","1"),
                ("max_abs_coordinate_diff_m","序列化往返最大差","m"),
                ("min_angle_deg","最小杆件夹角","°"),("min_vertical_depth_m","最小竖向锥深","m"),
                ("min_normal_depth_m","最小法向锥深","m"),("min_clearance_margin_m","最小管壁净距超出 1 mm 的余量","m"),
                ("stiffness_symmetry_rel","自由刚度矩阵最大相对不对称度","1"),
                ("max_eigen_residual","两端特征对最大相对残差","1"),
                ("lambda_min_over_max","最小极根比","1"),("kappa","最大条件数","1")):
            limits.append(f"|{label}|{sample[key]:.11g}|{units}|{sample[key+'_seat']}|")
        metrics="\n".join(limits)
        details=f"""
## 实测与异常

|统计量|实测|单位|位置|
|---|---:|---|---|
{metrics}

[事实] 上表仅对入选席取极值。共 {sample['total_nodes']:,} 个节点、{sample['total_members']:,} 根杆，单结构最多 {sample['members']} 杆。逐面检查 {sample['total_faces']:,} 片，入射杆夹角 {sample['total_angle_pairs']:,} 对，非共端点杆 {sample['total_clearance_pairs']:,} 对。宽相位按保守下界剪枝，保留窄相位数和最差见证。夹角不超过 45° 的 {sample['total_at_or_below_45_deg_pairs']:,} 对保留提示。竖向厚度比偏离参考的席位为 {('、'.join(outside) if outside else '无')}。按冻结席位保留偏离项，30° 判据不变。异常谱 {sample['spectrum_review']} 项。

[事实] 档位计数 {sample['scales']}，用途计数 {sample['roles']}。合成边界 {sample['synthetic']} 席，含大图资源诊断中的边界席。每席的截面与支承方向核查、节点与杆件回读、两片法向深度和最大误差位置都在 geometries/ 下。S1–S2 用稠密 Cholesky 与特征值复核，S3–S5 取最小和最大代数根，另存向量及残差。刚度检查没有外力工况，支反力对称不适用。
"""
    if (run/"manual_selection.json").exists():
        details+=f"""
[核图入口] [九格总览]({links}/atlas/overview.png) · [交互图册]({links}/atlas/index.html) · [核图记录模板]({links}/manual_template.md) · [逐项绑定]({links}/manual_selection.json)

[待确认] 本轮核图清单含 {c['audit_expected']} 项。待核包自动核图签名为 0。由指定核图人核对九个星标、拒收、补样和异常项，原件路径为 Phase_2/reviews/1.2/manual/{TASK}/{run.name}/audit.md。异常谱另核 spectrum.md。后续封口只追加原件引用和封口记录。
"""
    decision="机器检查通过，待人工复核" if status=="待复核" else ("人工核图已绑定" if status=="通过" else "返工，已停止")
    source_note=("用户确认上游审批、复核和人工检验完成，本次只授权 P2.1-B。B 原包记录仍为待复核，未追写签名或修改原依赖。"
                 if not authority["archive_passed"] else "审批记录和上游封口已核验。")
    if c.get("interruption"):
        i=c["interruption"]
        details+=f"\n本轮中止。已开始 {i['attempts']}，已接受 {i['accepted']}，已拒收 {i['rejected']}，未决 {i['pending']}，放行 0。详见 interruption.json。\n"
    return f"""# P2.1-B 开发样板复验

**{decision}**　运行号 {run.name}。[运行证据目录]({links}/) · [尝试台账]({links}/rejection_ledger.csv) · [样板清单]({links}/pilot_manifest.csv) · [逐案验收]({links}/test_inventory.csv)

[事实] {source_note} 上游 P2.0 为 {A_ID}，封存 149/149 项。三卡 {B_ID} 原始 46/46 项，几何 3/3。三卡旧链与新 A 的兼容性分别记录在 dependencies.json。旧审查关于单杆重复自重和精确等号投影的意见涉及后续荷载校验，本步仅使用几何与分组接口。上游两条目标负控在本次清单中通过正式几何校验器取得错误集。

## 检查程序

[事实] 单文件测试 {c['tests_pass']}/{c['tests_expected']}，进程耗时 {c['test_wall_s']:.3f} s。分项用时为 JUnit 单案之和。原编号与新增项分开计数，部分针对同一输入路径，不能作为独立样本数。

|范围|通过/登记|秒|异常|
|---|---:|---:|---|
{layers}

## 样板执行

[事实] 本运行尝试 {c['attempts_current']} 次，跨运行累计 {c['attempts_across_runs']} 次。首抽合格 {sample.get('first_pass',0)}/36，按实际首抽为 {sample.get('first_pass',0)}/{sample.get('first_attempted',0)}。最终填满 {sample.get('accepted',0)}/36，拒收 {sample.get('rejected',0)}/{sample.get('attempts',0)}。首因 {sample.get('rejection_reasons') or '无'}，伴随 {sample.get('companion_errors') or '无'}。未抽 {sample.get('not_drawn','未生成抽样汇总')}。未执行项目不作通过判断。

|步骤|通过/应验|秒|证据|
|---|---:|---:|---|
|几何、拓扑和净距|{sample.get('geometry_pass',0)}/{sample.get('attempts',0)}|{stages.get('geometry',0):.3f}|geometry_checks.csv、geometries/|
|支承与机构|{sample.get('kinematics_pass',0)}/{sample.get('geometry_pass',0)}|{stages.get('kinematics',0):.3f}|spectra.csv、各席 kinematics.json|
|开发父组与全部来源隔离|{split.get('pilot_groups',0)}/36|{stages.get('split',0)+sample.get('upstream_wall_s',0):.3f}|pair_checks.csv、split_audit.csv、split_intersections.csv|
|逐候选图册|{sample.get('atlas_count',0)}/{sample.get('attempts',0)}|{stages.get('render',0):.3f}|atlas/、逐候选 result.json|

[事实] 六份历史输入、三卡与入选样板共 {split.get('records',0)} 份，配对 {split.get('pairs',0)}/{split.get('expected_pairs',0)}，闭包共 {split.get('groups',0)} 组，隔离 {split.get('quarantined',0)} 组，跨用途非空交集 {split.get('overlaps',0)} 个。采样进程 {c['sampling_wall_s']:.3f} s，任务计算至封存前 {c['work_wall_s']:.3f} s。失败表共 {failures} 条，含历史记录。全部原始日志、具体错误和测试期望见 sampling.log、pytest.log、failures.csv 与各席目录。
{details}
[推断] 本诊断仅覆盖锁定的双层铰接杆网格及本次实测范围。不能据此判断实际工程安全、真实标签精度或模型泛化能力。

[建议] 保持现有分组和候选顺序，按待核清单复查后再裁决。本次静力、质量模态、单机制配对增量、梯度、训练和盲测均未执行，未放行后续任务。
"""


def compute_script():
    return """[CmdletBinding()]
param([switch]$ConfirmCompute,[string]$NewRunId,[string]$NewSummaryId,[string]$Parent,[string]$RetryFrom)
$ErrorActionPreference = 'Stop'
if (!$ConfirmCompute) { return }
if (!$NewRunId -or !$NewSummaryId -or !$Parent) { throw 'Supply fresh IDs and the parent card run.' }
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../../..')).Path
Push-Location -LiteralPath $root
try {
    $params = @('-B','-m','Phase_2.src.pilot','run','--task','p2_1b','--id',$NewRunId,
        '--summary-id',$NewSummaryId,'--parent',$Parent,'--approval','Phase_2/reviews/1.2/pi_approval_record.md')
    if ($RetryFrom) { $params += @('--retry-from',$RetryFrom) }
    & 'D:/anaconda/envs/truss/python.exe' @params
    if ($LASTEXITCODE) { throw ('Controller exited ' + $LASTEXITCODE) }
} finally { Pop-Location }
"""


def summary(run, directory, status, counts, failures, budget, authority, *, revision=False):
    budget.reserve(directory.name,{"cpu_s":45},CLOSING_BYTES)
    start=budget.start(directory.name)
    directory.mkdir(parents=True,exist_ok=False)
    recorded=budget.snapshot()
    sample=counts.get("sample",{})
    if revision:
        from . import pilot_revision
        content=pilot_revision.report(run,status,counts)
    else:
        content=report(run,status,counts,len(failures),authority)
    ctl.write(directory/"pilot_summary.md",content)
    ctl.table(directory/"failures.csv",failures,ctl.FAILURE_COLUMNS)
    ctl.table(directory/"apdl_budget_ledger.csv",[],("event_id","run_id","state_id","load_steps","analysis_segments",
              "mapdl_starts","retry","license_wait_s","elapsed_s","status"))
    ctl.dumped(directory/"budget_at_summary_entry.json",recorded)
    cost=next(e["actual"]["cpu_s"] for e in budget.events if e.get("run")==run.name and e["kind"]=="settle")
    if revision:
        ctl.write(directory/"budget.md",f"""# P2.1-B 复验资源记录

[事实] 复验及运行封存 CPU 墙钟 {cost:.3f} s，单测工作集实测峰值 {counts.get('pytest_peak_bytes',0):,} B。至本汇总入口累计 CPU {recorded['spent']['cpu_s']:.3f}/14,400 s，逻辑目录峰值 {recorded['disk_peak_bytes']:,}/4,294,967,296 B。汇总本身另按 {directory.name} 在 [预算事件](../../_budget/events/) 结算。

[事实] 本次新增抽样 0，跨运行样板试次 {counts['attempts_across_runs']}。仅回放已存流、夹具和冻结输入。累计 MAPDL {recorded['spent']['mapdl_starts']}/15 次、{recorded['spent']['mapdl_s']}/2,700 s，GPU {recorded['spent']['gpu_s']}/7,200 s。本次分析段、载荷步、模态、重试、许可等待和 MST 启动均为 0。
""")
    else:
        ctl.write(directory/"budget.md",f"""# P2.1-B 资源记录

[事实] 本次计算与运行封存计入 CPU 墙钟 {cost:.3f} s。至交接包入口全工单累计 {recorded['spent']['cpu_s']:.3f}/14,400 s，MAPDL {recorded['spent']['mapdl_starts']}/15 次、{recorded['spent']['mapdl_s']}/2,700 s，GPU {recorded['spent']['gpu_s']}/7,200 s。目录逻辑字节峰值 {recorded['disk_peak_bytes']:,}/4,294,967,296 B。交接包结算另记在 ../../_budget/events/，事件以 {directory.name} 查询。无待结算的上游任务。

[事实] 开发父组 {sample.get('accepted',0)}，候选尝试 {counts['attempts_current']}，跨运行累计 {counts['attempts_across_runs']}。本阶段单测工作集实测峰值 {counts.get('pytest_peak_bytes',0):,} B，样板子进程实测峰值 {counts.get('worker_peak_bytes',0):,} B。每个有效样板检查约束和刚度特征谱，无正式荷载状态。APDL 分析段、载荷步、模态段、重试、启动、许可等待时间、GPU 运算均为 0。未启动 MST。
""")
    ctl.write(directory/"reproduce_pilot_verify.ps1",ctl.retrieval_script(directory))
    script=compute_script()
    if revision:
        script=script.replace("'--parent',$Parent",f"'--parent',$Parent,'--review-of','{pilot_binding.ORIGINAL}'")
    ctl.write(directory/"reproduce_pilot_compute.ps1",script)
    upstream_data=ctl.read_json(run/"dependencies.json")
    gate=run/("gate_pending.json" if status=="待复核" else "gate.json")
    entries=[ref(p) for p in sorted(run.rglob("*")) if p.is_file()]
    entries.extend(ref(p) for p in sorted(directory.iterdir()) if p.is_file())
    reviews=[v for v in ctl.read_json(run/"manual_audit_ref.json").values() if v] if status=="通过" else []
    entries.extend([authority["work_order"],authority["approval"],*authority["reviews"],*upstream_data["originals"],*reviews])
    indexed=[dict(evidence_id=f"P2C-{i:04d}",**r,metric_key=Path(r["path"]).parent.name,
                  status=status,reviewed_date="") for i,r in enumerate(entries,1)]
    ctl.table(directory/"evidence_index.csv",indexed)
    ctl.dumped(directory/"manifest.json",dict(version=VERSION,task=TASK,summary_id=directory.name,run_id=run.name,
               **({"kind":pilot_revision.KIND} if revision else {}),
               technical_status=status,authority=authority,gate=ref(gate),run_manifest=ref(run/"manifest.json"),
               counts=counts,dependencies=upstream_data,manual_audits=reviews,evidence_rows=len(indexed),
               index_sha256=fingerprint(directory/"evidence_index.csv")["sha256"],recorded_at=ctl.now()))
    budget.settle(directory.name,cpu_s=time.monotonic()-start)


def check_existing(run,counts):
    """Read only. Never call the sampler, solver, renderer or RNG during verification."""
    from itertools import combinations
    from .pilot_review import _selection, _assets, _hash
    snap=run/"snapshot"
    plan=registered(snap)
    require(plan==ctl.read_json(run/"registered_tests.json"),"registry_changed")
    tests=parse_junit(run/"pytest.xml",plan)
    table=read_table(run/"test_inventory.csv")
    require(len(plan)==len(tests)==len(table)==counts["tests_pass"]==counts["tests_expected"]
            and test_stats(tests,plan)==counts["test_layers"] and
            all(t["case_id"]==r["case_id"] and t["status"]==r["status"]=="passed" and
                t["result"]==json.loads(r["result"]) for t,r in zip(tests,table,strict=True)), "c_fixture_mismatch")
    c=ctl.read_json(run/"sampling_counts.json")
    require(c==counts["sample"],"sample_counts_changed")
    seats=ctl.read_json(snap/CONFIG)["seats"]
    check_seats(seats)
    rows=read_table(run/"rejection_ledger.csv")
    selected=read_table(run/"pilot_manifest.csv")
    require(len(rows)==c["attempts"]==c["accepted"]+c["rejected"] and len(selected)==c["accepted"]==36 and
            [r["seat_id"] for r in selected]==[s["seat_id"] for s in seats] and
            [r["candidate"] for r in selected]==[r["candidate"] for r in rows if r["accepted"]=="True"],
            "pilot_manifest_denominator")
    trial=[]
    for r in rows:
        directory=run/"geometries"/r["candidate"]
        require(directory.parent==run/"geometries","candidate_path")
        row=ctl.read_json(directory/"result.json")
        trial.append(row)
        require(row["candidate"]==r["candidate"] and row["a_m"]==2.6+.6*row["U"]
                and row["key"]==[22,1,row["index"],row["attempt"]]
                and all(row[k]==v for k,v in seats[row["index"]].items()),"trial_parameter_mismatch")
        require(fingerprint(run/row["png"])["sha256"]==row["png_sha256"],"png_binding")
        if not row["accepted"]:
            require(row["errors"],"unexplained_rejection")
            continue
        require(fingerprint(directory/"geometry.json")["sha256"]==row["geometry_sha256"],"geometry_binding")
        m,n=row["m"],row["n"]
        fixed={"F1":12,"C1":4*(m+1)+1,"C2":2*(m+n)+8}[row["family"]]
        require(row["members"]==8*m*n and row["nodes"]==(m+1)*(n+1)+m*n and
                row["actual_scale"]==row["scale"] and row["fixed_dofs"]==fixed and row["dof_mismatch_count"]==0
                and row["max_coordinate_error_rel"]<=1e-9 and row["max_abs_coordinate_diff_m"]<=1e-14
                and row["min_angle_deg"]>=30-1e-9 and row["min_normal_depth_m"]>.001
                and row["min_clearance_margin_m"]>0 and row["stiffness_symmetry_rel"]<=1e-12
                and row["lambda_min_over_max"]>1e-10 and row["max_eigen_residual"]<=1e-9
                and (row["kappa"]>1e8)==row["spectrum_review_required"],"saved_physical_check "+r["candidate"])
        require(all(math.isfinite(v) for v in row.values() if type(v) is float),"nonfinite_saved_metric")
        require(ctl.read_json(directory/"kinematics.json")["summary"]["matrix_id"]==row["matrix_id"] and
                len(read_table(directory/"cells.csv"))==2*m*n,"candidate_table_binding")
    packet=ctl.read_json(run/"manual_selection.json")
    require(packet==_selection(run,trial) and len(packet["rows"])==counts["audit_expected"],"c_review_selection")
    _assets(packet,lambda relative:_hash(run,relative))
    audit=read_table(run/"split_audit.csv")
    pairs=read_table(run/"pair_checks.csv")
    groups={r["identifier"]:r["closure_group_id"] for r in audit}
    edges={frozenset((r["left_id"],r["right_id"])) for r in pairs}
    require(len(groups)==len(audit)==45 and len(set(groups.values()))==40 and
            len(edges)==len(pairs)==990 and edges=={frozenset(e) for e in combinations(groups,2)}
            and all(r["decision"] in ("merge","distinct") and
                    (r["decision"]=="merge")== (groups[r["left_id"]]==groups[r["right_id"]]) for r in pairs),
            "c_pair_coverage")
    components={groups[r["candidate"]] for r in selected}
    require(len(components)==36 and not components.intersection(
            groups[r["identifier"]] for r in audit if r["use"] not in ROLES)
            and all(r["quarantined"]=="False" for r in audit)
            and all(r["closure_group_id"]==groups[r["candidate"]] for r in selected),"c_split_leakage")
    streams=ctl.read_json(run/"random_streams.json")
    expected={(22,1,r["index"],r["attempt"]) for r in trial}
    expected.update((22,3,r["index"],1) for r in trial)
    expected.update((22,9,r["index"],1) for r in trial if r["geometry_ok"] and r["scale"] in ("S3","S4","S5"))
    require({tuple(s["key"]) for s in streams}==expected and
            len(streams)==len(expected)==len({s["initial_sha256"] for s in streams}),"stream_coverage")


def verify_folder(folder, open_book=True):
    root=folder.resolve()
    require(root.parent in (ctl.RUNS/TASK,ctl.RUNS/"summary"),"c_folder_out_of_scope")
    manifest=ctl.read_json(root/"manifest.json")
    require(manifest["task"]==TASK and manifest["version"]==VERSION,"c_manifest_version")
    if root.parent.name=="summary":
        require(root.name==manifest["summary_id"] and
                fingerprint(root/"evidence_index.csv")["sha256"]==manifest["index_sha256"],"c_evidence_index")
        idx=read_table(root/"evidence_index.csv")
        require(len(idx)==manifest["evidence_rows"]==len({r["evidence_id"] for r in idx}),"c_evidence_count")
        verify_records([row for row in idx if row["sha256"]])
        verify_records([manifest["gate"],manifest["run_manifest"]])
        recorded=ctl.read_json(root/"budget_at_summary_entry.json")
        require(recorded["limits"]==LIMITS and set(recorded["pending"])=={root.name},"c_saved_budget")
        run=ctl.RUNS/TASK/ctl.new_id(manifest["run_id"])
        require(manifest["counts"]==ctl.read_json(run/"measurements.json"),"summary_counts")
    else:
        run=root
    info=ctl.read_json(run/"manifest.json")
    file=run/("gate.json" if (run/"gate.json").is_file() else "gate_pending.json")
    gate=ctl.read_json(file)
    status=gate["technical_status"]
    require(info["run_id"]==gate["run_id"]==run.name and gate["task"]==info["task"]==TASK and
            info["authority"]["work_order"]["sha256"]==SPEC_DIGEST and not gate["authorize_next_task"],"c_gate_identity")
    expected=gate["sealed_sha256"]
    actual={p.relative_to(run).as_posix():fingerprint(p)["sha256"] for p in run.rglob("*") if p.is_file() and p!=file}
    require(actual==expected and "manifest.json" in actual and "failures.csv" in actual,"c_sealed_files")
    verify_records(info["dependencies"]["originals"]+[info["authority"]["work_order"]])
    validate_seal(ctl.RUNS/"p2_0"/A_ID)
    verify_cards(ctl.RUNS/"p2_1a"/B_ID)
    counts=ctl.read_json(run/"measurements.json")
    require(counts==info["accounting"],"run_count_binding")
    if status in ("待复核","通过"):
        check_existing(run,counts)
        checked,_,_=pilot_binding.audit(run)
        require(checked==counts.get("binding",checked),"c_bound_tables")
        require(gate["review_expected"]==counts["audit_expected"] and
                gate["review_done"]==(counts["audit_expected"] if status=="通过" else 0), "c_gate_review_count")
        if status=="通过":
            from .pilot_seal import prerequisites
            checks=prerequisites(run,gate["seal_prerequisites"]["seal_authority"])
            require(checks==gate["seal_prerequisites"] and checks["refs"]==ctl.read_json(run/"manual_audit_ref.json"),
                    "c_signed_artifact")
    else:
        require(status=="返工" and (run/"raw_exception.log").exists(),"c_invalid_failure")
    if open_book:
        ledger=BudgetGuard(ctl.RUNS)
        ledger.open()
        require(logical_bytes(ctl.RUNS)<=LIMITS["disk_bytes"] and
                all(v<=LIMITS[k] for k,v in ledger.spent().items()),"c_budget_verification")
        for target in {root.name,run.name}:
            require(sum(e["kind"]=="settle" and e.get("run")==target for e in ledger.events)==1,"c_settlement_count")
    return {"run_id":run.name,"technical_status":status,"tests":counts["tests_pass"],
            "attempts":counts["attempts_current"],"accepted":counts.get("sample",{}).get("accepted",0),
            "manual_expected":gate["review_expected"],"manual_signed":gate["review_done"],
            "files":len(expected),"authorize_next_task":False}


def execute(args, authority, environment):
    run=ctl.RUNS/TASK/ctl.new_id(args.id)
    require(args.summary_id,"summary_id_required")
    directory=ctl.RUNS/"summary"/ctl.new_id(args.summary_id)
    for path in (run,directory,ctl.RUNS/"_budget"):
        ctl.check_path(path)
    with BudgetGuard(ctl.RUNS) as budget:
        budget.open()
        if args.command=="seal":
            from .pilot_seal import prerequisites
            require(authority["archive_passed"] and not directory.exists() and not (run/"gate.json").exists()
                    and verify_folder(run,False)["technical_status"]=="待复核" and run.name!=directory.name,
                    "not_a_pending_packet")
            previous=ctl.read_json(run/"gate_pending.json")
            checks=prerequisites(run,authority)
            refs=checks["refs"]
            budget.ensure_disk(CLOSING_BYTES*2)
            require(budget.spent()["cpu_s"]+45<LIMITS["cpu_s"],"seal_budget")
            ctl.dumped(run/"manual_audit_ref.json",refs)
            seal=previous|{"technical_status":"通过","review_done":previous["review_expected"],
                           "seal_prerequisites":checks,
                           "sealed_sha256":previous["sealed_sha256"] | {
                           file:fingerprint(run/file)["sha256"] for file in ("manual_audit_ref.json","gate_pending.json")}}
            ctl.dumped(run/"gate.json",seal)
            status,counts,failures="通过",ctl.read_json(run/"measurements.json"),read_table(run/"failures.csv")
        else:
            budget_guard(args,authority,budget,run,directory)
            dependencies=upstream(authority)
            status,counts,failures=compute(args,run,authority,dependencies,environment,budget)
        summary(run,directory,status,counts,failures,budget,authority)
        print("RUN="+str(run.relative_to(ctl.ROOT)),flush=True)
        print("SUMMARY="+str(directory.relative_to(ctl.ROOT)),flush=True)
        print(json.dumps(counts,ensure_ascii=True),flush=True)
        return int(status=="返工")
