"""Budgeted audit of the frozen development package. No call to the sampler or seal."""
import sys
import time
import traceback
from pathlib import Path

from .. import pilot as ctl
from ..p2_schema.acceptance import parse_junit
from ..p2_schema.budget_guard import BudgetGuard, logical_bytes
from ..p2_schema.gate_guard import LIMITS, VERSION, SPEC_DIGEST, path_record
from . import pilot_control as control, pilot_binding as binding
from .pilot_binding import ORIGINAL, SUMMARY, GATE, INDEX, digest
from .pilot_sampler import TASK, B_ID, CONFIG, TEST, read_table, require, registered, plain

KIND = "c_evidence_revision"
OLD = ctl.RUNS/TASK/ORIGINAL
OLD_SUMMARY = ctl.RUNS/"summary"/SUMMARY
REVIEW = ctl.ROOT/"Phase_2/reviews/P2.1B"/f"astra_result_{SUMMARY}.md"
REVIEW_SHA = "83A6A1B9E6349987C745AD4AD2E9BB8CD49E825F692EA7E89363C67A919CB513"
RESERVE = 160*1024**2
FIRST_REVIEW = "20261215T004440_537b8d30"


def _thread_state():
    """Query the already-loaded numerical runtime in the locked Windows environment."""
    import numpy as np
    import ctypes
    libs=Path(np.__file__).parent.parent/"numpy.libs"
    [path]=list(libs.glob("libscipy_openblas64_*.dll"))
    library=ctypes.CDLL(str(path))
    return dict(path=str(path),sha256=digest(path),threads=library.scipy_openblas_get_num_threads64_())


def _diagnosis(run):
    first=run.parent/FIRST_REVIEW
    before=read_table(first/"spectrum_checks.csv")
    original=read_table(OLD/"pilot_manifest.csv")
    results=[]
    for a,b in zip(before,original,strict=True):
        require(a["candidate"]==b["candidate"] and a["matrix_id"]==b["matrix_id"],"prior_matrix")
        baseline=float(b["frobenius_n_per_m"])
        delta=abs(float(a["stiffness_frobenius_n_per_m"])-baseline)
        results.append(dict(candidate=a["candidate"],previous_pass=a["passed"],matrix_match=True,
                            norm_abs_error=delta,norm_relative_error=delta/baseline,
                            residual_abs_error=abs(float(a["max_residual"])-float(b["max_eigen_residual"])),
                            errors=a["errors"]))
    ctl.table(run/"thread_diagnosis.csv",results)
    return dict(previous_matches=sum(r["previous_pass"]=="True" for r in results),
                max_norm_delta=max(r["norm_relative_error"] for r in results),
                max_residual_delta=max(r["residual_abs_error"] for r in results))


def originals():
    require(digest(REVIEW)==REVIEW_SHA and digest(OLD/"gate_pending.json")==GATE
            and digest(OLD_SUMMARY/"evidence_index.csv")==INDEX,"original_package_digest")
    check = control.verify_folder(OLD_SUMMARY,open_book=False)
    require(check["run_id"]==ORIGINAL and check["tests"]==103 and check["accepted"]==check["attempts"]==36
            and check["manual_expected"]==11 and not check["authorize_next_task"],"original_denominators")
    return check


def _tests(run, source, budget, start, limit, counts, failures):
    plan = registered(run/"snapshot")
    counts["tests_expected"]=len(plan)
    ctl.dumped(run/"registered_tests.json",plan)
    require(len(plan)==134 and sum(t["cohort"]=="review" for t in plan)==31,"review_denominator")
    command=[sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider",TEST,
             "--basetemp",str(run/"pytest_tmp"),"--junitxml",str(run/"pytest.xml"),"-o","junit_family=xunit1"]
    ctl.dumped(run/"commands.json",dict(controller=sys.argv,pytest=command,cwd=str(ctl.ROOT),sampling=False,
                                       review_of=ORIGINAL,source_summary=SUMMARY,external_solver=False))
    require(source==control.collect_source(),"before_test_source_changed")
    t=time.monotonic()
    code,peak=ctl.monitor_test(command,run,budget,start,limit)
    counts.update(test_wall_s=time.monotonic()-t,pytest_peak_bytes=peak)
    rows=parse_junit(run/"pytest.xml",plan)
    ctl.table(run/"test_inventory.csv",rows)
    counts.update(tests_pass=sum(r["status"]=="passed" for r in rows),test_layers=control.test_stats(rows,plan),
                  new_pass=sum(r["status"]=="passed" and r["cohort"]=="review" for r in rows))
    for r in rows:
        if r["status"]!="passed":
            failures.append(control.fail(r["case_id"],r["expected"],r["status"]+" "+str(r["result"])[:800],r["log"]))
    require(code==0 and counts["tests_pass"]==len(rows)==len(plan),"review_test_gate")
    print("TESTS",len(rows),flush=True)


def _physical(run, stats, view, heartbeat, failures):
    from .pilot_geometry import audit_clearance
    from .pilot_kinematics import audit_spectrum
    seats=ctl.read_json(OLD/"snapshot"/CONFIG)["seats"]
    for family,check,source in (("clearance",audit_clearance,"geometry_check.json"),
                                ("spectrum",audit_spectrum,"kinematics.json")):
        rows=[]
        tick=time.monotonic()
        for seat,item in zip(seats,view,strict=True):
            begin=time.monotonic()
            candidate=item["candidate"]
            root=OLD/"geometries"/candidate
            record=ctl.read_json(root/"geometry.json")
            saved=ctl.read_json(root/source)
            data=check(record,saved) if family=="clearance" else check(record,seat,saved)
            result=plain(data)|dict(candidate=candidate,elapsed_s=time.monotonic()-begin)
            rows.append(result)
            ctl.dumped(run/family/(candidate+".json"),result)
            if not result["passed"]:
                failures.append(control.fail(candidate,"verified "+family,str(result.get("errors","mismatch")),
                                             f"{family}/{candidate}.json","archived_evidence"))
            if len(rows)%6==0:
                heartbeat(family,len(rows))
        ctl.table(run/(family+"_checks.csv"),rows)
        stats[family+"_wall_s"]=time.monotonic()-tick
        stats[family+"_pass"]=sum(r["passed"] for r in rows)
        require(stats[family+"_pass"]==len(rows)==36,family+"_regression_failed")
        if family=="clearance":
            stats.update(total_pairs=sum(r["pairs"] for r in rows),min_margin_m=min(r["min_margin_m"] for r in rows),
                         margin_error_m=max(r["abs_error_m"] for r in rows),
                         axis_error_m=max(r["axis_abs_error_m"] for r in rows))
            require(stats["total_pairs"]==ctl.read_json(OLD/"sampling_counts.json")["total_clearance_pairs"],
                    "wrong_clearance_denominator")
        else:
            stats.update(certified=sum(int(r["low_certified"])+int(r["high_certified"]) for r in rows),
                         max_residual=max(r["max_residual"] for r in rows),max_kappa=max(r["kappa"] for r in rows),
                         matrix_matches=sum(r["matrix_match"] for r in rows),min_ratio=min(r["lambda_min_over_max"] for r in rows))
            require(stats["certified"]==72 and stats["matrix_matches"]==36,"spectral_coverage")


def _failure_history(args,run):
    prior=run.parent/args.retry_from if args.retry_from else OLD
    failures=read_table(prior/"failures.csv")
    if args.retry_from:
        for r in failures:
            if r["task_id"]==TASK and not r["regression_evidence"].startswith(TASK+"/"):
                r["regression_evidence"]=f"{TASK}/{prior.name}/"+r["regression_evidence"]
                if args.retry_from==FIRST_REVIEW and r["model_or_state_id"]!="PAIR-PROJECTION":
                    r["root_cause"]="源矩阵摘要一致。复验控制器晚于 NumPy 导入才设置线程，导致范数归约末位变化。见 thread_diagnosis.csv。"
    else:
        item=control.fail("PAIR-PROJECTION","match JSON values","GateError: pair_projection",
                          "readonly_precheck.md","revision verifier")
        item["root_cause"]="初版比较了嵌套对象的字段顺序。JSON 落盘时键已排序，CSV 保留插入顺序。改为严格比较解析值，保留数组顺序。"
        failures.append(item)
    return failures


def _check_imports(run,source):
    for r in source:
        path=Path(r["path"])
        ctl.write(run/"snapshot"/path,(ctl.ROOT/path).read_bytes())
        require(digest(run/"snapshot"/path)==r["sha256"],"snapshot_file_changed")


def _compute(args,run,authority,inputs,environment,budget):
    from . import pilot_seal, pilot_counterexamples, pilot_journal
    limit=logical_bytes(ctl.RUNS)+RESERVE
    budget.reserve(run.name,{"cpu_s":ctl.CPU_RESERVATION},RESERVE)
    start=budget.start(run.name)
    run.mkdir(parents=True,exist_ok=False)
    began=ctl.now()
    counts=dict(tests_pass=0,tests_expected=134,new_pass=0,attempts_current=0,attempts_across_runs=0,
                audit_expected=11,test_wall_s=0,sampling_wall_s=0,original_run=ORIGINAL)
    failures=_failure_history(args,run)
    inherited=len(failures)
    status="返工"
    source=control.collect_source()

    def heartbeat(step,count):
        elapsed=time.monotonic()-start
        require(elapsed<ctl.CPU_RESERVATION-20 and logical_bytes(ctl.RUNS)<limit-5*1024**2,"review_reservation")
        budget.add("heartbeat",run=run.name,step=step,items=count,cpu_s=elapsed)

    try:
        ctl.dumped(run/"authority.json",authority)
        ctl.dumped(run/"dependencies.json",inputs)
        runtime=_thread_state()
        ctl.dumped(run/"environment.json",ctl.environment_details(environment)|{"Pillow":ctl.metadata.version("Pillow"),
                   "numpy_openblas":runtime})
        require(runtime["threads"]==1,"numerical_runtime_not_single_threaded")
        if args.retry_from:
            counts["diagnosis"]=_diagnosis(run)
            ctl.write(run/"runtime_precheck.md","""# 线程设置复核

[事实] 首轮 134/134 项夹具通过，净距通过 36/36，谱逐值核验只通过 15/36，因此整轮返工。初次只读环境探针发现 threadpoolctl 未安装，改用已加载的 NumPy 库直接读取线程数。两个全新的进程分别按旧顺序和修正顺序加载，scipy_openblas_get_num_threads64_ 分别为 20 和 1。这是同环境复现结果，首轮环境文件只记录了设定值。新运行把实际线程数、库名与哈希写入 environment.json。

[推断] 归约顺序解释了矩阵逐项相同而范数末位不同的现象。现先锁定线程再加载数值库。保持归档矩阵、范数及残差逐值相等要求，未加舍入容差。失败与修订版的分母分开列示。
""")
        ctl.write(run/"readonly_precheck.md","""# 只读自检记录

[事实] 初次运行原汇总的 reproduce_pilot_verify.ps1 时，pilot_binding.audit 在 pair_projection 抛出 GateError，退出 1。该次自检未写运行目录，本文为执行记录摘要。嵌套对象在 JSON 与 CSV 中的键顺序不同。比较器改为解析后按键和值严格核对，列表顺序不变。再次只读验证返回原 103 项、36 席、待复核 0/11 和 426 项封存文件。未重写源表。
""")
        _check_imports(run,source)
        require(authority["archive_passed"] or source==authority["session"]["source"],"revision_source_changed")
        t=time.monotonic()
        counts["original"]=originals()
        counts["source_wall_s"]=time.monotonic()-t
        counts["attempts_across_runs"]=sum(pilot_journal.started_count(p) for p in run.parent.iterdir() if p.is_dir())
        heartbeat("source",counts["original"]["files"])
        _tests(run,source,budget,start,limit,counts,failures)
        heartbeat("fixtures",counts["tests_pass"])
        t=time.monotonic()
        facts=pilot_seal.approval_facts()
        ctl.dumped(run/"approval_facts.json",facts)
        counts["prior_signed"]=facts["signed_count"]
        counts["prior_filed"]=facts["B_on_disk"]["manual_signed"]
        counts["prior_wall_s"]=time.monotonic()-t
        t=time.monotonic()
        tables=pilot_counterexamples.legacy_tables(OLD)
        physical=plain(pilot_counterexamples.probe(OLD))
        ctl.dumped(run/"counterexamples.json",dict(tables=tables,physical=physical))
        counts.update(old_false_accepts=tables["reproduced"]+physical["reproduced"],
                      stale_digest_control=tables["stale_packet_control"]["old_actual"],
                      probe_wall_s=time.monotonic()-t)
        require(physical["passed"] and tables["count"]==physical["count"]==3,"counterexample_controls")
        heartbeat("in_memory_controls",6)
        t=time.monotonic()
        stats,view,replay=binding.audit(OLD,replay=True)
        ctl.table(run/"closure_view.csv",view)
        ctl.table(run/"replay_checks.csv",replay)
        counts.update(binding=stats,replay_pass=sum(r["passed"] for r in replay),binding_wall_s=time.monotonic()-t)
        require(stats["streams"]==90 and stats["sparse"]==18 and counts["replay_pass"]==36 and
                all(r["U_error"]==r["spacing_error_m"]==0 for r in replay),"replay_failed")
        heartbeat("table_and_streams",len(view))
        _physical(run,counts,view,heartbeat,failures)
        require(source==control.collect_source() and originals()==counts["original"],"changed_during_review")
        control.verify_records(inputs["originals"])
        require(inherited==len(failures) and not (run/"geometries").exists(),"unexpected_attempt")
        status="待复核"
        for r in failures:
            if r["task_id"]==TASK and not r["fix_run_id"]:
                r["fix_run_id"]=run.name
    except BaseException as exc:
        ctl.write(run/"raw_exception.log",traceback.format_exc())
        print(traceback.format_exc(),flush=True)
        failures.append(control.fail("REVIEW-RUN","complete review",str(exc),"raw_exception.log","review only"))
    counts.update(work_wall_s=time.monotonic()-start,history=inherited,new_failures=len(failures)-inherited)
    ctl.dumped(run/"measurements.json",counts)
    ctl.table(run/"failures.csv",failures,ctl.FAILURE_COLUMNS)
    ctl.write(run/"reproduce_verify.ps1",ctl.retrieval_script(run))
    manifest=dict(version=VERSION,task=TASK,kind=KIND,run_id=run.name,summary_id=args.summary_id,start=began,end=ctl.now(),
                  technical_status=status,authority=authority,dependencies=inputs,configuration_and_source=source,
                  accounting=counts,retry_from=args.retry_from,review_of=ORIGINAL,outputs=[
                    path_record(run,p.relative_to(run)) for p in sorted(run.rglob("*")) if p.is_file()])
    ctl.dumped(run/"manifest.json",manifest)
    gate=dict(task=TASK,version=VERSION,run_id=run.name,kind=KIND,technical_status=status,authorize_next_task=False,
              review_of=ORIGINAL,review_expected=11,review_done=0,manual_selection=control.ref(OLD/"manual_selection.json"),
              archive_approval_passed=authority["archive_passed"],
              sealed_sha256={p.relative_to(run).as_posix():digest(p) for p in sorted(run.rglob("*")) if p.is_file()})
    ctl.dumped(run/("gate_pending.json" if status=="待复核" else "gate.json"),gate)
    budget.settle(run.name,cpu_s=time.monotonic()-start)
    return status,counts,failures


def execute(args,authority,environment):
    from .pilot_seal import SUPPLEMENT
    from .manual_gate import audit_path
    require(args.command=="run" and args.review_of==ORIGINAL and args.summary_id,"review_scope")
    run=ctl.RUNS/TASK/ctl.new_id(args.id)
    out=ctl.RUNS/"summary"/ctl.new_id(args.summary_id)
    for path in (run,out,ctl.RUNS/"_budget"):
        ctl.check_path(path)
    if not authority["archive_passed"]:
        require(authority["session"]["review_of"]==ORIGINAL,"session_review_binding")
    with BudgetGuard(ctl.RUNS) as budget:
        budget.open()
        control.budget_guard(args,authority,budget,run,out)
        inputs=control.upstream(authority)
        refs=[OLD/"gate_pending.json",OLD/"manual_selection.json",OLD/"manifest.json",OLD/"pilot_manifest.csv",
              OLD_SUMMARY/"manifest.json",OLD_SUMMARY/"evidence_index.csv",REVIEW,
              ctl.ROOT/SUPPLEMENT,ctl.ROOT/audit_path(B_ID)]
        if args.retry_from:
            prior=run.parent/args.retry_from
            refs.extend([prior/"gate.json",prior/"failures.csv",prior/"raw_exception.log"])
            refs.extend([run.parent/FIRST_REVIEW/"spectrum_checks.csv",run.parent/FIRST_REVIEW/"gate.json"])
        inputs["originals"].extend(control.ref(p) for p in refs)
        inputs.update(kind=KIND,review_of=ORIGINAL,old_summary=SUMMARY)
        status,counts,failures=_compute(args,run,authority,inputs,environment,budget)
        control.summary(run,out,status,counts,failures,budget,authority,revision=True)
        print("REVIEW",run.name,out.name,status.encode("unicode_escape"),counts["tests_pass"],flush=True)
        return int(status=="返工")


def verify(folder, open_book=True):
    """No sampling, RNG, solver, renderer, test execution or file writes."""
    folder=Path(folder).resolve()
    require(folder.parent in (ctl.RUNS/TASK,ctl.RUNS/"summary"),"review_scope")
    info=ctl.read_json(folder/"manifest.json")
    run=ctl.RUNS/TASK/ctl.new_id(info["run_id"])
    manifest=ctl.read_json(run/"manifest.json")
    require(manifest["kind"]==info["kind"]==KIND and info["version"]==manifest["version"]==VERSION and
            manifest["task"]==info["task"]==TASK and run.name==manifest["run_id"] and
            manifest["review_of"]==ORIGINAL and manifest["authority"]["work_order"]["sha256"]==SPEC_DIGEST,
            "review_identity")
    if folder!=run:
        require(folder.parent==ctl.RUNS/"summary" and folder.name==info["summary_id"]==manifest["summary_id"] and
                digest(folder/"evidence_index.csv")==info["index_sha256"] and info["counts"]==manifest["accounting"]
                and manifest["authority"]==info["authority"] and manifest["dependencies"]==info["dependencies"],
                "review_index")
        entries=read_table(folder/"evidence_index.csv")
        require(len(entries)==info["evidence_rows"]==len({r["evidence_id"] for r in entries}),"review_evidence")
        control.verify_records([r for r in entries if r["sha256"]]+[info["gate"],info["run_manifest"]])
        book=ctl.read_json(folder/"budget_at_summary_entry.json")
        require(book["limits"]==LIMITS and set(book["pending"])=={folder.name},"review_budget")
    status=manifest["technical_status"]
    file=run/("gate_pending.json" if status=="待复核" else "gate.json")
    gate=ctl.read_json(file)
    require(gate["run_id"]==run.name and gate["technical_status"]==status==info["technical_status"] and
            gate["kind"]==KIND and gate["review_of"]==ORIGINAL and gate["review_done"]==0 and
            gate["review_expected"]==11 and not gate["authorize_next_task"] and
            gate["manual_selection"]==control.ref(OLD/"manual_selection.json"),"review_gate")
    actual={p.relative_to(run).as_posix():digest(p) for p in run.rglob("*") if p.is_file() and p!=file}
    require(gate["sealed_sha256"]==actual and "manifest.json" in actual and "failures.csv" in actual and
            not (run/"geometries").exists(),"review_sealed_files")
    control.verify_records(manifest["dependencies"]["originals"]+[manifest["authority"]["work_order"]])
    c=ctl.read_json(run/"measurements.json")
    require(c==manifest["accounting"] and c["attempts_current"]==0,"review_count")
    if status=="待复核":
        require(originals()==c["original"],"baseline_change")
        plan=registered(run/"snapshot")
        tests=parse_junit(run/"pytest.xml",plan)
        require(plan==ctl.read_json(run/"registered_tests.json") and
                len(plan)==len(tests)==c["tests_expected"]==c["tests_pass"]==134 and
                control.test_stats(tests,plan)==c["test_layers"] and all(t["status"]=="passed" for t in tests),
                "review_test_registry")
        binding._match_table(read_table(run/"test_inventory.csv"),tests,"review_inventory")
        stats,view,_=binding.audit(OLD)
        require(stats==c["binding"] and view==read_table(run/"closure_view.csv"),"review_closure")
        replay=read_table(run/"replay_checks.csv")
        require(len(replay)==36 and all(r["candidate"]==v["candidate"] and r["passed"]=="True" and
                r["U_error"]==r["spacing_error_m"]=="0.0" for r,v in zip(replay,view,strict=True)),"review_draws")
        for label in ("clearance","spectrum"):
            rows=[ctl.read_json(run/label/(v["candidate"]+".json")) for v in view]
            require(all(r["passed"] and r["candidate"]==v["candidate"] for r,v in zip(rows,view,strict=True))
                    and c[label+"_pass"]==36,"review_physical")
            binding._match_table(read_table(run/(label+"_checks.csv")),rows,"review_physical_tables")
        require(c["certified"]==72 and c["new_failures"]==0 and c["prior_signed"]==18,"review_result")
    else:
        require(status=="返工" and (run/"raw_exception.log").exists(),"review_failure")
    if open_book:
        ledger=BudgetGuard(ctl.RUNS)
        ledger.open()
        require(logical_bytes(ctl.RUNS)<=LIMITS["disk_bytes"] and all(v<=LIMITS[k] for k,v in ledger.spent().items())
                and all(sum(e["kind"]=="settle" and e.get("run")==name for e in ledger.events)==1
                        for name in {run.name,folder.name}),"review_accounts")
    return dict(run_id=run.name,technical_status=status,tests=c["tests_pass"],attempts=0,
                accepted=36 if status=="待复核" else 0,review_of=ORIGINAL,certified=c.get("certified",0),
                manual_expected=11,manual_signed=0,files=len(actual),authorize_next_task=False)


def report(run,status,c):
    loc=f"../../{TASK}/{run.name}"
    original=f"../../{TASK}/{ORIGINAL}"
    base=f"""# P2.1-B　Astra 评审复验

**{status}**　[修订证据]({loc}/) · [原 36 席]({original}/pilot_manifest.csv) · [核图清单]({original}/manual_selection.json) · [失败记录](failures.csv) · [资源](budget.md)

[事实] 按 PI 指示以 [Astra 评审](../../../../reviews/P2.1B/{REVIEW.name}) 为依据。源运行 {ORIGINAL}，本次 {run.name}。工单 1.2，保留原顺序、原阈值和 36 个首抽。新增候选 0，换样 0。未执行后续任务、盲测、荷载计算或外部求解。

[事实] [登记测试]({loc}/test_inventory.csv) 共 {c['tests_pass']}/{c['tests_expected']}，耗时 {c['test_wall_s']:.3f} s。继承和预检记录 {c['history']} 条，本轮新增失败 {c['new_failures']} 条。计算与检查耗时 {c['work_wall_s']:.3f} s，含封存的结算见资源记录。
"""
    if status=="返工":
        return base+f"\n[事实] 在失败处停止，未完成的项目不计入通过。见[异常原文]({loc}/raw_exception.log)与[本轮计数]({loc}/measurements.json)。\n"
    b=c["binding"]
    d=c.get("diagnosis")
    diagnosis=(f"""[事实] [首轮失败包](../../{TASK}/{FIRST_REVIEW}/) 保留。首轮谱值严格复现 {d['previous_matches']}/36，矩阵摘要 36/36 相同，范数最大相对差 {d['max_norm_delta']:.4g}，逐席最大残差的最大绝对差 {d['max_residual_delta']:.4g}。两种导入顺序实测 20 与 1 线程。改为先锁单线程，再加载数值库，逐值严格核验 36/36。见[线程核对]({loc}/runtime_precheck.md)及[逐席误差]({loc}/thread_diagnosis.csv)。""" if d else "")
    sample=ctl.read_json(OLD/"sampling_counts.json")
    tests=c["test_layers"]
    def duration(key):
        return f"{tests[key]['elapsed_s']:.3f}"
    return base+f"""
## 逐项结果

[推断] 应修正数据交接、拒收留痕和两个数值边界。原 36 席的判定均未改变。新版本仅补充证据，未形成第二批样本。以下秒数按各项实测，测试分项时间已包含在总测试时间中。

|范围|通过数与分母|误差、异常及处置|耗时 s|证据|
|---|---:|---|---:|---|
|源包只读复核|{c['original']['files']}/426 文件，103/103 原测试|摘要差异 0，第一次字段顺序误报已记录|{c['source_wall_s']:.3f}|[记录]({loc}/readonly_precheck.md)|
|回归|{c['tests_pass']-c['new_pass']}/103 原项，{c['new_pass']}/31 新项|漏项、错因、跳过各 0|{c['test_wall_s']:.3f}|[明细]({loc}/test_inventory.csv)|
|A1 封口前置|7/7 夹具，P2.1-A 原件 {c['prior_signed']}/18|换运行、变更哈希、缺项与前级待核均拒绝。P2.1-A 机器归档 {c['prior_filed']}/18|{duration('seal')} + {c['prior_wall_s']:.3f}|[实物核对]({loc}/approval_facts.json)|
|B1 闭包关联|{b['joins']}/36 席，{b['pairs']}/990 对|原组号直连 {b['raw_group_matches']}/36，复建 {b['groups']} 组。遗漏、重行、跨用途泄漏均 0|与 B2 合计|[关联表]({loc}/closure_view.csv)|
|B2 来源、用途与随机流|36/36 席，{b['streams']}/90 流，{b['sparse']}/18 初向量|清单 {b['columns']} 列与源记录一致。首个 U 和格距最大绝对差均 0，十六进制、局部点与初向量摘要错配 0|{c['binding_wall_s']:.3f}|[重放]({loc}/replay_checks.csv)|
|B1、B2 故障注入|11/11|异包、几何错配、用途交换、第二数、点序和谱值均按预期拒绝，同父与近重复链通过|{duration('binding')}|[逐项日志]({loc}/pytest.xml)|
|B3 试次与补抽|6/6 新项，原第 20 次两种边界 2/2|三处中断留未决，放行 0。异常和裸错误码补抽 0，跨席重复缺陷停机|{duration('journal')}|[日志]({loc}/pytest.xml)|
|B4 斜杆边界|3/3 组，24/24 排列|等号与负侧拒绝，正侧通过。两侧各差 10⁻⁸ m|{duration('clearance')}|[夹具]({loc}/test_inventory.csv)|
|B4 原样板净距|{c['clearance_pass']}/36，{c['total_pairs']:,} 对纳入筛查|最小余量 {c['min_margin_m']:.12g} m。相对归档的最大绝对差，余量 {c['margin_error_m']:.3g} m，轴距 {c['axis_error_m']:.3g} m|{c['clearance_wall_s']:.3f}|[逐席结果]({loc}/clearance_checks.csv)|
|B5 漏根注入与重求|4/4|漏低端、漏高端都拦截，重求后分别转人工核证、硬拒|{duration('endpoints')}|[负控]({loc}/counterexamples.json)|
|B5 原谱回代|{c['matrix_matches']}/36 矩阵，{c['certified']}/72 端点|最大残差 {c['max_residual']:.8g}，最大 κ {c['max_kappa']:.6f}，最小特征值比 {c['min_ratio']:.8g}|{c['spectrum_wall_s']:.3f}|[逐席证书]({loc}/spectrum_checks.csv)|
|旧快照对照|6/6 已运行|实测旧验收漏过 {c['old_false_accepts']}/6。谱表被改但保留原核图摘要时，旧检查结果为 {c['stale_digest_control']}|{c['probe_wall_s']:.3f}|[内存反例]({loc}/counterexamples.json)|

[事实] 原始几何检查中，最小夹角 {sample['min_angle_deg']:.9f}°，最小法深 {sample['min_normal_depth_m']:.12g} m，坐标最大欧氏误差 {sample['max_coordinate_error_m']:.6g} m。上述三项取自[源包记录]({original}/sampling_counts.json)。本次另行复算净距、刚度矩阵和谱端点。

## 处置与使用边界

{diagnosis}

[事实] 运行号、源包摘要、候选与几何 ID 共同限定每条关联。读取接口为 pilot_binding.read_l1(修订目录 Path, 原运行号, 候选, 几何 ID)，返回副本的 group_id 使用最终闭包，source_group_id 保留原字段。不得按席号或父设计猜测缺失的组别。来源、表格和随机流重放详见[明细]({loc}/measurements.json)。

[事实] 净距沿用原剪枝，对可能接触的杆对用精确有理数比较。谱以归档向量的瑞利商为内界，移位带状 Cholesky 为数值外界。相对 10⁻⁸ 用于数值包围，工单判据保持不变。未获双端证据时停止。测试中的强制中断只发生在隔离夹具内。真实历史试次只能核对已记录的数据。

[推断] 36 个不同父设计覆盖 {b['grids']} 种 (m,n) 网格，V 中 {len(b['validation_shared'])}/6 与 T 共享网格（{', '.join(b['validation_shared'])}）。结论限定为固定模板族内的父设计隔离，不能据此宣称未见拓扑泛化或工程安全。

[待确认] P2.0 与 P2.1-A 的结果补录和 P2.1-A 核图原件已核对，历史父链不变。补录只覆盖前两项。P2.1-B 沿用原核图清单，9 张星标加 07、11，已归档 {c['original']['manual_signed']}/11。人工原件、前级机器封口与有效签发须在正式封口前统一核对。此次没有封口或授权 P2.2-A。
"""
