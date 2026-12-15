"""D controller. Tests, real jobs, comparisons and closing records share a locked budget."""
import sys,time,json,traceback,re
from pathlib import Path
from .. import pilot as ctl
from ..p2_geometry import pilot_control as prev
from ..p2_schema.acceptance import parse_junit
from ..p2_schema.gate_guard import (VERSION,SPEC_DIGEST,MECHANICS_TASK as TASK,archive_bindings,
                                  authorization,fingerprint,path_record,LIMITS,GateError)
from ..p2_schema.budget_guard import BudgetGuard,logical_bytes
from . import plan,runner
from .plan import require,plain,dump,read_table,ref
from .runner import MIB

APDL_FIELDS=("run_id","job","seat_id","mode","scale","planned_steps","modal_requested","load_steps",
             "analysis_segments","mapdl_starts","retry","event_id","timeout_s","elapsed_s","license_wait_s",
             "peak_bytes","disk_peak_bytes","status","directory","exit_code")


def source():
    files=sorted((ctl.ROOT/"Phase_2/src").rglob("*.py"))+sorted(plan.CFG.glob("*.*"))+[ctl.ROOT/plan.TEST]
    for p in files:
        ctl.check_path(p)
    return [ref(p) for p in files if p.is_file()]


def guard(args,authority,book,run,out):
    require(not run.exists() and not out.exists() and run.name!=out.name and not args.direct_authorization and
            args.parent==plan.OLD.name and not args.recover_budget,"D_parent_or_output")
    require(all(authority[k]==v for k,v in archive_bindings(ctl.ROOT,args.approval,TASK).items()),"D_work_order")
    # The original one-off D instruction is retained in its archive only.
    require(authority["archive_passed"] is True and
            authority==authorization(ctl.ROOT,args.approval,None,TASK),"D_approval")
    if args.retry_from:
        last=run.parent/ctl.new_id(args.retry_from)
        require(verify(last,False)["technical_status"]=="返工","D_retry_unbound")
    spent=book.spent()
    require(spent["mapdl_starts"]+12<=LIMITS["mapdl_starts"] and spent["mapdl_s"]+60<LIMITS["mapdl_s"] and
            spent["cpu_s"]+3600+1800<LIMITS["cpu_s"],"D_full_request_unaffordable")
    book.ensure_disk(1536*MIB)
    book.add("D_request",run=run.name,summary=out.name,parent=args.parent,retry_from=args.retry_from,
             request_reference=authority.get("session",{}).get("request_reference"))


def failure(case,expected,actual,log,scope="D"):
    return dict(zip(ctl.FAILURE_COLUMNS,[TASK,case,"",expected,actual,scope,actual,"",log,""]))


def _tests(run,counts,meter,failures,source_info,offline=False):
    from .controls import cases
    registry,functions=cases()
    require(len(registry)==len(functions)>0 and {r["layer"] for r in registry}==
            {"contract","static","modal","apdl","regression","sensitivity"},"D_registry")
    counts["tests_expected"]=len(registry)
    dump(run/"registered_tests.json",registry)
    command=[sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider",plan.TEST,
             "--basetemp",str(run/"pytest_tmp"),"--junitxml",str(run/"pytest.xml"),"-o","junit_family=xunit1"]
    dump(run/"commands.json",dict(controller=sys.argv,cwd=str(ctl.ROOT),pytest=command,
          external_commands=None if offline else "_ansys_tmp/<job>/launch.json",
          ansys=None if offline else runner.initialize()))
    meter.tick("registered_"+str(len(registry)))
    before=time.monotonic()
    code,peak=ctl.monitor_test(command,run,meter.budget,meter.started,meter.limit)
    rows=parse_junit(run/"pytest.xml",registry)
    ctl.table(run/"test_inventory.csv",rows)
    counts.update(tests_pass=sum(r["status"]=="passed" for r in rows),test_layers=prev.test_stats(rows,registry),
                  test_s=time.monotonic()-before,pytest_peak_bytes=peak)
    for r in rows:
        if r["status"]!="passed":
            failures.append(failure(r["case_id"],r["expected"],r["status"]+" "+str(r["result"])[:600],r["log"],"offline"))
    print("OFFLINE",counts["tests_pass"],"/",len(registry),flush=True)
    require(code==0 and counts["tests_pass"]==len(registry)==len(rows),"offline_fixture_failure")
    require(source()==source_info,"D_inputs_changed")


def _log_facts(run,rows):
    for row in rows:
        if row["run_id"]!=run.name or row["status"]=="passed":
            continue
        path=run/"_ansys_tmp"/row["job"]/"solve.out"
        if path.is_file():
            with path.open("rb") as f:
                for raw in f:
                    line=raw.decode("ascii",errors="replace")
                    found=re.search(r"ELAPSED TIME SPENT OBTAINING A LICENSE\s*:\s*([0-9.]+) SECONDS",line)
                    if found:
                        row["license_wait_s"]=float(found[1])
        row["status"]="not_accepted"


def execute(args,authority,environment):
    from .campaign import Campaign
    from ..p2_geometry.pilot_revision import _thread_state
    run=ctl.RUNS/TASK/ctl.new_id(args.id)
    out=ctl.RUNS/"summary"/ctl.new_id(args.summary_id)
    for p in (run,out,ctl.RUNS/"_budget"):
        ctl.check_path(p)
    with BudgetGuard(ctl.RUNS) as book:
        book.open()
        guard(args,authority,book,run,out)
        prior=run.parent/args.retry_from if args.retry_from else plan.REV
        failures=read_table(prior/"failures.csv")
        for row in failures:
            if row["task_id"]==TASK and not row["regression_evidence"].startswith(TASK+"/"):
                row["regression_evidence"]=f"{TASK}/{prior.name}/"+row["regression_evidence"]
        jobs=read_table(prior/"apdl_budget_ledger.csv") if args.retry_from else []
        meter=runner.Meter(run,book,jobs)
        started=ctl.now()
        src=source()
        inputs={"originals":[]}
        counts=dict(tests_pass=0,tests_expected=0,history=len(failures),test_s=0,core_draws=0)
        status="返工"
        campaign=None
        meter.begin("freeze_and_offline",420,128)
        run.mkdir(parents=True,exist_ok=False)
        try:
            dump(run/"authority.json",authority)
            runtime=_thread_state()
            require(runtime["threads"]==1,"BLAS_thread_count")
            runtime_info=ctl.environment_details(environment)|dict(numpy_openblas=runtime,solver=runner.initialize())
            dump(run/"environment_at_entry.json",runtime_info)
            for item in src:
                p=Path(item["path"])
                ctl.write(run/"snapshot"/p,(ctl.ROOT/p).read_bytes())
                require(fingerprint(run/"snapshot"/p)["sha256"]==item["sha256"],"D_snapshot_mismatch")
            inputs=plan.upstream()
            if args.retry_from:
                inputs["originals"]+=[ref(prior/k) for k in ("gate.json","manifest.json","failures.csv","apdl_budget_ledger.csv")]
            dump(run/"dependencies.json",inputs)
            before=time.monotonic()
            data=plan.freeze(run)
            counts.update(core_draws=108,freeze_s=time.monotonic()-before)
            if (prior/"core_draws.csv").exists():
                for f in ("core_draws.csv","expected_before_anchor.json","random_streams.json"):
                    require(fingerprint(prior/f)==fingerprint(run/f),"D_frozen_redraw")
            counts["preflight_s"]=time.monotonic()-meter.started
            _tests(run,counts,meter,failures,src)
            meter.end()
            meter.begin("first_case",420,160)
            campaign=Campaign(run,data,meter,counts)
            campaign.run_all()
            campaign.export()
            from . import table_audit, modal_audit, anchor_audit
            counts["reconciled"]=table_audit.audit(run,run/"tables")
            counts["modal_reconciled"]=modal_audit.audit(run,run/"modal")
            counts["independent_loads"]=anchor_audit.audit(run,run/"anchor")
            require(source()==src,"D_source_changed")
            prev.verify_records(inputs["originals"])
            status="通过"
        except BaseException as error:
            detail=traceback.format_exc()
            print(detail,flush=True)
            ctl.write(run/"raw_exception.log",detail)
            tag=counts.get("current_state","preflight")
            counts["exception"]=str(error)
            if hasattr(error,"ledger"):
                dump(run/"exception_ledger.json",error.ledger)
            failures.append(failure(tag,"ordered D gates",str(error),"raw_exception.log",counts.get("current_job") or "D"))
        meter.end()
        meter.begin("freeze_evidence",180,96)
        if campaign and "summary" not in counts:
            campaign.export()
        _log_facts(run,jobs)
        ctl.table(run/"apdl_budget_ledger.csv",jobs,APDL_FIELDS)
        current=[r for r in jobs if r["run_id"]==run.name]
        starts=sum(r["mapdl_starts"] for r in current)
        dump(run/"environment.json",locals().get("runtime_info",environment)|
             dict(mapdl_process=bool(starts),mapdl_starts=starts))
        for row in (campaign.t["comparisons"] if campaign else []):
            if row["check"]=="native_storage_diagnostic" and not row["passed"]:
                failures.append(failure(row["state"],"raw SMISC,1 rel <= 1e-12",str(row["rel"]),
                             "comparisons.csv","native_storage_diagnostic"))
        counts.update(cpu_before_close_s=meter.cpu,mapdl_s=sum(r["elapsed_s"] for r in current),
                      mapdl_starts=sum(r["mapdl_starts"] for r in current),
                      job_pass=sum(r["status"]=="passed" for r in current),
                      license_s=sum(r["license_wait_s"] or 0. for r in current),
                      new_failures=len(failures)-counts["history"])
        if status=="通过":
            for row in failures:
                if row["task_id"]==TASK and not row["fix_run_id"] and row["quarantine_scope"]!="native_storage_diagnostic":
                    row["fix_run_id"]=run.name
        ctl.table(run/"failures.csv",failures,ctl.FAILURE_COLUMNS)
        dump(run/"measurements.json",counts)
        ctl.write(run/"budget.md",f"本次 MAPDL {starts} 次。详见[总包预算](../../summary/{out.name}/budget.md)。\n")
        ctl.write(run/"report.md",report(run,counts,status))
        ctl.write(run/"reproduce_verify.ps1",ctl.retrieval_script(run))
        manifest=dict(version=VERSION,task=TASK,run_id=run.name,summary_id=out.name,technical_status=status,
             start=started,end=ctl.now(),authority=authority,parent=args.parent,retry_from=args.retry_from,
             dependencies=inputs,source=src,counts=counts,outputs=[
             path_record(run,p.relative_to(run)) for p in sorted(run.rglob("*")) if p.is_file()])
        dump(run/"manifest.json",manifest)
        dump(run/"gate.json",dict(task=TASK,version=VERSION,run_id=run.name,technical_status=status,
             authorize_next_task=False,work_order_sha256=SPEC_DIGEST,
             sealed_sha256={r["path"]:r["sha256"] for r in manifest["outputs"]}|
                           {"manifest.json":fingerprint(run/"manifest.json")["sha256"]}))
        meter.end()
        close(run,out,manifest,book,meter.cpu)
        print("RESULT",run.name,out.name,counts["tests_pass"],counts["job_pass"],status.encode("unicode_escape"),flush=True)
        return int(status!="通过")


def report(run,c,status):
    t=c.get("summary",{})
    failure=c.get("exception","无")
    error_rows="\n".join(f"|{k}|{v['passed']}/{v['total']}|{v['max_rel']:.6g}|{v['max_abs']:.6g}|"
                         for k,v in sorted(c.get("errors",{}).items()))
    tests="\n".join(f"|{k}|{v['passed']}/{v['total']}|{v['elapsed_s']:.3f}|{v['issues'] or '无'}|"
                    for k,v in sorted(c.get("test_layers",{}).items()))
    return f"""# P2.2-A 有限元标签与跨端核验

**{status}**　运行 {run.name}。[运行目录](../../p2_2a/{run.name}/) · [失败表](failures.csv) · [预算](budget.md)

[事实] 仅执行工单 1.2 第 4 节及其指定回归。上游取原 C 与同批复验，沿用 36 个闭包，P2.1-A、B 核图原件分别为 18 与 11 项。补录用于核对前级结果，D 执行依据单列于 authority.json。未启动 E、扩库、盲测、GPU 训练或 MST。

[事实] 本轮异常为 {failure}。本轮新增失败记录 {c['new_failures']}，继承 {c['history']}。下表记录进入相应检查并按项完成的数量，未运行的条目不作物理判定。每行原始误差、最差 ID 与分母见运行目录内的对应文件。

|范围|完成量与分母|证据|
|---|---:|---|
|预抽杆|{c['core_draws']}/108|core_draws.csv、random_streams.json|
|离线验收|{c['tests_pass']}/{c['tests_expected']}|test_inventory.csv、pytest.xml|
|健康静力|{c.get('healthy',0)}/36|direct_manifest.csv、states/|
|组合重构|{c.get('combos',0)}/864|combination_checks.csv|
|独立留出|{c.get('ood',0)}/36|ood_candidates.csv、ood_eval/|
|主清单直解|{c.get('main',0)}/{c.get('main_expected','625 或 626，待锁杆')}|expected_before_anchor.json、expected_locked.json|
|独立重建对账|{c.get('rebuild',0)} 条，含候选|solver_checks.csv、comparisons.csv|
|MAPDL 作业|{c['job_pass']}/12|apdl_budget_ledger.csv、_ansys_tmp/|
|跨端静力通道|{c.get('cross',0)}/261|apdl_channels.csv|
|无预应力模态|{t.get('modal_checks',{}).get('passed',0)}/4|modal_checks.csv、apdl_pairs/|
|核心配对|{c.get('core',0)}/108|damaged_pairs_manifest.csv|
|同杆锚点|{c.get('anchor_states',0)}/3|anchor_scan.csv、anchor_manifest.csv、state_differences.csv|
|方向与差分|{c.get('gradients',0)}/19，{t.get('gradient_manifest',{}).get('passed',0)}/152|gradient_manifest.csv|
|FE 回归|{c.get('regression',0)}/6 状态，{t.get('regression_manifest',{}).get('passed',0)}/36 项|regression_manifest.csv|

[事实] 预检 {c.get('preflight_s',0):.3f} s，测试 {c['test_s']:.3f} s，收尾前 CPU 墙钟 {c['cpu_before_close_s']:.3f} s，MAPDL {c['mapdl_s']:.3f} s。各态分段计时及进程耗用见 timings.csv 和 apdl_budget_ledger.csv，未到达的步骤不生成空通过项。

|离线层|通过/登记|用例秒数|异常|
|---|---:|---:|---|
{tests}

[事实] 分项节点力、合力、力矩最大归一误差依次为 {c.get('worst_nodal_rel')}、{c.get('worst_resultant_rel')}、{c.get('worst_moment_rel')}。静力检查最大值 {c.get('worst_maximum')}，最大谱残差 {c.get('worst_max_eigen_residual')}。双强 {c.get('dual','待核')}/108，锚点杆号 {c.get('anchor','待核')}。差分最大误差 {c.get('worst_error')}，回归最大误差 {c.get('worst_max_error')}。None 表示尚无实测值。

|比较及通道|通过/分母|最大相对差|最大绝对差（m 或 N）|
|---|---:|---:|---:|
{error_rows}

[事实] 事前登记的 MAPDL 双精度轴力由 POST1 按活动材料、截面、端点和实解位移计算。另保留原生 LINK180 SMISC,1，单独与 Python 对账，报告其同端叠加误差。原生存储诊断不替代双精度验收。依据为 Phase_1/probes/p1_a3a_multiload_schema/report.md 第 58 行。静力面载不转为模态质量。各直接状态用同一个独立受力积分和中性重演流程。物理键中的名义组合摘要和实际直解力摘要分别保留。

[推断] 当前证据只适用于已核验的合成小变形轴杆模型。固定载下的静力等价无法支持机制识别，也不能推出工程安全性。未通过 D 全部检查时不发布任何可训练标签。

[待确认] 结果交 PI 复核。没有获准进入下一任务。
"""


def close(run,out,manifest,book,cpu):
    book.reserve(out.name,{"cpu_s":90},32*MIB)
    t=book.start(out.name)
    out.mkdir(parents=True,exist_ok=False)
    record=book.snapshot()
    c=manifest["counts"]
    spent=record["spent"]
    for src,dst in (("report.md","pilot_summary.md"),("failures.csv","failures.csv"),
                    ("apdl_budget_ledger.csv","apdl_budget_ledger.csv")):
        ctl.write(out/dst,(run/src).read_bytes())
    budget=f"""# D 资源核对

[事实] 本轮计算和证据封存 CPU {cpu:.3f} s，MAPDL 真实启动 {c['mapdl_starts']} 次，累计本轮 {c['mapdl_s']:.3f} s，日志可核许可等待 {c['license_s']:.3f} s。单测进程工作集峰值 {c.get('pytest_peak_bytes',0):,} B。作业明细列出请求步数、已核步数、模态请求、已核分析段、失败重试、进程及临时盘峰值。空白许可值代表日志不可核，不能视作实测 0。

[事实] 已完成健康母图 {c.get('healthy',0)}/36，模型状态 {c.get('states',0)}，主清单 {c.get('main',0)}，静力已核步 {c.get('steps',0)}/87，模态已核段 {c.get('modal',0)}/4。另计独立重建 {c.get('rebuild',0)} 次，支承扰动 {c.get('support_rhs',0)} 次，筛杆候选 {c.get('scans',0)}，切线 {c.get('tangent_rhs',0)}，回归额外直解 {c.get('regression_rhs',0)}。

[事实] 至汇总入口全工单 CPU {spent['cpu_s']:.3f}/14400 s，MAPDL {spent['mapdl_starts']}/15 次和 {spent['mapdl_s']:.3f}/2700 s，GPU {spent['gpu_s']}/7200 s，目录峰值 {record['disk_peak_bytes']:,}/4,294,967,296 B。汇总自身以 {out.name} 在 ../../_budget/events 单列结算。
"""
    ctl.write(out/"budget.md",budget)
    if manifest["technical_status"]=="通过":
        times=read_table(run/"timings.csv")
        jobs=read_table(run/"apdl_budget_ledger.csv")
        scale_rows=[]
        for scale in ("S1","S2","S3","S4","S5"):
            j=min((j for j in jobs if j["mode"]=="H" and j["scale"]==scale and j["run_id"]==run.name),
                  key=lambda j:j["seat_id"])
            trow=next(v for v in times if v["seat"]==j["seat_id"] and v["state"].endswith("_H"))
            scale_rows.append(trow|{"mapdl_"+k:j[k] for k in ("job","elapsed_s","license_wait_s","peak_bytes","disk_peak_bytes")})
        ctl.table(out/"scale_resources.csv",scale_rows)
    dump(out/"budget_at_summary_entry.json",record)
    ctl.write(out/"reproduce_pilot_verify.ps1",ctl.retrieval_script(out))
    ctl.write(out/"reproduce_pilot_compute.ps1",prev.compute_script().replace("p2_1b",TASK).replace("parent card","parent C"))
    authority=manifest["authority"]
    paths=[ref(p) for folder in (run,out) for p in sorted(folder.rglob("*")) if p.is_file()]
    paths+=manifest["dependencies"]["originals"]+[authority["work_order"],authority["approval"],*authority["reviews"]]
    status=manifest["technical_status"]
    idx=[dict(evidence_id=f"D-{i:05d}",**item,metric_key=Path(item["path"]).stem,status=status,
              reviewed_date=manifest["dependencies"].get("date","") if "manual/" in item["path"] else "")
         for i,item in enumerate(paths,1)]
    ctl.table(out/"evidence_index.csv",idx)
    dump(out/"manifest.json",dict(task=TASK,version=VERSION,technical_status=status,run_id=run.name,summary_id=out.name,
         index_sha256=fingerprint(out/"evidence_index.csv")["sha256"],evidence_rows=len(idx),authority=authority,
         dependencies=manifest["dependencies"],counts=c,gate=ref(run/"gate.json"),run_manifest=ref(run/"manifest.json")))
    book.settle(out.name,cpu_s=time.monotonic()-t)


def verify(folder,open_book=True):
    folder=Path(folder).resolve()
    require(folder.parent in (ctl.RUNS/TASK,ctl.RUNS/"summary"),"D_folder")
    info=ctl.read_json(folder/"manifest.json")
    run=ctl.RUNS/TASK/ctl.new_id(info["run_id"])
    manifest=ctl.read_json(run/"manifest.json")
    if run!=folder:
        require(folder.parent==ctl.RUNS/"summary" and folder.name==manifest["summary_id"]==info["summary_id"] and
                fingerprint(folder/"evidence_index.csv")["sha256"]==info["index_sha256"] and
                info["counts"]==manifest["counts"] and info["authority"]==manifest["authority"],"D_index")
        entries=read_table(folder/"evidence_index.csv")
        require(len(entries)==len({r["evidence_id"] for r in entries})==info["evidence_rows"],"D_index_count")
        prev.verify_records([r for r in entries if r["sha256"]]+[info["gate"],info["run_manifest"]])
    gate=ctl.read_json(run/"gate.json")
    status=gate["technical_status"]
    require(manifest["version"]==info["version"]==gate["version"]==VERSION and manifest["task"]==gate["task"]==TASK
            and manifest["run_id"]==gate["run_id"]==run.name and status==manifest["technical_status"]==info["technical_status"]
            and manifest["authority"]["work_order"]["sha256"]==SPEC_DIGEST and not gate["authorize_next_task"],"D_identity")
    actual={p.relative_to(run).as_posix():fingerprint(p)["sha256"] for p in run.rglob("*") if p.is_file() and p!=run/"gate.json"}
    require(actual==gate["sealed_sha256"] and all(k in actual for k in ("manifest.json","report.md","failures.csv")),
            "D_hash_set")
    prev.verify_records(manifest["dependencies"]["originals"]+[manifest["authority"]["work_order"]])
    counts=ctl.read_json(run/"measurements.json")
    require(counts==manifest["counts"],"D_measurements")
    if status=="通过":
        registry=ctl.read_json(run/"registered_tests.json")
        rows=parse_junit(run/"pytest.xml",registry)
        require(len(rows)==len(registry)==counts["tests_pass"]==counts["tests_expected"] and
                all(r["status"]=="passed" for r in rows),"D_test_coverage")
        wanted=ctl.read_json(run/"expected_locked.json")
        main=read_table(run/"direct_manifest.csv")
        channels=read_table(run/"apdl_channels.csv")
        require(len(main)==len(wanted["main"])==626-wanted["overlap"] and
                {tuple(json.loads(r["key"])) for r in main}=={tuple(k) for k in wanted["main"]} and
                len(channels)==261 and {(tuple(json.loads(r["key"])),r["channel"]) for r in channels}==
                {(tuple(k),ch) for k in wanted["cross"] for ch in ("u","N","R")},"D_keys")
        from .table_audit import verify_tables
        verify_tables(run)
        require(all(v["passed"]==v["total"] and v["max_rel"]<=(1e-6 if k.startswith("cross") else 1e-12)
                    for k,v in counts["errors"].items() if not k.startswith("native_storage")),"D_saved_errors")
        require(counts["job_pass"]==12 and counts["steps"]==87 and counts["cross"]==261,"D_jobs")
    else:
        require(status=="返工" and "raw_exception.log" in actual,"D_failure_missing")
    if open_book:
        book=BudgetGuard(ctl.RUNS)
        book.open()
        require(not book.pending() and logical_bytes(ctl.RUNS)<=LIMITS["disk_bytes"] and
                all(amount<=LIMITS[k] for k,amount in book.spent().items()),"D_budget")
        for name in (run.name,folder.name):
            require(sum(r["kind"]=="settle" and r.get("run")==name for r in book.events)==1,"D_settlement")
    return dict(run_id=run.name,technical_status=status,files=len(actual),tests=counts["tests_pass"],
                main=counts.get("main",0),jobs=counts["job_pass"],modal=counts.get("modal",0),authorize_next_task=False)
