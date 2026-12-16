"""Offline, pinned E review. No training, inference, FE execution or authorization to proceed."""
from pathlib import Path
from collections import Counter
import json,os,sys,time,traceback,math
from .. import pilot as ctl
from ..p2_schema.budget_guard import BudgetGuard,logical_bytes
from ..p2_schema.gate_guard import (APPROVAL,SANITY_TASK as TASK,SPEC_DIGEST,VERSION,
        LIMITS,archive_bindings,authorization,GateError,SPEC)
from ..p2_schema.acceptance import parse_junit
from ..p2_geometry.pilot_sampler import plain,require,read_table
from . import run_sanity as e
from .revision_controls import registry

KIND="e_evidence_revision"
SCOPE="frozen-E-evidence-only"
HISTORIES=(
    ("20261215T134825_3b312d18","20261215T134825_d9679700",
     "DD081F097B4B11027D8C98A46B6AA2DE02518BCA48A7222F3AF5EDE8E0F32FA8",
     "8C615953A2AD834FF1725D8B2F30006708821C07F5B6299EF706E4DAE5E7CE6B"),
    ("20261215T134901_d7ffd53d","20261215T134901_d21c2509",
     "458CEE9CDE3C1376C9D905B57E341C768C569C02BCB17B6300F4EE7153D83305",
     "D7BED89ABB1FC8355DE38F6948B712C8376614A148E517719BAA568F9FB005F8"),
    ("20261215T134954_65b5c18d","20261215T134954_fd2731de",
     "6CB810839A02D596C139276B2976E82EA85A4823A9AE659FC717BB2E97F57235",
     "E447A21912932FACA1330ED7CAEB7FFD6CB1AC6FFDE4BF930AA6AA04EA717786"))
RUN=ctl.RUNS/TASK/HISTORIES[-1][0]
SUMMARY=ctl.RUNS/"summary"/HISTORIES[-1][1]
INDEX=HISTORIES[-1][3]
REVIEWS=ctl.ROOT/"Phase_2/reviews/P2.3Sanity"
PINS={
    REVIEWS/("astra_result_"+SUMMARY.name+".md"):"7D2D52AF1843FA0A797FE0D334C514E3BDE0BEBBC05A800EEF574A49BA3462E1",
    REVIEWS/"EXPERIMENT_AUDIT.md":"E9C2E8F365D66B2A2436ADCF53F1E066D8A98E1E971F597B43D6D69E1CB8C658",
    REVIEWS/"EXPERIMENT_AUDIT.json":"B3B1865457464550834D83560C5F606E7936D3F299F258F0FA87081DF7A6B8EA",
    SUMMARY/"manifest.json":"F9F1878B06B3EF1568DA233C3A281E535D82AA4E144CFCD4132565F64455B674",
    ctl.ROOT/SPEC:SPEC_DIGEST,e.CONFIG:e.PIN}
for rid,sid,gate,index in HISTORIES:
    PINS[ctl.RUNS/TASK/rid/"gate.json"]=gate
    PINS[ctl.RUNS/"summary"/sid/"evidence_index.csv"]=index
KEYS={"per_pair_metrics.csv":"arm,epoch,role,stage,parent,healthy,damaged",
      "dev_curves.csv":"arm,epoch","snapshot_scores.csv":"arm,role,stage,epoch",
      "gradient_audit.csv":"snapshot,direction,point,channel,h",
      "gradient_summary.csv":"snapshot,channel,point,mode,member_role,signal",
      "symmetry_regression.csv":"arm,precision,tag,case,load_id,channel",
      "frozen_denominators.csv":"group,parent,healthy,damaged",
      "feature_access.csv":"log,ordinal_in_log","single_graph_checks.csv":"step",
      "test_inventory.csv":"case_id","history.csv":"run_id","checks.csv":"step",
      "review_actions.csv":"issue","failures.csv":"record_ordinal",
      "renumbering.csv":"arm,precision,tag,channel","directions.csv":"group",
      "access_and_cost.json":"scale","stage_charges.csv":"event",
      "gpu_cost_profile.json":"scales[].scale","selection.json":"arm",
      "batches.json":"epoch,update","metric_keys.csv":"file"}
STEPS=("integrity","controls","pairs","vectors","records","reconcile")
CAPS=(240,420,180,180,180,240)
PINNED=tuple(PINS)


def pins():
    for f,pin in PINS.items():
        require(e.sha(f)==pin,"E_reference_changed:"+str(f))
    return [e.ref(p) for p in PINNED]


def scope(args):
    require(args.command=="review-e" and args.scope==SCOPE and args.parent==RUN.name and
            args.review_of==SUMMARY.name and args.review_index_sha256==INDEX,"review_scope")
    bind=archive_bindings(ctl.ROOT,APPROVAL,TASK)
    try:
        current=authorization(ctl.ROOT,APPROVAL,None,TASK)
        finding="current_record_only"
    except GateError as exc:
        finding=str(exc)
    return bind|dict(kind=KIND,scope=SCOPE,parent=RUN.name,source_index_sha256=INDEX,
        origin="用户要求依据 Phase_2/reviews/P2.3Sanity 复核并修订同批存量证据。",
        archive_finding=finding,original_E_archive_passed=False,formal_acceptance=False,
        authorize_compute=False,authorize_next_task=False,allow_training=False,allow_solver=False)


def history(book=None):
    results=[]
    for i,(rid,sid,gate,index) in enumerate(HISTORIES):
        folder=ctl.RUNS/TASK/rid
        old=e._archive(folder,True,active_book=book,identity_only=True)
        m=ctl.read_json(folder/"manifest.json")
        c=m["counts"]
        count=sum(e.sha(folder/"snapshot"/r["path"])==r["sha256"] for r in m["source"])
        pre=c["steps"]["preflight"]["passed"]
        require(old["files"]==(76,174,1359)[i] and count==(0,83,83)[i] and pre==(i>0)
                and old["technical_status"]==("返工","返工","受限通过")[i] and
                not m["authority"]["archive_passed"] and m["retry_from"]==(HISTORIES[i-1][0] if i else None),
                "history_binding")
        if i:
            t={r["case_id"]:r for r in read_table(folder/"test_inventory.csv")}
            require(t["E-NET-shared"]["status"]==("failure" if i==1 else "passed")
                    and (i==1 or t["E-NET-slot-permutation"]["status"]=="passed"),"history_fixture")
        results.append(dict(run_id=rid,summary_id=sid,original_status=old["technical_status"],
          index_files=old["files"],sealed_files=len(ctl.read_json(folder/"gate.json")["sealed_sha256"]),
          preflight=int(pre),source_snapshots=count,source_expected=len(m["source"]),
          tests_pass=c["tests_pass"],tests_expected=c["tests_expected"],
          commands=("missing" if not (folder/"commands.json").is_file() else "argv -c only"),
          full_launch_record=False,formal_execution_validated=False,retry_scope_verified=False,
          problem=("预检建目录失败，旧报告误列 1/1，缺启动与快照","跨批槽逐位比较失败",
                   "完成单种子诊断，梯度方向和多图增量受限")[i],
          reference=(folder/("raw_exception.log" if not i else "test_inventory.csv")).relative_to(ctl.ROOT).as_posix(),
          check=("preflight=0/1","E-NET-shared","E-NET-shared + E-NET-slot-permutation")[i]))
    return results


def run_tests(run,book,c,failures,start,bound):
    plan=registry()
    require(len(plan)==len({r["case_id"] for r in plan})==50,"revision_registry")
    ctl.dumped(run/"registered_tests.json",plan)
    cmd=[sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider",e.TEST,
        "--basetemp",str(run/"pytest_tmp"),"--junitxml",str(run/"pytest.xml"),"-o","junit_family=xunit1"]
    ctl.dumped(run/"pytest_command.json",dict(argv=cmd,env={"SANITY_REVIEW":SCOPE}))
    os.environ["SANITY_REVIEW"]=SCOPE
    try:
        code,rss=ctl.monitor_test(cmd,run,book,start,bound)
    finally:
        os.environ.pop("SANITY_REVIEW",None)
    rows=parse_junit(run/"pytest.xml",plan)
    ctl.table(run/"test_inventory.csv",rows)
    for row in rows:
        if row["status"]!="passed":
            failures.append(e.failure("E_REVIEW_"+row["case_id"],row["result"],f"{TASK}/{run.name}/"+row["log"],SCOPE))
    c.update(tests_pass=sum(r["status"]=="passed" for r in rows),tests_expected=len(plan))
    require(code==0 and c["tests_pass"]==len(rows)==len(plan),"revision_controls_failed")
    return dict(passed=len(rows),expected=len(plan),rss=rss,layers=dict(Counter(r["layer"] for r in rows)))


def controls_saved(run):
    plan=registry()
    require(ctl.read_json(run/"registered_tests.json")==plan,"review_plan")
    results=parse_junit(run/"pytest.xml",plan)
    rows=read_table(run/"test_inventory.csv")
    require(len(results)==len(rows)==len(plan)==50,"review_inventory")
    for row,item,expected in zip(rows,results,plan,strict=True):
        require(all(row[k]==expected[k]==item[k] for k in expected) and
            item["status"]==row["status"]=="passed" and json.loads(row["result"])==item["result"] and
            float(row["elapsed_s"])==item["elapsed_s"] and row["log"]==item["log"],"review_result")


def derive():
    ratios=[]
    diagnostic=[]
    for r in read_table(RUN/"symmetry_regression.csv"):
        if r["case"]=="renumbering":
            value=float(r["error_l2"])/float(r["denominator"])
            limit={"fp32":1e-5,"fp64":1e-10}[r["precision"]]
            require(float(r["ratio"])==value<=limit==float(r["ratio_limit"]),"review_ratio")
            ratios.append({k:r[k] for k in ("arm","precision","tag","channel","worst_id")}|
                dict(normalized=value,limit=limit,fraction_of_limit=value/limit,hard_passed=True))
        else:
            diagnostic.append({k:r[k] for k in ("arm","precision","tag","case","load_id","channel",
                               "error_l2","units","relative","nonfinite_count")}|
                dict(collected=True,hard_passed="not_applicable",use="physical_deviation_only"))
    require(len(ratios)==48 and len(diagnostic)==288,"review_regression_count")
    return ratios,diagnostic


def review_rows():
    return [dict(issue=k,decision=decision,basis=basis,evidence=ev) for k,decision,basis,ev in (
      ("A1","修复入口，历史待裁决","三次执行缺少可独立验证的完整启动与授权链。移除会话分支，统一核正式审批、运行号、父包、重试来源和额度。","history.csv"),
      ("A2","采纳","封口和默认核验调用同一套逐键、逐值检查。按既定原因拒收十类原反例。","test_inventory.csv"),
      ("B1","采纳","冻结 47 项登记摘要，逐次消费已预测许可。CPU 固定输出夹具检验禁读字段替换、1200 批及 200 个验证分数。","test_inventory.csv"),
      ("B2","采纳","评分侧连接冻结分母。缺一个、失败一个和全缺均保留 V 的 7、12、7，阻止不完整选轮。","test_inventory.csv"),
      ("B3","采纳","全弱、近零、无有效方向与 V/B 空集不会作为充分证据。R 空集单列不可评。","directions.csv"),
      ("B4","采纳","48 个硬项与 288 个仅报告物理偏差的观测分列。归一误差、限值和占比分列。","renumbering.csv"),
      ("B5","采纳，历史缺件保留","按三次原始状态、预检、原件数及失败键复核，未补造首次启动记录。","history.csv"),
      ("B6","采纳","实算预检入账，纯只读复核另计。收尾计入申请，账本含事件和替换临时文件峰值。","test_inventory.csv"),
      ("C1","采纳","按冻结清单区分锚点、V 方向和核心回归。命中、未命中、异杆类三种用途夹具。","test_inventory.csv"),
      ("C2","暂缓新增预测","旧包缺多图逐分量预测。仅核误差分子一致性及汇总，未来获准实验可保存三类快照原序向量。","score_reconciliation.json"))]


def saved(run,c,book=None):
    controls_saved(run)
    require(read_table(run/"history.csv")==[{k:str(v) for k,v in r.items()} for r in history(book)],"review_history")
    original=ctl.read_json(RUN/"measurements.json")
    results=plain(e.saved(RUN,original))
    require(e.limited(original) and results=={k:c[k] for k in ("pairs","records","vectors")},"review_replay")
    require(all(ctl.read_json(run/path)==results[key] for path,key in [
        ("score_reconciliation.json","pairs"),("access_and_cost.json","records"),("vector_reconciliation.json","vectors")]),
        "review_machine_tables")
    for name,values in zip(("renumbering","physical_deviations"),derive(),strict=True):
        require(read_table(run/(name+".csv"))==[{k:str(v) for k,v in r.items()} for r in values],"review_deviations")
    require(read_table(run/"review_actions.csv")==review_rows(),"review_actions")
    return dict(status="受限通过",scope="offline_only",next_task=False)


def report(run,out,c,status):
    base=f"../../{TASK}/{run.name}"
    prior=f"../../{TASK}/{RUN.name}"
    root=f"../../summary/{out.name}"
    lines=["# P2.3-Sanity　存量证据复验与勘误","",
       f"**{status}**　仅复核 {RUN.name} 的既有证据。正式验收待 PI 裁决。","",
       f"[事实] 本次依据 [Astra 主报告](../../../../reviews/P2.3Sanity/astra_result_{SUMMARY.name}.md)、[复算附表](../../../../reviews/P2.3Sanity/EXPERIMENT_AUDIT.md) 和对应 JSON。三者属于同一份审计。未取得另一位主审对同一汇总的独立结论。","",
       f"[事实] [原汇总](../../summary/{SUMMARY.name}/pilot_summary.md) 的索引 SHA-256 为 {INDEX}。沿用 P2.2-A 修订 {e.REV.name}。本次仅使用 CPU 核存量证据和小型夹具，无求解、训练、真实推理、重选轮、滚动调参或换样，未访问盲测。","",
       f"[勘误记录]({base}/history.csv) · [测试]({base}/test_inventory.csv) · [失败]({root}/failures.csv) · [预算]({root}/budget.md) · [原始指标主键]({base}/metric_keys.csv)","",
       "## 复验范围和实耗","",
       "|子步|核验范围与结果|本次墙钟 s|证据|","|---|---|---:|---|"]
    infos={"integrity":("档案","三份索引核回 76/76、174/174、1359/1359。首次预检勘误为 0/1。","history.csv"),
           "controls":("反例及边界","50/50 命中预期，含审计原十项漏检反例。","test_inventory.csv"),
           "pairs":("配对与选轮","11,124/11,124 对次，200/200 轮臂、24/24 快照。","score_reconciliation.json"),
           "vectors":("单图、梯度、回归","2/2 合格步向量，608/608 梯度记录，336/336 回归记录。","vector_reconciliation.json"),
           "records":("访问、测试与成本","原 47/47 测试，15,606/15,606 访问，500/500 实测步，90/90 验证对次。","access_and_cost.json"),
           "reconcile":("交叉核验","完整验收入口复查，同批结果与输入摘要一致。","measurements.json")}
    for name,step in c["steps"].items():
        label,detail,dest=infos[name]
        if not step["passed"]:
            detail="未通过，本步中止。"
            dest="raw_exception.log"
        lines.append(f"|{label}|{detail}|{step['seconds']:.3f}|[查看]({base}/{dest})|")
    if status=="返工":
        lines+=["",f"[事实] 在 {c['stage']} 中止，未完成项不记为通过。[原始日志]({base}/raw_exception.log)"]
    else:
        a=c["vectors"]
        s,g,r=a["single"],a["gradients"],a["regressions"]
        strong,weak=g["groups"]["strong"],g["groups"]["weak"]
        original=ctl.read_json(RUN/"measurements.json")
        lines+=["","## 结论与限制","",
           f"[事实] 36 个独立父组，T/V/B/R 为 12/6/6/12。单图第 740 和 760 步留存向量重算最大差 {s['max_abs_difference']:.3g}。末次最大总量误差 {s['max_total']:.4%}，增量位移 {s['delta_u']:.4%}、轴力 {s['delta_N']:.4%}。","",
           f"[事实] 用原误差分子和冻结真值重聚合，最大总量差 {c['pairs']['max_total_diff']:.3g}。[逐对表]({prior}/per_pair_metrics.csv)中多图未保存所有原序预测，不能逐分量验证这些分子。缺预测夹具保持 V 计划 18，位移强 7、轴力强 12、双强 7，并阻止选轮。","",
           "|最佳轮|用途|总量误差|位移增量胜数|轴力增量胜数|双强联合胜数|","|---|---|---:|---:|---:|---:|"]
        for row in original["score"]["best_scores"]:
            def win(k):
                return f"{row[k+'_wins']}/{row[k+'_strong']}" if row[k+"_strong"] else "不可评"
            lines.append(f"|{row['arm']} 第 {row['epoch']} 轮|{row['role']}|{row['total_rel_L2']:.4%}|{win('u')}|{win('N')}|{win('joint')}|")
        lines+=["",f"[事实] 19 个物理方向，4 个快照，各 2 点、2 通道、2 步长。FE 与网络自身细步最大误差分别为 {g['max_fe_fine']:.5g}、{g['max_ad_fine']:.5g}。去掉步长重复后共 {g['effective']} 项比较，{g['negative']} 项反向，平均余弦 {g['cosine_mean']:.5f}。强信号反向 {strong['negative']}/{strong['n']}，弱信号反向 {weak['negative']}/{weak['n']}。[分层统计]({base}/directions.csv)","",
           f"[事实] [重编号]({base}/renumbering.csv) 48/48 合格。FP32 最大归一误差 {r['max_fp32_ratio']:.9g}，限值 1e-5，占 {r['fractions']['fp32']:.5%}。FP64 最大归一误差 {r['max_fp64_ratio']:.9g}，限值 1e-10，占 {r['fractions']['fp64']:.8%}。原汇总将归一误差误称为阈值占比。","",
           f"[事实] [其余 288 项]({base}/physical_deviations.csv)只报告偏差。反号相对差超过 100% 的有 {r['sign_over_100pct']}/{r['sign_evaluable']}，最大 {r['max_sign_relative']:.2%}。零载最大偏差为 {r['max_zero_u']:.5g} m、{r['max_zero_N']:.5g} N。零载反传有限 24/24。","",
           "[推断] 配对损失改善了部分增量计分，未同时提高总量精度。网络自身导数自洽，仍有强信号反向且未满足严格线性。目前证据仅支持单种子、单一连接族、固定载 M 机制的开发诊断。不能据此确定反演能力、测点充分性或跨工程泛化。","",
           f"[建议] 保留原 D 真值和 E 权重供对照。若将来获准新实验，优先保存第 2 轮、最佳轮和末轮的原序预测，按权重摘要、状态和通道去重。[逐项处理表]({base}/review_actions.csv)"]
    lines+=["","## 历史执行与审查","",
       "[事实] 三次 E 记录沿用同一指令，各自的会话编号不足以独立核实重试权限。首次缺少 83 项源码快照和完整启动命令，后两次只留有 -c 入口及参数。旧包保持原状。统一实算入口现要求正式原件与逐次运行、上游及重试绑定，离线复核没有实算授权。","",
       "[待确认] 历史简记和 D 批准补录不能单独证明 E 三次启动权限。需主审与 PI 对照原件核实执行、两次重试范围及第二份独立审查。不能恢复的部分保留缺证。未作阶段签发，停止于此。"]
    return "\n".join(lines)+"\n"


def source_entries():
    paths=set(PINNED)
    for rid,sid,_,_ in HISTORIES:
        src=ctl.RUNS/TASK/rid
        out=ctl.RUNS/"summary"/sid
        paths.update(src/n for n in ("manifest.json","report.md","measurements.json","failures.csv",
                "test_inventory.csv","raw_exception.log","commands.json","authority.json") if (src/n).is_file())
        paths.update(out/n for n in ("manifest.json","pilot_summary.md","budget.md"))
    paths.update([e.PRIOR/"evidence_index.csv",e.REV/"gate.json",e.D/"gate.json",e.DECISION])
    paths.update(RUN/k for k in KEYS if (RUN/k).is_file())
    return [e.ref(p) for p in sorted(paths)]


def classify(path,base):
    parts=Path(path).parts
    for i,(rid,sid,_,_) in enumerate(HISTORIES):
        if rid in parts or sid in parts:
            return rid,("返工","返工","受限通过")[i]
    if base["run_id"] in parts or base["summary_id"] in parts:
        return base["run_id"],base["technical_status"]
    if "P2.3Sanity" in parts:
        return "Astra","独立审计"
    return "upstream","引用"


def index(run,out,base,refs):
    data={r["path"]:r for r in refs}
    for directory in (run,out):
        for f in sorted(directory.rglob("*")):
            if f.is_file() and f not in (out/"evidence_index.csv",out/"manifest.json"):
                rec=e.ref(f)
                data[rec["path"]]=rec
    result=[]
    for i,(path,record) in enumerate(sorted(data.items()),1):
        origin,status=classify(path,base)
        result.append(dict(evidence_id=f"ER-{i:04d}",**record,source_run=origin,status=status,
            review_status=base["technical_status"],metric_key=KEYS.get(Path(path).name,"file"),
            review_date="2026-12-15" if origin=="Astra" else ""))
    return result


def close(run,out,base,book,c,refs,authority):
    book.reserve(out.name,dict(cpu_s=180),64*e.MIB)
    stamp=book.start(out.name)
    try:
        out.mkdir(exist_ok=False)
        ctl.write(out/"pilot_summary.md",(run/"report.md").read_bytes())
        ctl.write(out/"failures.csv",(run/"failures.csv").read_bytes())
        ctl.write(out/"apdl_budget_ledger.csv",(SUMMARY/"apdl_budget_ledger.csv").read_bytes())
        ctl.write(out/"reproduce_pilot_verify.ps1",ctl.retrieval_script(out))
        ctl.write(out/"reproduce_pilot_compute.ps1",ctl.retrieval_script(out,compute=True).replace(
            "'p2_0'",f"'{TASK}', '--parent', '{e.REV.name}'"))
        state=book.snapshot()
        ctl.dumped(out/"budget_at_entry.json",state)
        events=[ev for ev in book.events if ev["kind"]=="settle" and
                (ev["run"]==run.name or ev["run"].startswith(run.name+"-"))]
        ctl.table(out/"stage_charges.csv",[dict(event=x["seq"],stage=x["run"],**x["actual"]) for x in events])
        cpu=sum(x["actual"]["cpu_s"] for x in events)
        spent=state["spent"]
        ctl.write(out/"budget.md",f"""# P2.3-Sanity 离线复验开销

[事实] 本次汇总前 CPU {cpu:.3f} s，GPU 0 s，新增 MAPDL 及 MST 启动 0，未启动求解。预检和夹具实耗已计入[分段账](stage_charges.csv)。历史 D 只读核验 {c['readonly_s']:.3f} s，按工单 §0.3 单列。早先 E 启动至预占间隔不可追溯为精确 CPU 实耗，未倒填。

[事实] 汇总前全单 CPU {spent['cpu_s']:.3f}/14400 s、GPU {spent['gpu_s']:.3f}/7200 s、MAPDL {spent['mapdl_starts']}/15 次与 {spent['mapdl_s']:.3f}/2700 s。磁盘峰值 {state['disk_peak_bytes']:,}/4,294,967,296 B。汇总事件 {out.name} 单独结算，最新值见[总账](../../_budget/budget_ledger.json)。

[事实] [原 E 成本](../{SUMMARY.name}/budget.md)及[历史进程](apdl_budget_ledger.csv)保留。36 个父组，298 态，625 主直解，12 进程对应 12 静力段、87 步及 4 个同进程模态段，许可等待 65.2 s。原 E 三次尝试中前两次在 GPU 前中止，最终 3,685 次更新含 525 次测速副本更新。显存峰值 127.1/142.0 MiB。""")
        rows=index(run,out,base,refs)
        ctl.table(out/"evidence_index.csv",rows)
        ctl.dumped(out/"manifest.json",base|dict(rows=len(rows),gate=e.ref(run/"gate.json"),counts=c,
            authority=authority,index_sha256=e.sha(out/"evidence_index.csv"),created=ctl.now()))
    finally:
        book.settle(out.name,cpu_s=time.monotonic()-stamp)


def execute(args,environment):
    authority=scope(args)
    run=ctl.RUNS/TASK/ctl.new_id(args.id)
    out=ctl.RUNS/"summary"/ctl.new_id(args.summary_id)
    for folder in (run,out,ctl.RUNS/"_budget"):
        ctl.check_path(folder)
    require(not run.exists() and not out.exists() and run.name!=out.name,"review_output_conflict")
    pins()
    t=time.monotonic()
    prior=e.previous.verify(e.PRIOR)
    require(prior["technical_status"]=="通过" and prior["labels"]==625 and prior["modes"]==72,"D_source")
    readonly=time.monotonic()-t
    with BudgetGuard(ctl.RUNS) as book:
        book.open()
        require(not run.exists() and not out.exists(),"review_output_conflict")
        require(book.spent()["cpu_s"]+sum(CAPS)+120+180<=LIMITS["cpu_s"],"review_retain_close")
        book.ensure_disk(512*e.MIB)
        old=SUMMARY
        if args.retry_from:
            old=run.parent/ctl.new_id(args.retry_from)
            check=verify(old,prior_checked=True)
            require(check["technical_status"]=="返工","review_retry_only")
        src=e.sources()
        refs=source_entries()
        if old!=SUMMARY:
            refs.extend(e.ref(old/k) for k in ("manifest.json","gate.json","failures.csv","raw_exception.log"))
        failures=read_table(old/"failures.csv")
        c=dict(steps={},readonly_s=readonly,source=prior,tests_pass=0,tests_expected=len(registry()),
               history_rows=len(failures))
        base=dict(run_id=run.name,summary_id=out.name,version=VERSION,work_order_sha256=SPEC_DIGEST,
           task=TASK,kind=KIND,parent=RUN.name,review_of=SUMMARY.name,index_origin=INDEX,
           retry_from=args.retry_from,formal_acceptance=False,authorize_next_task=False,
           technical_status="返工")
        begin=ctl.now()
        def step(name,fn):
            c["stage"]=name
            event=run.name if not c["steps"] else run.name+"-"+name
            limit=CAPS[STEPS.index(name)]
            bound=logical_bytes(ctl.RUNS)+64*e.MIB
            book.reserve(event,dict(cpu_s=limit),128*e.MIB)
            t=book.start(event)
            print("START",name,flush=True)
            ok=False
            try:
                result=plain(fn(t,bound))
                require(logical_bytes(ctl.RUNS)<bound and time.monotonic()-t<limit-10,"review_budget_"+name)
                require(src==e.sources() and pins(),"review_source_change")
                c[name]=result
                ok=True
            finally:
                duration=time.monotonic()-t
                c["steps"][name]=dict(passed=ok,seconds=duration,event=event)
                book.settle(event,cpu_s=duration)
                print("END",name,ok,round(duration,3),flush=True)

        def preflight(t,bound):
            run.mkdir(parents=True,exist_ok=False)
            ctl.dumped(run/"authority.json",authority)
            ctl.dumped(run/"environment.json",environment)
            ctl.dumped(run/"commands.json",dict(argv=sys.orig_argv,root=str(ctl.ROOT),args=vars(args),
                       supplemental_test_env={"SANITY_REVIEW":SCOPE}))
            ctl.dumped(run/"dependencies.json",refs)
            ctl.dumped(run/"random_streams.json",dict(new_training_streams=0,source=e.ref(RUN/"random_streams.json"),
                       original=ctl.read_json(RUN/"random_streams.json")))
            for r in src:
                dst=run/"snapshot"/r["path"]
                ctl.write(dst,(ctl.ROOT/r["path"]).read_bytes())
                require(e.sha(dst)==r["sha256"],"snapshot_discrepancy")
            rows=history(book)
            ctl.table(run/"history.csv",rows)
            ctl.table(run/"metric_keys.csv",[dict(file=k,key=v) for k,v in KEYS.items()])
            return dict(files=[r["index_files"] for r in rows],snapshot_files=len(src),source_run_count=3)

        try:
            step("integrity",preflight)
            step("controls",lambda t,b:run_tests(run,book,c,failures,t,b))
            from . import pair_recheck,record_recheck,vector_recheck
            original=ctl.read_json(RUN/"measurements.json")
            def audit(module,name):
                data=plain(module.verify(RUN,original))
                ctl.dumped(run/(name+".json"),data)
                return data
            step("pairs",lambda *_:audit(pair_recheck,"score_reconciliation"))
            def vectors(*_):
                values=audit(vector_recheck,"vector_reconciliation")
                ctl.table(run/"directions.csv",[dict(group=k,**v) for k,v in values["gradients"]["groups"].items()])
                for name,items in zip(("renumbering","physical_deviations"),derive(),strict=True):
                    ctl.table(run/(name+".csv"),items)
                return values
            step("vectors",vectors)
            step("records",lambda *_:audit(record_recheck,"access_and_cost"))
            ctl.table(run/"review_actions.csv",review_rows())
            step("reconcile",lambda *_:saved(run,c,book))
            base["technical_status"]="受限通过"
            for f in failures:
                if f["model_or_state_id"].startswith("E_REVIEW_") and not f["fix_run_id"] and (
                        f["model_or_state_id"][9:] in STEPS or f["model_or_state_id"][9:] in
                        {row["case_id"] for row in registry()}):
                    f["fix_run_id"]=run.name
        except BaseException as err:
            detail=traceback.format_exc()
            ctl.write(run/"raw_exception.log",detail)
            print(detail[-1800:],flush=True)
            c["exception"]=str(err)
            failures.append(e.failure("E_REVIEW_"+c["stage"],err,f"{TASK}/{run.name}/raw_exception.log",SCOPE))
        book.reserve(run.name+"-end",dict(cpu_s=120),64*e.MIB)
        stamp=book.start(run.name+"-end")
        try:
            c["failure_rows"]=len(failures)
            ctl.table(run/"failures.csv",failures,ctl.FAILURE_COLUMNS)
            ctl.table(run/"checks.csv",[dict(step=k,**v) for k,v in c["steps"].items()])
            ctl.dumped(run/"measurements.json",c)
            ctl.write(run/"report.md",report(run,out,c,base["technical_status"]))
            ctl.write(run/"reproduce_verify.ps1",ctl.retrieval_script(run))
            ctl.write(run/"budget.md",f"[分段与累计费用](../../summary/{out.name}/budget.md)")
            ctl.dumped(run/"manifest.json",base|dict(start=begin,end=ctl.now(),counts=c,source=src,
                       authority=authority,inputs=refs,outputs=e.observed(run)))
            ctl.dumped(run/"gate.json",base|dict(sealed_sha256=e.observed(run)))
        finally:
            book.settle(run.name+"-end",cpu_s=time.monotonic()-stamp)
        close(run,out,base,book,c,refs,authority)
        print("SUMMARY",out.name,e.sha(out/"evidence_index.csv"),flush=True)
        print(json.dumps(book.snapshot()),flush=True)
        return int(base["technical_status"]=="返工")


def verify(folder,prior_checked=False):
    folder=Path(folder).resolve()
    meta=ctl.read_json(folder/"manifest.json")
    run=ctl.RUNS/TASK/ctl.new_id(meta["run_id"])
    out=ctl.RUNS/"summary"/ctl.new_id(meta["summary_id"])
    require(folder in (run,out),"review_path")
    g=ctl.read_json(run/"gate.json")
    m=ctl.read_json(run/"manifest.json")
    s=ctl.read_json(out/"manifest.json")
    for record in (g,m,s):
        require(record["task"]==TASK and record["kind"]==KIND and record["version"]==VERSION and
              record["work_order_sha256"]==SPEC_DIGEST and record["run_id"]==run.name and
              record["summary_id"]==out.name and record["parent"]==RUN.name and
              record["index_origin"]==INDEX and record["review_of"]==SUMMARY.name and
              record["technical_status"]==g["technical_status"] and not record["formal_acceptance"] and
              not record["authorize_next_task"],"review_binding")
    pins()
    require(e.observed(run)==g["sealed_sha256"] and s["gate"]==e.ref(run/"gate.json")
            and s["index_sha256"]==e.sha(out/"evidence_index.csv"),"review_seal")
    refs=source_entries()
    if m["retry_from"]:
        old=run.parent/ctl.new_id(m["retry_from"])
        refs.extend(e.ref(old/k) for k in ("manifest.json","gate.json","failures.csv","raw_exception.log"))
    require(m["inputs"]==refs,"review_inputs")
    items=read_table(out/"evidence_index.csv")
    expected=index(run,out,g,refs)
    require(len(items)==s["rows"] and items==[{k:str(v) for k,v in r.items()} for r in expected],"review_index")
    c=ctl.read_json(run/"measurements.json")
    require(c==m["counts"]==s["counts"] and s["authority"]==m["authority"] and
            s["authority"]["scope"]==SCOPE and not s["authority"]["authorize_compute"] and
            len(read_table(out/"failures.csv"))==c["failure_rows"] and
            e.sha(out/"failures.csv")==e.sha(run/"failures.csv") and
            e.sha(run/"report.md")==e.sha(out/"pilot_summary.md"),"review_content")
    if not prior_checked:
        e.previous.verify(e.PRIOR)
    if g["technical_status"]=="受限通过":
        require(set(c["steps"])==set(STEPS) and all(v["passed"] for v in c["steps"].values()) and
                c["tests_pass"]==c["tests_expected"]==50 and saved(run,c)==c["reconcile"],"review_saved")
    else:
        require(g["technical_status"]=="返工" and (run/"raw_exception.log").is_file(),"review_failure")
    book=BudgetGuard(ctl.RUNS)
    book.open()
    require(logical_bytes(ctl.RUNS)<=book.snapshot()["disk_peak_bytes"]<=LIMITS["disk_bytes"]
            and all(v<=LIMITS[k] for k,v in book.spent().items()),"review_budget")
    for key in [v["event"] for v in c["steps"].values()]+[run.name+"-end",out.name]:
        events=[ev for ev in book.events if ev["kind"]=="settle" and ev["run"]==key]
        require(len(events)==1 and set(events[0]["actual"])=={"cpu_s"},"review_charges")
    return dict(run_id=run.name,summary_id=out.name,technical_status=g["technical_status"],
                files=len(items),tests=c["tests_pass"],formal_acceptance=False,authorize_next_task=False)

