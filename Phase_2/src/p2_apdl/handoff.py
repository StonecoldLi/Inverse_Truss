"""Read-only D evidence checks and optional budgeted handoff report. Never launches MAPDL."""
from collections import Counter,defaultdict
import gzip,json,sys,time,traceback
from pathlib import Path
from .. import pilot as ctl
from ..p2_schema.budget_guard import BudgetGuard,logical_bytes
from ..p2_schema.gate_guard import fingerprint,VERSION,MECHANICS_TASK as TASK,LIMITS
from ..p2_geometry.pilot_sampler import require,read_table

RUN=ctl.RUNS/TASK/"20261215T011228_bfe6c3d8"
SUMMARY=ctl.RUNS/"summary/20261215T011228_4bccb7fd"
HASH="F94FAE02E66867CF7ABD9C5EB8420EC6B02D8EE1DC93B5B39A61F8B5F6F3168F"
GATE="38528CF2EB288B36EFDFC797E25F04D046EAEF378F9A90006C803FE7F8FDA5EE"


def read(name):
    return read_table(RUN/(name+".csv"))


def digest(p):
    return fingerprint(p)["sha256"]


def base(active=None):
    require(digest(RUN/"gate.json")==GATE and digest(SUMMARY/"evidence_index.csv")==HASH,"D_input_fingerprint")
    if active is None:
        result=ctl.verify(SUMMARY)
    else:
        book,sid=active
        require(set(book.pending())=={sid} and all(sum(e["kind"]=="settle" and e.get("run")==target
             for e in book.events)==1 for target in (RUN.name,SUMMARY.name)),"audit_budget_binding")
        from .run_p2_2a import verify as verify_d
        result=verify_d(SUMMARY,open_book=False)
    require(result["technical_status"]=="通过" and result["main"]==625 and result["jobs"]==12,"D_result")


def join_files(out):
    import numpy as np
    from .records import read_record
    from ..p2_schema.schema import force_fingerprint
    from ..p2_schema.schema_forces import load_set_identity
    rows=read("direct_manifest")
    grouped=defaultdict(list)
    for row in rows:
        grouped[row["tag"]].append(row)
    controls={}
    joined=[]
    for tag,items in grouped.items():
        folder=RUN/"states"/tag
        l3=read_record(folder/"l3.json.gz")
        l4=read_record(folder/"l4.json.gz")
        if tag.endswith("_H"):
            l3["ood_loads"]=read_record(RUN/"ood_eval"/(tag+"_l3.json.gz"))
            l4["labels"].extend(read_record(RUN/"ood_eval"/(tag+"_l4.json.gz")))
        require(l3["load_set_id"]==l4["load_set_id"]==load_set_identity(l3),"L3_ID "+tag)
        labels={r["case_id"]:r for r in l4["labels"]}
        require(len(labels)==len(l4["labels"])==len(items),"L4_count")
        seat=items[0]["seat"]
        if seat not in controls:
            model=read_record(RUN/"models"/(seat+".json.gz"))["nominal"]
            fixed={(s["node_id"],s["axis"]) for s in model["supports"]}
            mask=np.array([(n,a) in fixed for n in model["node_ids"] for a in "XYZ"])
            controls[seat]=(model,mask)
        model,mask=controls[seat]
        for row in items:
            case=row["case_id"]
            label=labels[case]
            raw=RUN/row["response_path"]
            require(label["raw_output_ref"]["path"]==row["response_path"] and
                    label["raw_output_ref"]["sha256"]==digest(raw).lower(),"raw_ref")
            require(json.loads(row["key"])==[label[k] for k in ("geometry_id","mech_config_id","state_id",
                    "case_type","case_id","solver_id","solve_source")],"label_identity")
            with np.load(raw,allow_pickle=False) as archive:
                F=archive[case+"_F"]
                fp=force_fingerprint(model["node_ids"],F.reshape(-1,3))
                require(label["actual_F"]==fp=={k:row[k] for k in fp},"L4_load")
                for channel in label["channels"]:
                    q=channel["name"]
                    x=archive[case+"_"+q]
                    if q!="N":
                        x=x[mask if q=="R" else ~mask]
                    require(np.array_equal(x,channel["values"]) and np.isfinite(x).all(),"response_mismatch")
            joined.append(dict(state=tag,case_id=case,role=row["role"],load_set_id=l3["load_set_id"],
                         F_sha256=fp["force_sha256"],path=row["response_path"],passed=True))
    require(len(joined)==625 and len(grouped)==298,"D_join_denominator")
    ctl.table(out/"serialized_checks.csv",joined)


def audit_native(out,failures):
    import numpy as np
    data=[]
    storage=[r for r in read("comparisons") if r["check"]=="native_storage_diagnostic"]
    require(len(storage)==9 and all(r["passed"]=="False" for r in storage),"native_diagnostic_denominator")
    for r in storage:
        entry={k:"" for k in ctl.FAILURE_COLUMNS}
        entry.update(task_id=TASK,model_or_state_id=r["state"],load_id="C06",expected="raw SMISC,1 rel <= 1e-12",
                     actual=f"rel={r['rel']},max_abs_N={r['max_abs']},member={r['worst_id']}",
                     quarantine_scope="native SMISC,1 storage superposition only",
                     root_cause="原生存储通道未达到双精度叠加限，见 native_precision.csv，原值未替换。",
                     regression_evidence=f"{TASK}/{RUN.name}/comparisons.csv#native_storage_diagnostic.{r['state']}")
        failures.append(entry)
    ctl.table(out/"native_superposition.csv",storage)
    for job in read("apdl_budget_ledger"):
        directory=RUN/"apdl_pairs"/job["job"]
        active=ctl.read_json(directory/"active_checks.json")
        require(active["warnings"]==active["errors"]==0 and active["build"]=="21.2" and
                active["release"]=="2021 R2" and job["exit_code"]=="0","log_facts")
        with np.load(directory/"responses.npz",allow_pickle=False) as raw:
            for k in sorted(n.removesuffix("_native_N") for n in raw.files if n.endswith("_native_N")):
                x=raw[k+"_N"]
                native=raw[k+"_native_N"]
                keep=np.abs(native)>1e-8
                equal=(x.astype("<f4")==native.astype("<f4"))
                data.append(dict(job=job["job"],case_id=k,components=x.size,above_1e_8_N=int(keep.sum()),
                         same_after_binary32=int((equal&keep).sum()),max_abs_difference_N=float(abs(x-native).max()),
                         rel=float(np.linalg.norm(x-native)/max(np.linalg.norm(native),1e-6))))
    require(len(data)==87,"native_count")
    ctl.table(out/"native_precision.csv",data)
    return sum(r["same_after_binary32"] for r in data),sum(r["above_1e_8_N"] for r in data)


def metrics(out):
    mod=[json.loads(r["metrics"]) for r in read("modal_checks")]
    metrics={k:max(m[k] for m in mod) for k in ("max_frequency_error","max_residual","max_orthogonality_error")}
    metrics.update({k:max(m[k]["relative"] for m in mod) for k in "KM"})
    pairs=read("damaged_pairs_manifest")
    by_role=[]
    for role in "TVBR":
        rows=[r for r in pairs if r["role"]==role]
        by_role.append(dict(role=role,n=len(rows),parents=len({r["parent_group"] for r in rows}),
                 strong_u=sum(r["u_strong"]=="True" for r in rows),strong_N=sum(r["N_strong"]=="True" for r in rows),
                 dual=sum(r["dual"]=="True" for r in rows),weak_both=sum(r["u_strong"]==r["N_strong"]=="False" for r in rows)))
    ctl.table(out/"strength_by_role.csv",by_role)
    jobs=read("apdl_budget_ledger")
    timings=read("timings")
    stats=[]
    for scale in ("S1","S2","S3","S4","S5"):
        j=min((j for j in jobs if j["mode"]=="H" and j["scale"]==scale),key=lambda j:j["seat_id"])
        t=next(t for t in timings if t["seat"]==j["seat_id"] and t["state"].endswith("_H"))
        stats.append(t|{"mapdl_"+k:j[k] for k in ("job","elapsed_s","license_wait_s","peak_bytes","disk_peak_bytes")})
    ctl.table(out/"scale_resources.csv",stats)
    # State times include assembly, checking and export. An overlapped anchor belongs to its own phase.
    costs=Counter()
    for row in timings:
        tag=row["state"]
        bucket=("healthy" if tag.endswith("_H") else "anchor" if tag in
                ("s00_M_1_2500","s00_A_1_2500","s00_G_1_2500") else "core" if tag.endswith("_2500") else "gradient")
        costs[bucket]+=float(row["elapsed_s"])
    gradient=read("gradient_manifest")
    require(len(gradient)==152 and all(r["passed"]=="True" for r in gradient),"gradients")
    costs["tangent"]=sum(float(r["tangent_wall_s"]) for r in gradient if r["rhs_count"]=="1")
    metrics.update(fine=max(float(r["error"]) for r in gradient if float(r["h"])==.0005),
                   coarse=max(float(r["error"]) for r in gradient if float(r["h"])==.001),
                   min_eta=min(float(r["eta"]) for r in read("ood_candidates") if r["passed"]=="True"),
                   min_raw=min(float(r["eta_raw"]) for r in read("ood_candidates") if r["passed"]=="True"))
    costs["regression"]=sum({r["tag"]:float(r["state_elapsed_s"]) for r in read("regression_manifest")}.values())
    costs["healthy_MAPDL"]=sum(float(j["elapsed_s"]) for j in jobs if j["mode"]=="H")
    costs["anchor_MAPDL"]=sum(float(j["elapsed_s"]) for j in jobs if j["mode"]!="H")
    metrics.update(costs=dict(costs),roles=by_role)
    ctl.dumped(out/"extra_metrics.json",metrics)
    return metrics


def report(scores,precision):
    c=scores["costs"]
    r=f"../../p2_2a/{RUN.name}"
    p=f"../{SUMMARY.name}"
    roles="\n".join(f"|{a['role']}|{a['parents']}|{a['n']}|{a['strong_u']}|{a['strong_N']}|{a['dual']}|{a['weak_both']}|" for a in scores["roles"])
    return f"""# P2.2-A　交付复核

[事实] 原运行 {RUN.name} 的技术检查通过。[主报告]({p}/pilot_summary.md) · [源证据索引]({p}/evidence_index.csv) · [主运行目录]({r}/) · [累计异常](failures.csv) · [分档耗用](scale_resources.csv)

本次只读核验已存结果，没有新增求解。补充材料随原运行一起使用。签发、审批、核图和运行原件保持原状。本次止于 D。

## 轴力输出的适用范围

[事实] [锁杆前清单]({r}/expected_before_anchor.json) 预先列明两种输出。MAPDL POST1 使用活动 E、A、端点和实解位移恢复的双精度轴力，跨端 87/87，同端 C06 叠加 9/9，最大相对差分别为 1.668×10⁻¹² 与 1.417×10⁻¹⁴。原生 LINK180 SMISC,1 与 Python 跨端 87/87 通过，最大相对差 3.202×10⁻⁸。原生值按同端 10⁻¹² 对照时 0/9 达标，最大相对差 3.633×10⁻⁸，最大绝对差 0.0859375 N。逐项列入 [9 项原生诊断](native_superposition.csv) 及失败表。未对原始数值作任何修正。

[事实] 对原生绝对值大于 10⁻⁸ N 的分量，分别将两种输出量化到 binary32 只用于诊断，[同值计数](native_precision.csv) 为 {precision[0]:,}/{precision[1]:,}。该比较不作为验收判据。

[推断] 原生通道的差异与有限输出精度相容。不得将双精度通道的通过结论用于声称原生文件达到 10⁻¹²。两条轴力路径均只对应理想轴杆模型。静力上的固定载等价不支持损伤机制识别。

## 分步结果

[事实] 秒数取自[状态计时]({r}/timings.csv)、[求解进程]({r}/apdl_budget_ledger.csv)及梯度、回归条目。状态时间含构图、组装、检查与 I/O。共用状态只计一次。分项为选定操作的耗时，未纳入的控制器开销归入总账。

|范围|实测通过数与分母|实测值或异常|用时 s|证据|
|---|---|---|---:|---|
|冻结与离线|108/108 杆，57/57 测试|首轮 56/57，覆盖第八位的错因优先级修复后复验，首轮 MAPDL 0 次|6.156 + 1.735|[用例]({r}/test_inventory.csv)|
|健康、组合与留出|36/36，864/864，36/36|最小 η {scores['min_eta']:.6g}，最小 ηraw {scores['min_raw']:.6g}|{c['healthy']:.3f}|[留出]({r}/ood_candidates.csv)|
|重建与落盘|625/625 直解，298/298 状态|独立重建最大相对差 1.191×10⁻¹⁴。逐列复读 u、N、R 与负载摘要，差异 0|含在各状态中|[逐键核对](serialized_checks.csv)|
|健康 MAPDL|9/9，243/243 通道|首案 27/27，9 个健康作业均无警告错误|{c['healthy_MAPDL']:.3f}|[跨端]({r}/apdl_channels.csv)|
|锚点与同杆控制|3/3，18/18 通道|首杆双强，M 的 C06 同核心共享。两端工况差 4/4|{c['anchor']:.3f} + {c['anchor_MAPDL']:.3f}|[状态差]({r}/state_differences.csv)|
|实证矩阵与模态|4/4 段|K、M 最大相对差 {scores['K']:.4g}、{scores['M']:.4g}。最大频差 {scores['max_frequency_error']:.4g}、残差 {scores['max_residual']:.4g}、正交误差 {scores['max_orthogonality_error']:.4g}|同进程，计入前两类作业|[模态]({r}/modal_checks.csv)|
|核心配对|108/108|34/108 双强，其余 74 组原样保留|{c['core']:.3f}，共享杆另计|[配对]({r}/damaged_pairs_manifest.csv)|
|梯度|19/19 方向，38/38 切线，152/152 差分|粗步最大 {scores['coarse']:.6g}，细步最大 {scores['fine']:.6g}|扰动 {c['gradient']:.3f}，切线 {c['tangent']:.3f}|[梯度]({r}/gradient_manifest.csv)|
|回归|6/6 状态，36/36 项|60 个额外直解，最大误差 4.871×10⁻¹⁴|{c['regression']:.3f}|[回归]({r}/regression_manifest.csv)|

### 固定载模量折减配对

[事实] 严格按工单双通道底限划分。信号不够强的通道依然保留。共 36 个独立父组，每组 3 对。

|用途|父组|配对|位移强|轴力强|双强|双弱|
|---|---:|---:|---:|---:|---:|---:|
{roles}

[待确认] 交 PI 复核，未启动训练、盲测或后续阶段。
"""


def verify(out,active=None):
    m=ctl.read_json(out/"manifest.json")
    require(m["summary_id"]==out.name and out.parent==ctl.RUNS/"summary" and
            m["version"]==VERSION and m["kind"]=="read_only_delivery_audit" and m["task"]==TASK and
            m["source_summary"]==SUMMARY.name and m["source_index_sha256"]==HASH and
            m["authorize_next_task"] is False and m["technical_status"]=="通过" and
            m["run_id"]==RUN.name and m["index_sha256"]==digest(out/"evidence_index.csv"),"handoff_index")
    idx=read_table(out/"evidence_index.csv")
    require(len(idx)==m["rows"]==len({r["path"] for r in idx})==len({r["evidence_id"] for r in idx})
            and all((ctl.ROOT/r["path"]).resolve().is_relative_to(ctl.RUNS) and
                    digest(ctl.ROOT/r["path"])==r["sha256"] for r in idx),"handoff_hash")
    require(len(read_table(out/"serialized_checks.csv"))==625 and len(read_table(out/"native_superposition.csv"))==9
            and len(read_table(out/"scale_resources.csv"))==5,"handoff_counts")
    base(active)
    if active is None:
        book=BudgetGuard(ctl.RUNS)
        book.open()
    else:
        book=active[0]
    require(sum(r["kind"]=="settle" and r.get("run")==out.name for r in book.events)==1,"handoff_charge")
    return dict(run_id=RUN.name,summary_id=out.name,technical_status=m["technical_status"],main=625,
                native_diagnostic_failures=9,files=len(idx),authorize_next_task=False)


def create(sid):
    from .plan import ref
    out=ctl.RUNS/"summary"/ctl.new_id(sid)
    ctl.check_path(out)
    require(not out.exists(),"no_overwrite")
    with BudgetGuard(ctl.RUNS) as book:
        book.open()
        require(book.spent()["cpu_s"]+180+1800<LIMITS["cpu_s"],"handoff_reserve")
        book.reserve(sid,{"cpu_s":180},24*1024**2)
        t=book.start(sid)
        out.mkdir(parents=True,exist_ok=False)
        try:
            base((book,sid))
            book.add("heartbeat",run=sid,stage="D_summary_verified",cpu_s=time.monotonic()-t)
            failures=read_table(SUMMARY/"failures.csv")
            for row in failures:
                if row["task_id"]==TASK:
                    row["root_cause"]="反序读取第八位发生占位冲突，先检查内容导致错误分类。已先检查全部位置唯一性，再逐条对账。"
            previous=ctl.RUNS/"summary/20261215T012102_df185569/raw_exception.log"
            failures.append(dict(zip(ctl.FAILURE_COLUMNS,[TASK,"HANDOFF","","source budgets settled",
               "budget_unsettled","supplement only","汇总内部重复打开预算账本，把自身有效的预占识别为未结算。改为持锁核对本次唯一预占与上游结算。",
               sid,previous.relative_to(ctl.RUNS).as_posix(),""])))
            join_files(out)
            book.add("heartbeat",run=sid,stage="625_bindings",cpu_s=time.monotonic()-t)
            counts=audit_native(out,failures)
            scores=metrics(out)
            ctl.table(out/"failures.csv",failures,ctl.FAILURE_COLUMNS)
            ctl.write(out/"pilot_summary.md",report(scores,counts))
            for name in ("apdl_budget_ledger.csv","reproduce_pilot_compute.ps1"):
                ctl.write(out/name,(SUMMARY/name).read_bytes())
            ctl.write(out/"budget.md",(SUMMARY/"budget.md").read_text(encoding="utf-8-sig")+
                      f"\n[事实] 上列为原运行。新增汇总 {sid} 只做证据核对，不重复求解。至其入口全工单 CPU {book.spent()['cpu_s']:.3f} s。汇总自身在 ../../_budget/events 另计，附加检查至此耗时 {time.monotonic()-t:.3f} s。\n")
            ctl.write(out/"reproduce_pilot_verify.ps1",ctl.retrieval_script(out).replace("Phase_2.src.pilot verify --folder",
                      "Phase_2.src.p2_apdl.handoff"))
            ctl.write(out/"handoff_snapshot.py",Path(__file__).read_bytes())
            entries=[ref(p) for p in sorted(out.iterdir())]+[ref(SUMMARY/name) for name in
                ("manifest.json","evidence_index.csv","pilot_summary.md","failures.csv")]+[ref(RUN/"gate.json"),ref(previous)]
            ctl.table(out/"evidence_index.csv",[dict(evidence_id=f"D-AUD-{i:03d}",**row) for i,row in enumerate(entries,1)])
            ctl.dumped(out/"manifest.json",dict(task=TASK,kind="read_only_delivery_audit",version=VERSION,summary_id=sid,
                run_id=RUN.name,source_summary=SUMMARY.name,source_index_sha256=HASH,rows=len(entries),
                index_sha256=digest(out/"evidence_index.csv"),technical_status="通过",authorize_next_task=False,
                counts=dict(archived=625,native_diagnostic_failures=9),at=ctl.now()))
            print("D-HANDOFF",sid,counts,flush=True)
        except BaseException:
            ctl.write(out/"raw_exception.log",traceback.format_exc())
            raise
        finally:
            book.settle(sid,cpu_s=time.monotonic()-t)


if __name__=="__main__":
    verify((ctl.ROOT/sys.argv[1]).resolve())
