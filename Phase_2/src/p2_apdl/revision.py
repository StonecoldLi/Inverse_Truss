"""Pinned D-only evidence repair, with separate CPU ledger segments. No solver entry."""
import json
from pathlib import Path
import sys
import time
import traceback
from collections import Counter
from statistics import median

from .. import pilot as ctl
from ..p2_geometry.pilot_revision import _thread_state
from ..p2_schema.acceptance import parse_junit
from ..p2_schema.gate_guard import (SPEC_DIGEST,VERSION,MECHANICS_TASK as TASK,APPROVAL,
                                   archive_bindings,authorization,GateError,LIMITS)
from ..p2_schema.budget_guard import BudgetGuard,logical_bytes
from . import handoff,plan,run_p2_2a,runner
from .handoff import RUN, SUMMARY, digest
from .plan import dump,ref,require,read_table

H=ctl.RUNS/"summary/20261215T012122_8655c6e0"
HPIN="85D30FA62CEEFA42602E5E59A7B6853AB76F73EAB9C9E982448FE4C9D3E47FB4"
REVIEWS=ctl.ROOT/"Phase_2/reviews/P2.2A"
PINS={RUN/"gate.json":handoff.GATE, SUMMARY/"evidence_index.csv":handoff.HASH,H/"evidence_index.csv":HPIN,
      H/"manifest.json":"B412060B83313F19801A43A24F8EB95772B9529CA34C37BFD2663010D897FC2B",
      SUMMARY/"manifest.json":"EB032CBF9DF6FB4E81E495C96E8630B81DB72649EEDE621EB4C21AC32E8E71E9",
      REVIEWS/f"lead_result_{H.name}.md":"BFEF2619355DA8DECF500FC7C335C82BDCABC4182FF94A298B670E22D8B30D98",
      REVIEWS/f"astra_result_{H.name}.md":"3FE894277C7C2E826C095989A5D90A636F63713CD14A0A86ACCC430CBDDFF306"}
KIND="d_evidence_revision"
SCOPE="frozen-D-evidence-only"
REQUIRED={"preflight","offline","anchor","tables","contracts","modal","diagnostics"}


def pinned():
    for path, expected in (PINS|plan.PINS).items():
        require(digest(path)==expected,"changed_source "+str(path))
    return [ref(p) for p in PINS|plan.PINS]


def scope(args):
    require(args.command=="review-d" and args.scope==SCOPE and args.parent==RUN.name and
            args.review_of==H.name and args.review_index_sha256==HPIN,"D_revision_scope")
    a=archive_bindings(ctl.ROOT,args.approval,TASK)
    try:
        a=authorization(ctl.ROOT,args.approval,None,TASK)
    except GateError as exc:
        old=ctl.read_json(RUN/"authority.json")
        require(all(v==old[k] for k,v in a.items()),"D_archive_changed")
        a.update(archive_passed=False,archive_findings=[str(exc)])
    return a|dict(scope=SCOPE,parent=RUN.name,review_of=H.name,review_index_sha256=HPIN,
         origin="User requested evaluation and implementation of the two P2.2A reviews. Offline evidence only.",
         mode="offline_review_only",authorize_compute=False,authorize_seal=False,authorize_next_task=False)


def observed(root):
    require(root.parent==ctl.RUNS/TASK and root.name!=RUN.name,"review_boundary")
    return {p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p!=root/"gate.json"}


def check_retry(name,book):
    prior=ctl.RUNS/TASK/ctl.new_id(name)
    gate=ctl.read_json(prior/"gate.json")
    require(gate["kind"]==KIND and gate["technical_status"]=="返工" and gate["run_id"]==prior.name
            and gate["parent"]==RUN.name and gate["sealed_sha256"]==observed(prior)
            and sum(e["kind"]=="settle" and e["run"]==name for e in book.events)==1,"retry_binding")
    return prior


def diagnose(out):
    import numpy as np
    from .records import read_record
    plan_data=ctl.read_json(RUN/"input_plan.json")
    seats={s["seat_id"]:s for s in plan_data["seats"]}
    pairs=handoff.read("damaged_pairs_manifest")
    groups=[]
    for category in ("role","scale","family","member_role"):
        by={}
        for r in pairs:
            label=r[category] if category in r else seats[r["seat_id"]][category]
            by.setdefault(label,[]).append(r)
        for name,rows in sorted(by.items()):
            zero=set(r["parent_group"] for r in rows if r["dual"]=="True")
            parents={r["parent_group"] for r in rows}
            dual=sum(r["dual"]=="True" for r in rows)
            row=dict(by=category,group=name,n=len(rows),parents=len(parents),dual=dual,
                     weak_both=sum(r["u_strong"]==r["N_strong"]=="False" for r in rows),
                     parents_without_dual=len(parents-zero),joint_denominator=dual or "not_evaluable")
            for q in ("u","N"):
                ratios=[float(r[q+"_delta"])/float(r[q+"_tau"]) for r in rows]
                n=sum(x>1 for x in ratios)
                row.update({q+"_strong":n,q+"_denominator":n or "not_evaluable",q+"_min":min(ratios),
                            q+"_median":median(ratios),q+"_max":max(ratios)})
            groups.append(row)
    ctl.table(out/"pair_strength.csv",groups)
    gradients=handoff.read("gradient_manifest")
    signals=[]
    for j in range(19):
        rows=[r for r in gradients if int(r["direction"])==j]
        first=rows[0]
        s={k:first[k] for k in ("direction","seat_id","mode","member_id","member_role")}
        s["family"]=seats[s["seat_id"]]["family"]
        for q in ("u","N"):
            chosen=[r for r in rows if r["channel"]==q]
            ratio,={float(r["delta_at_010"])/float(r["tau"]) for r in chosen}
            s[q+"_ratio"]=ratio
            s[q+"_strong"]=ratio>1
            for point in (0.,.1):
                norm,={float(r["tangent_norm"]) for r in chosen if float(r["point"])==point}
                s[q+"_evaluable_"+str(point)]=norm>1e-12*float(chosen[0]["tau"])/.1
        s["dual"]=s["N_strong"] and s["u_strong"]
        signals.append(s)
    ctl.table(out/"gradient_strength.csv",signals)
    diag=[]
    for i in range(36):
        p=RUN/"states"/f"s{i:02d}_H"
        d=ctl.read_json(p/"deflection.json")
        require(d["case"]=="C02" and d["exceeds_reference"]==(d["max_abs_z_m"]>d["B_m"]/250)
                and d["scope"]=="synthetic_diagnostic_only","deflection_record")
        members=read_table(p/"members.csv")
        v=read_record(p/"l3.json.gz")
        a=np.column_stack([np.ravel(b["actual_force_N"]) for b in v["bases"]])
        e=np.linalg.norm(a[:,7]-1.2*a[:,1])/np.linalg.norm(a[:,7])
        f=a@np.array([r["coefficients"] for r in v["combos"]]).T
        f=f/np.linalg.norm(f,axis=0)
        gap=min(min(np.linalg.norm(f[:,j]-f[:,k]),np.linalg.norm(f[:,j]+f[:,k]))
                for j in range(24) for k in range(j))
        require(np.isfinite([e,gap]).all(),"force_diagnostic")
        diag.append(dict(tag=p.name,**d,members=len(members),slenderness=max(float(r["slenderness"]) for r in members),
                     relative_S_full_vs_1p2_Lr=float(e),minimum_normalized_combo_gap=float(gap),
                     full_rank=v["rank_full"],free_rank=v["rank_free"]))
    ctl.table(out/"synthetic_limits.csv",diag)
    V=[r for r in signals if r["mode"]=="M"]
    G,=[s for s in signals if s["mode"]=="G"]
    require(len(V)==18 and len(pairs)==108 and sum(r["members"] for r in diag)==57600,"diagnostic_size")
    return dict(passed=True,checks=36,over=[r["tag"] for r in diag if r["exceeds_reference"]],
                worst=max(diag,key=lambda r:r["max_abs_z_m"]),max_slenderness=max(r["slenderness"] for r in diag),
                max_collinear=max(r["relative_S_full_vs_1p2_Lr"] for r in diag),
                min_gap=min(r["minimum_normalized_combo_gap"] for r in diag),
                V_dual=sum(r["dual"] for r in V),V_u=sum(r["u_strong"] for r in V),V_N=sum(r["N_strong"] for r in V),
                V_weak=sum(not (r["N_strong"] or r["u_strong"]) for r in V),G=G,
                groups=groups,valid=sum(v for r in signals for k,v in r.items() if "_evaluable_" in k))


def saved(run,counts):
    """Replay only saved checks and denominators. No numerical workflow in verify."""
    require(set(counts["seconds"])==REQUIRED,"review_step_coverage")
    records=parse_junit(run/"pytest.xml",ctl.read_json(run/"registered_tests.json"))
    require(len(records)==counts["tests_pass"]==counts["tests_expected"] and
            all(r["status"]=="passed" for r in records),"tests")
    wanted={tuple(k) for k in ctl.read_json(RUN/"expected_locked.json")["main"]}
    keys=read_table(run/"contracts/serialized.csv")
    require(len(keys)==len(wanted)==625 and {tuple(json.loads(r["key"])) for r in keys}==wanted and
            all(r["channels"]=="3" and r["passed"]=="True" and float(r["max_abs"])==0 for r in keys),"stored_keys")
    require(Counter(r["scope"] for r in keys)=={"in_dist":589,"holdout":36},"split")
    modes=read_table(run/"modal/modal_modes.csv")
    fields="geometry_id mech_config_id state_id case_type mass_model solver_id mode_index".split()
    require(len(modes)==len({tuple(r[k] for k in fields) for r in modes})==72 and
            Counter(r["role"] for r in modes)=={"primary":64,"gap_witness":8} and
            all(r["passed"]=="True" and 0<=float(r["residual"])<=1e-6 and
                0<=float(r["relative_frequency"])<=1e-5 and 0<=float(r["orthogonality"])<=1e-8
                for r in modes),"stored_modes")
    for folder,file,n in (("contracts","contract_controls",counts["contracts"]["controls"]),
            ("modal","modal_controls",counts["modal"]["controls"]),("tables","table_controls",len(counts["tables"]["controls"])),
            ("anchor","anchor_load_controls",10),("contracts","identities",298),("anchor","analytic_loads",4470),
            ("contracts","holdout",36),("contracts","scopes",5),("tables","gradient_sources",171)):
        values=read_table(run/folder/(file+".csv"))
        require(len(values)==n>0 and all(r["passed"]=="True" for r in values),"stored_"+file)
        if "controls" in file:
            require(len({r.get("case_id",r.get("test")) for r in values})==n and
                    all(r["actual"].startswith(r["expected"]) for r in values),"rejection_reason")
    covered=read_table(run/"tables/table_coverage.csv")
    require(len(covered)==len(counts["tables"]["tables"])==13 and
            all(int(r["expected"])==int(r["passed"])==counts["tables"]["tables"][r["table"]] and
            r["duplicate"]==r["missing"]==r["unexpected"]=="0" for r in covered),"key_sets")
    require(len(read_table(run/"diagnostics/gradient_strength.csv"))==19 and
            len(read_table(run/"diagnostics/synthetic_limits.csv"))==36,"diagnostic_inputs")
    require(not (run/"contracts/in_dist/ood_eval").exists(),"heldout_data_in_distribution")
    for item in read_table(run/"contracts/scopes.csv"):
        require(digest(run/"contracts/in_dist"/item["path"]).lower()==item["allowed_sha256"],"capability_digest")


def verify(folder):
    folder=Path(folder).resolve()
    m=ctl.read_json(folder/"manifest.json")
    run=ctl.RUNS/TASK/ctl.new_id(m["run_id"])
    out=ctl.RUNS/"summary"/ctl.new_id(m["summary_id"])
    require(folder in (run,out),"revision_path")
    g=ctl.read_json(run/"gate.json")
    rm=ctl.read_json(run/"manifest.json")
    sm=ctl.read_json(out/"manifest.json")
    for item in (g,rm,sm):
        require(item["version"]==VERSION and item["task"]==TASK and item["kind"]==KIND and
                item["technical_status"]==g["technical_status"] and item["authorize_next_task"] is False and
                item["run_id"]==run.name and item["summary_id"]==out.name and item["parent"]==RUN.name
                and item["work_order_sha256"]==SPEC_DIGEST and item["source_index_sha256"]==HPIN,"revision_ids")
    require(observed(run)==g["sealed_sha256"] and ref(run/"gate.json")==sm["gate"] and
            digest(out/"evidence_index.csv")==sm["index_sha256"],"revision_hash")
    idx=read_table(out/"evidence_index.csv")
    expected={ref(p)["path"] for d in (run,out) for p in d.rglob("*") if p.is_file() and
              p not in (out/"manifest.json",out/"evidence_index.csv")}|{r["path"] for r in rm["inputs"]}
    require(len(idx)==len(expected)==sm["rows"] and {r["path"] for r in idx}==expected and
            len({r["evidence_id"] for r in idx})==len(idx),"revision_coverage")
    for r in idx:
        f=ctl.ROOT/r["path"]
        require(f.resolve().is_relative_to(ctl.ROOT) and r["sha256"]==digest(f) and
                f.stat().st_size==int(r["bytes"]),"revision_file "+r["path"])
    require(rm["counts"]==sm["counts"]==ctl.read_json(run/"measurements.json") and
            rm["authority"]["scope"]==SCOPE and not rm["authority"]["authorize_compute"],"revision_metadata")
    pinned()
    handoff.verify(H)
    book=BudgetGuard(ctl.RUNS)
    book.open()
    require(all(v<=LIMITS[k] for k,v in book.spent().items()) and logical_bytes(ctl.RUNS)<=LIMITS["disk_bytes"],
            "review_budget")
    for name in (run.name,out.name):
        require(sum(e["kind"]=="settle" and e["run"]==name for e in book.events)==1,"settlement_"+name)
    c=rm["counts"]
    if g["technical_status"]=="通过":
        saved(run,c)
        require(len(read_table(out/"scale_resources.csv"))==5 and
                len(read_table(out/"apdl_budget_ledger.csv"))==12 and
                len(read_table(out/"failures.csv"))==c["failure_rows"],"delivery_counts")
    else:
        require(g["technical_status"]=="返工" and (run/"raw_exception.log").is_file(),"failed_attempt")
    return dict(run_id=run.name,summary_id=out.name,technical_status=g["technical_status"],files=len(idx),
                tests=c.get("tests_pass",0),labels=c.get("contracts",{}).get("checks",0),
                modes=c.get("modal",{}).get("checks",0),authorize_next_task=False)


def compute_script():
    return ctl.retrieval_script(H,compute=True).replace("'run', '--task', 'p2_0'",
        f"'review-d', '--scope', '{SCOPE}', '--parent', '{RUN.name}', '--review-of', '{H.name}', '--review-index-sha256', '{HPIN}'")


def close(run,out,base,c,authority,inputs,book,t0):
    spent=book.snapshot()
    book.reserve(out.name,{"cpu_s":150},32*runner.MIB)
    clock=book.start(out.name)
    try:
        out.mkdir(exist_ok=False)
        for name in ("apdl_budget_ledger.csv","scale_resources.csv","native_superposition.csv","native_precision.csv"):
            ctl.write(out/name,(H/name).read_bytes())
        ctl.write(out/"failures.csv",(run/"failures.csv").read_bytes())
        ctl.write(out/"pilot_summary.md",(run/"report.md").read_text(encoding="utf8").replace(
                "../"+run.name+"/",f"../../{TASK}/{run.name}/").replace(
                f"../../summary/{out.name}/","./"))
        ctl.write(out/"reproduce_pilot_verify.ps1",ctl.retrieval_script(out))
        ctl.write(out/"reproduce_pilot_compute.ps1",compute_script())
        dump(out/"budget_at_entry.json",spent)
        ledger=read_table(out/"apdl_budget_ledger.csv")
        license_s=sum(float(r["license_wait_s"]) for r in ledger)
        billed=spent["spent"]
        ctl.write(out/"budget.md",f"""# P2.2-A 离线复核预算

[事实] 本次修订 {run.name} 各段 CPU 合计 {c['cpu_s']:.3f} s。汇总前累计 CPU {billed['cpu_s']:.3f}/14400 s，GPU {billed['gpu_s']}/7200 s。目录逻辑字节历史峰值 {spent['disk_peak_bytes']:,}/4,294,967,296 B。含既往失败。汇总 {out.name} 按[事件账本](../../_budget/events/)另行结算，最新累计值以[账本](../../_budget/budget_ledger.json)为准。

[事实] [历史进程表](apdl_budget_ledger.csv)共 {len(ledger)} 个进程，9 个健康母图加首图同杆三态，87 个静力步，12 个静力段和同进程 4 个模态段，重试 0。已用 {billed['mapdl_starts']}/15 次和 {billed['mapdl_s']:.3f}/2700 s，含许可 {license_s:.1f} s。修订新增 MAPDL、MST、GPU 均为 0。原环境文件创建于启动前，实际启动以事件与作业账为准。原批共 36 个独立父组、298 态，625 主直解、中性重建 625、额外回归 60、切线 38，未重复计入本轮。

[事实] [五档表](scale_resources.csv)保留原采集口径。健康态 Python 计 13 个右端和 2 次分解，含支承探针、8 基、组合直解和独立留出。耗时包括检查、导出及 I/O。peak_bytes 为 Python 进程截至该时的历史工作集峰值。表中 MAPDL 的进程峰值、临时盘、许可等待分别列示。两端工作量不同，不能换算纯求解加速比。
""")
        paths={i["path"]:i for i in inputs}
        for directory in (run,out):
            for p in sorted(directory.rglob("*")):
                if p.is_file():
                    r=ref(p)
                    paths[r["path"]]=r
        idx=[dict(evidence_id=f"DR-{i:05d}",**v,metric_key=Path(k).stem,
               status=base["technical_status"],reviewed_date="2026-12-15" if "/reviews/P2.2A/" in k else "")
             for i,(k,v) in enumerate(sorted(paths.items()),1)]
        ctl.table(out/"evidence_index.csv",idx)
        dump(out/"manifest.json",base|dict(gate=ref(run/"gate.json"),authority=authority,counts=c,rows=len(idx),
            start=t0,end=ctl.now(),index_sha256=digest(out/"evidence_index.csv"),source_summary=H.name,
            delivery_pointer=out.name,archive_approval_passed=authority["archive_passed"]))
    finally:
        book.settle(out.name,cpu_s=time.monotonic()-clock)


def report(run,out,c,status):
    p=f"../{run.name}"
    s=f"../../summary/{out.name}"
    text=f"""# P2.2-A　双审意见复核与修订

[事实] **本轮技术检查{status}**，范围限于 D 的存量证据。本次交付索引为 [{out.name}]({s}/evidence_index.csv)，[预算]({s}/budget.md)与[累计异常]({s}/failures.csv)随包提交。[原运行](../../p2_2a/{RUN.name}/report.md)、[原主汇总](../../summary/{SUMMARY.name}/pilot_summary.md)、[原补充汇总](../../summary/{H.name}/pilot_summary.md)指向同一次实算，分母只计一次。两份[评审](../../../../reviews/P2.2A/)均针对补充汇总，不代表已对本轮签字。

"""
    if status!="通过":
        return text+f"""[事实] 停于 {c.get('step')}，{c.get('exception')}。已完成的分段和耗时见[测量值]({p}/measurements.json)，错误见[日志]({p}/raw_exception.log)。未完成项不计通过。本次无新增实算或训练。"""
    t,a,k,m,d=c["tables"],c["anchor"],c["contracts"],c["modal"],c["diagnostics"]
    sec=c["seconds"]
    x=t["maxima"]
    L=a["loads"]["maxima"]
    roles="\n".join(f"|{v['group']}|{v['parents']}|{v['n']}|{v['u_strong']}|{v['N_strong']}|{v['dual']}|{v['weak_both']}|{v['parents_without_dual']}|"
                      for v in d["groups"] if v["by"]=="role")
    scale=" → ".join(f"{r['u_median']:.4g}" for r in d["groups"] if r["by"]=="scale")
    return text+f"""## 修订与复验

[事实] 36 个独立父组，原始杆号、用途、质量模型、组合、强弱底限、求解结果和全部样本不变。只用已存数值与离线夹具，未重启生产求解或重抽样。表内时间为本次复核墙钟秒，原实算各分段另见[原报告](../../summary/{H.name}/pilot_summary.md)。

|复核子步|通过数与分母|实际差异、异常或判定|秒|证据|
|---|---|---|---:|---|
|来源与入口|原运行、主汇总、补充汇总 3/3|原 gate 3,517 件及两索引复核一致，另存历史缺件|{sec['preflight']:.3f}|[绑定]({p}/dependencies.json)|
|离线用例|{c['tests_pass']}/{c['tests_expected']}|旧 57 项加生产选择器变异和独立面载夹具|{sec['offline']:.3f}|[测试清单]({p}/test_inventory.csv)|
|锚点与独立荷载|10/10 控例，4,470/4,470 分项|同一选择路径实测 625/626 两分支、等号跳过、无双强停机。节点力、合力、矩最大相对差 {L['nodal_rel']:.4g}、{L['resultant_rel']:.4g}、{L['moment_rel']:.4g}|{sec['anchor']:.3f}|[控例]({p}/anchor/anchor_load_controls.csv) · [逐项]({p}/anchor/analytic_loads.csv)|
|双向对账与来源|13/13 表，{len(t['controls'])}/{len(t['controls'])} 反例|625/625 直解，864/864 组合，261/261 跨端通道，最大物理误差 {x['equilibrium']:.5g}，跨端最大 {x['cross']:.5g}|{sec['tables']:.3f}|[键集]({p}/tables/table_coverage.csv) · [反例]({p}/tables/table_controls.csv)|
|梯度与回归|19/19 方向，38/38 切线，152/152 差分，36/36 回归|粗细最大 {x['coarse']:.6g}、{x['fine']:.6g}，回归最大 {x['regression']:.6g}，60 个原附加直解。171 处引用共 159 个源键|并入表核验|[梯度来源]({p}/tables/gradient_sources.csv)|
|身份与隔离|298/298 态，625/625 键，1,875/1,875 通道，{k['controls']}/{k['controls']} 反例|逐值、单位、原序、支承分量与实载双摘要一致，数组绝对差 0|{sec['contracts']:.3f}|[逐键]({p}/contracts/serialized.csv) · [负控]({p}/contracts/contract_controls.csv)|
|模态与全质量|4/4 段，{m['primary']}/64 主根，{m['witnesses']}/8 间隙见证根，{m['controls']}/{m['controls']} 控例|最大相对频差 {m['max_frequency_error']:.4g}、残差 {m['max_residual']:.4g}、原始正交误差 {m['max_raw_orthogonality']:.4g}、平移质量相对差 {m['max_translation_error']:.4g}|{sec['modal']:.3f}|[逐根]({p}/modal/modal_modes.csv) · [簇]({p}/modal/modal_clusters.csv) · [矩阵]({p}/modal/modal_segments.csv) · [控例]({p}/modal/modal_controls.csv)|
|信号与合成参考|108/108 对，19/19 方向，36/36 席|保留所有弱杆和超参考样板|{sec['diagnostics']:.3f}|[配对]({p}/diagnostics/pair_strength.csv) · [方向]({p}/diagnostics/gradient_strength.csv) · [参考]({p}/diagnostics/synthetic_limits.csv)|

[事实] 锚点仍为 00 席 1 号杆，M/C06 与原预抽上弦重合一次。原首案跨端 27/27 通道。模态分别绑定 H/M/A/G、求解端、质量模型、阶次和独立簇号。MAPDL 由原始自由行核归一前 Gram，Python 由存档的归一后向量与归一前质量对角回放。实批无第八阶跨界簇，截簇检查另用夹具。

## 对两份评审的判断

[事实] **采纳** Astra A1–A3、B1–B3 和主审 1、2。组表前后均核实际键集和内容。原健康态孤立身份失败 {k['old_healthy_identity_failures']}/36，分离后 [36 份留出]({p}/contracts/holdout.csv)单列，分布内 {k['in_dist']} 个键以新[身份表]({p}/contracts/identities.csv)重读。独立目录不含留出文件，五份[白名单]({p}/contracts/scopes.csv)覆盖 T/V/B/R 的 48/24/24/48 个 C06 状态和单图 2 态重用。输入与目标物理分文件，按用途、身份和摘要读取，不把全部分布内真值交给训练。白名单是 D 侧供核验的数据接口，未启动后级数据管线。

[事实] 曲面吸力绑定有序三角形逐面法向和文件哈希，固定向上向量只说明全局参考。{k['nominal_hash_differences']}/298 个 C06 名义组合与实载摘要不同，按基列重组与实际分项累加最大绝对差 {k['max_load_diff_N']:.6g} N。[实载核验]({p}/contracts/c06_force.csv)只认 actual_F 与节点顺序双摘要。交换节点且保持合力的反例已拒收。

[事实] **修正主审的三处数字口径**。留出最小 η 为 {k['min_eta']:.6g}，ηraw 最小 {k['min_raw']:.6g} 在 {k['min_raw_tag']}，00 席的 {k['raw_00']:.6g} 仅为单席值。19×2 点×2 通道×2 步为 152 个差分估计，304 是 152 个非零扰动的两通道输出。许可耗时按作业日志合计 65.2 s，重试 0 次。

[事实] 原 MAPDL 双精度 POST1 轴力跨端 87/87，同端叠加 9/9，最大相对差分别为 1.668×10⁻¹²、1.417×10⁻¹⁴。原生 SMISC,1 跨端 87/87，最大 3.202×10⁻⁸。[原生同端]({s}/native_superposition.csv)按 10⁻¹² 为 0/9，最大 3.633×10⁻⁸ 和 0.0859375 N。九项继续单列，不改判。原 report 的预算链接和启动前环境标志用本包预算及进程表澄清，旧文件未更动。

## 强弱信号与结论边界

|用途|父组|原配对|位移强|轴力强|双强|双弱|无双强父组|
|---|---:|---:|---:|---:|---:|---:|---:|
{roles}

[事实] 108 对中 34 对双强。R 的位移强与联合胜率分母均为 0，应记 not_evaluable，保留 19 对轴力强及全部有单位绝对误差。S1 至 S5 的位移比中位数为 {scale}，未呈严格单调。d=0.10 的 V/M 位移强 {d['V_u']}/18、轴力强 {d['V_N']}/18、双强 {d['V_dual']}/18、双弱 {d['V_weak']}/18。G 锚点两比为 {d['G']['u_ratio']:.5g}、{d['G']['N_ratio']:.5g}。按切线范数可评 {d['valid']}/76 个通道点，增量强弱按 d=0.10 独立标记。

[事实] 57,600 根杆最大长细比 {d['max_slenderness']:.4f}。C02 超短跨 B/250 的 {len(d['over'])} 席为 {', '.join(d['over'])}，最大 {d['worst']['max_abs_z_m']:.4f} m。全雪与 1.2Lr 的相对差上界 {d['max_collinear']:.4g}，24 组合两两归一化正反向最小距离 {d['min_gap']:.5g}。仅为合成参考。

[推断] 支持本批线弹性正演、标签及切线的 L3 核验。单杆信号受杆位、几何及工况共同影响，本次无法分离规模效应，不能由全局范数推出普遍物理定律、工程安全、损伤机制可辨识性或测点需求。

[建议] 接受主审 3 的分母预警，保持零分母不可评和弱通道绝对误差。若将来获准开展后级任务，按独立白名单与冻结分母处理，分开评价导数方向和增量信号。

[待确认] Astra A4 与主审 4 归入审批档案。旧 D 单次执行说明不再作为新实算入口。签发存档仍缺原主审预审件，正式批准字段不能从历史简记复验。本次以用户明确要求完成已有材料的离线修订，未补签、未变更历史门禁、未授权下一步。工单第 90 行规定 D 正常完成时自动技术封存，本次不增加代签入口。止于 P2.2-A。
"""


def execute(args,environment):
    from . import anchor_audit,contracts,modal_audit,table_audit
    run=ctl.RUNS/TASK/ctl.new_id(args.id)
    out=ctl.RUNS/"summary"/ctl.new_id(args.summary_id)
    for p in (run,out,ctl.RUNS/"_budget"):
        ctl.check_path(p)
    authority=scope(args)
    require(not run.exists() and not out.exists() and run.name!=out.name,"no_overwrite")
    initial=pinned()
    with BudgetGuard(ctl.RUNS) as book:
        book.open()
        book.ensure_disk(720*runner.MIB)
        require(book.spent()["cpu_s"]+2400+1800<=LIMITS["cpu_s"],"review_reserve")
        prior=check_retry(args.retry_from,book) if args.retry_from else H
        require(not run.exists() and not out.exists(),"output_conflict")
        failures=read_table(prior/"failures.csv")
        src=run_p2_2a.source()
        meter=runner.Meter(run,book,[])
        t0=ctl.now()
        inputs=initial+[ref(RUN/f) for f in ("manifest.json","authority.json","random_streams.json",
                "expected_locked.json","expected_before_anchor.json","dependencies.json")]+[
                ref(H/f) for f in ("pilot_summary.md","failures.csv","scale_resources.csv","apdl_budget_ledger.csv")]+[
                authority["work_order"],authority["approval"]]+[v for v in authority["reviews"] if v["present"]]
        if prior!=H:
            inputs.extend(ref(prior/f) for f in ("gate.json","raw_exception.log","failures.csv","manifest.json"))
        c=dict(seconds={},step="preflight",history=len(failures),mapdl_starts=0,gpu_s=0)
        base=dict(kind=KIND,version=VERSION,task=TASK,run_id=run.name,summary_id=out.name,parent=RUN.name,
                  work_order_sha256=SPEC_DIGEST,source_index_sha256=HPIN,retry_from=args.retry_from,
                  authorize_next_task=False,technical_status="返工")
        def step(name,fn,seconds=300,mb=64):
            c["step"]=name
            meter.begin("D_review_"+name,seconds,mb)
            try:
                value=fn()
                meter.tick("checked_"+name)
                c[name]=value
                c["seconds"][name]=time.monotonic()-meter.started
                dump(run/"steps"/(name+".json"),dict(value=value,seconds=c["seconds"][name]))
                print("OK",name,round(c["seconds"][name],3),flush=True)
            finally:
                meter.end()

        def preflight():
            run.mkdir(exist_ok=False)
            dump(run/"authority.json",authority)
            runtime=_thread_state()
            require(runtime["threads"]==1,"runtime_threads")
            dump(run/"environment.json",ctl.environment_details(environment)|dict(numpy_openblas=runtime,
                            mapdl_starts=0,archived_mapdl_starts=12))
            for entry in src:
                rel=entry["path"]
                ctl.write(run/"snapshot"/rel,(ctl.ROOT/rel).read_bytes())
                require(digest(run/"snapshot"/rel)==entry["sha256"],"snapshot_changed")
            dump(run/"dependencies.json",dict(refs=inputs,source=src,chain=[RUN.name,SUMMARY.name,H.name],
                      approvals=authority["reviews"],original_inputs=ctl.read_json(RUN/"dependencies.json")))
            dump(run/"request.json",dict(command=sys.argv,scope=SCOPE,tests=plan.TEST,stages=sorted(REQUIRED),
                 parameters="all frozen D keys, both solver archives, same 108 draws and 19 directions",
                 pass_rule="strict key, value, unit, index, source and identity checks plus specified control reasons",
                 stop_rule="first failed checkpoint, no new solve, no change of samples or tolerances"))
            main=run_p2_2a.verify(RUN,False)
            extra=handoff.verify(H,(book,meter.active))
            require(main["files"]==3517 and extra["files"]==19 and extra["native_diagnostic_failures"]==9,
                    "source_denominators")
            return dict(main=main,source_summary=SUMMARY.name,addendum=extra)

        try:
            step("preflight",preflight,240,72)
            def offline():
                run_p2_2a._tests(run,c,meter,failures,src,offline=True)
                return dict(passed=c["tests_pass"],expected=c["tests_expected"])
            step("offline",offline,420,96)
            for name,fn,seconds,mb in (("anchor",anchor_audit.audit,240,64),("tables",table_audit.audit,360,64),
                        ("contracts",contracts.audit,620,328),("modal",modal_audit.audit,200,64)):
                def invoke():
                    directory=run/name
                    directory.mkdir()
                    payload=fn(RUN,directory,meter.tick) if name=="contracts" else fn(RUN,directory)
                    require(payload["passed"]==10 if name=="anchor" else payload["passed"] is True,"review_"+name)
                    return payload
                step(name,invoke,seconds,mb)
            def final_checks():
                diag=diagnose(run/"diagnostics")
                require(run_p2_2a.source()==src and initial==pinned(),"input_changed")
                saved(run,c|{"seconds":c["seconds"]|{"diagnostics":0}})
                return diag
            step("diagnostics",final_checks,180,48)
            base["technical_status"]="通过"
            for row in failures:
                if row["model_or_state_id"].startswith("D_REVIEW_") and not row["fix_run_id"]:
                    row["fix_run_id"]=run.name
        except BaseException as exc:
            detail=traceback.format_exc()
            print(detail,flush=True)
            c.update(exception=str(exc),failed_seconds=time.monotonic()-meter.started)
            ctl.write(run/"raw_exception.log",detail)
            for f in failures[c["history"]:]:
                f["regression_evidence"]=f"{TASK}/{run.name}/"+f["regression_evidence"]
            failures.append(run_p2_2a.failure("D_REVIEW_"+c["step"],"complete evidence checks",str(exc),
                f"{TASK}/{run.name}/raw_exception.log","D evidence revision only"))
        meter.begin("D_revision_records",120,48)
        try:
            c.update(failure_rows=len(failures),cpu_s=meter.cpu)
            ctl.table(run/"failures.csv",failures,ctl.FAILURE_COLUMNS)
            dump(run/"measurements.json",c)
            ctl.write(run/"report.md",report(run,out,c,base["technical_status"]))
            ctl.write(run/"reproduce_verify.ps1",ctl.retrieval_script(run))
            ctl.write(run/"budget.md",f"[分段与全单预算](../../summary/{out.name}/budget.md)")
            dump(run/"manifest.json",base|dict(authority=authority,counts=c,start=t0,end=ctl.now(),
                        inputs=inputs,source=src,outputs=observed(run)))
            dump(run/"gate.json",base|dict(sealed_sha256=observed(run)))
        finally:
            meter.end()
        close(run,out,base,c,authority,inputs,book,t0)
        print("DELIVERY",run.name,out.name,digest(out/"evidence_index.csv"),flush=True)
        print(json.dumps(book.snapshot(),ensure_ascii=True),flush=True)
        return int(base["technical_status"]!="通过")
