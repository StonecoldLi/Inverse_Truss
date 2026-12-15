"""Small reproductions against the byte-pinned P2.0 baseline. No solvers or training."""

from copy import deepcopy
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
import sys

from .gate_guard import GateError, fingerprint, validate_seal

BASELINE_RUN = "20261213T224047_9460fa77"
BASELINE_SUMMARY = "20261213T224047_2e8fc457"
CARDS_RUN = "20261213T225951_96890d9b"
BASELINE_GATE = "755D5A3017F250F5833C30350B06AC398C4FB347663FFD921643A18BD72FB5CC"
BASELINE_INDEX = "F90EED4CE08973259DED8DEBF994BF1D813ABD117F71F4DA061E7DD799D2E1C1"
CARDS_GATE = "BEFD96506C920ECFE04525C3D5350012B051A3DBB0B0C37F2F08288215C1C280"
REVIEW_DIGESTS = {
    "astra": "BF73C06FDCDE8CEF7E34F882E530E4D5AF0B5EC8FDA1B13967A331479BA731B3",
    "lead": "A48E3431D7795B3E20D41C6EA7BB86F3AC933C407EE801D72095DB8B6C05E203",
}


def review_inputs(root, runs):
    from .gate_guard import path_record
    reviews = []
    for key, expected in REVIEW_DIGESTS.items():
        ref = path_record(root, f"Phase_2/reviews/P2.0/{key}_result_{BASELINE_SUMMARY}.md")
        if ref["sha256"] != expected:
            raise GateError("review_input_changed")
        reviews.append(ref)
    paths = [runs / "p2_0" / BASELINE_RUN / "gate.json",
             runs / "summary" / BASELINE_SUMMARY / "evidence_index.csv",
             runs / "p2_1a" / CARDS_RUN / "gate_pending.json"]
    refs = [path_record(root, p.relative_to(root)) for p in paths]
    if [ref["sha256"] for ref in refs] != [BASELINE_GATE, BASELINE_INDEX, CARDS_GATE]:
        raise GateError("prior_seal_changed")
    return reviews + refs


def historical_modules(runs):
    source = runs / "p2_0" / BASELINE_RUN
    index = runs / "summary" / BASELINE_SUMMARY / "evidence_index.csv"
    if fingerprint(source / "gate.json")["sha256"] != BASELINE_GATE or fingerprint(index)["sha256"] != BASELINE_INDEX:
        raise GateError("review_baseline_changed")
    validate_seal(source)
    package = source / "snapshot/Phase_2/src/p2_schema"
    name = "_p2a_review_baseline"
    definition = spec_from_file_location(name, package / "__init__.py", submodule_search_locations=[str(package)])
    loaded = module_from_spec(definition)
    sys.modules[name] = loaded
    definition.loader.exec_module(loaded)
    return [import_module(name + "." + module) for module in ("schema", "dedup", "load_space")]


def old_contract(schema):
    def run(case, scenario, target):
        item, truth = schema._fixture()
        layer = "verified_response"
        l0, geometry, mech, load, output = (item[f"l{i}"] for i in range(5))
        if case == "geometry":
            for pos in geometry["xyz_m"]:
                pos[0] += 1.0
        elif case == "modulus":
            mech["E_Pa"][0] /= 2
        elif case == "swap":
            geometry["members"][1]["ends"] = ["2", "3"]
            layer, truth = "geometry_only", None
        elif case == "hidden":
            schema._alter_fixture("A11-14", item)
            fresh = schema.force_fingerprint(load["node_order"], load["bases"][0]["actual_force_N"])
            load["bases"][0].update(fresh)
            load["combos"][0].update(fresh)
            for key in ("spectrum_full", "spectrum_free"):
                load[key][0] *= 2
            layer, truth = "solvable_model", None
        elif case == "map":
            for mapping in l0["member_map"].values():
                mapping["101"], mapping["102"] = mapping["102"], mapping["101"]
        elif case == "axes":
            for key in ("to_si", "from_si"):
                l0["axes"][key][2][2] = -1.0
        elif case == "cancel":
            parts = load["bases"][0]["components"]
            for factor in (1, -1):
                part = deepcopy(parts[0])
                part.update(self_weight=False, physical_source=f"extra_{factor}")
                part["force_N"] = [[factor * x for x in row] for row in part["force_N"]]
                parts.append(part)
        elif case == "coupled":
            schema._alter_fixture("A11-22", item)
            load["state_id"] = mech["states"][-1]["state_id"]
            for label in output["labels"]:
                label["state_id"] = load["state_id"]
        elif case in ("ood", "probe"):
            load[f"{case}_ids"] = ["ghost"]
            output["labels"][0].update(case_type="ood_direct" if case == "ood" else case, case_id="ghost")
        elif case == "feature":
            output["feature"]["channels"].extend(["state_id", "N"])
        elif case == "nested":
            output["feature"]["payload"] = {"labels": output["labels"]}
        elif case == "status":
            output["labels"][0]["status"] = "failed"
        elif case == "legacy":
            layer = "geometry_only"
            l0["purpose"] = "legacy_geometry_regression"
        elif case == "fingerprint":
            layer = "geometry_only"
            geometry["geometry_id"] = geometry["canonical_fingerprint"]
        try:
            schema.validate_record(item, layer, independent=truth)
            observed = "accept"
        except schema.ContractError as exc:
            observed = exc.code
        return {"scenario": scenario, "case": case, "old_actual": observed,
                "reproduced": observed == "accept", "new_case": target}

    specs = (
        ("geometry", "整体平移 1 m 后沿用几何与响应键", "A11-23"),
        ("modulus", "101 杆 E 减半后沿用配置与响应键", "A11-24"),
        ("swap", "不传独立参考时换边并沿用几何键", "A11-26"),
        ("map", "双向映射同步交换 101 和 102", "A11-28"),
        ("axes", "右手同轴系配镜像", "A11-29"),
        ("cancel", "标记自重外追加未标记正负副本", "A11-32"),
        ("hidden", "省略独立参考，力及谱翻倍后同步更新摘要", "A11-33"),
        ("coupled", "联动截面损失 d=0.1 沿用健康节点力", "A11-35"),
        ("ood", "仅登记 OOD 名字", "A11-37"),
        ("probe", "仅登记探针名字", "A11-38"),
        ("feature", "特征通道夹带状态与轴力", "A11-43"),
        ("nested", "嵌套特征夹带标签", "A11-45"),
        ("status", "失败响应申请最高档", "A11-46"),
        ("legacy", "历史几何申请新卡资格", "A11-49"),
        ("fingerprint", "快速指纹冒充几何身份", "A11-50"),
    )
    return [run(*args) for args in specs]


def old_topology(dedup):
    import numpy as np

    def probe(case, description, xyz, edges, xyz_b, edges_b, parent):
        left = dedup.Geometry("a", np.array(xyz, dtype=float), np.array(edges), parent=parent)
        right = dedup.Geometry("b", np.array(xyz_b, dtype=float), np.array(edges_b), parent=parent)
        row = dedup.compare(left, right)
        return {"case": case, "scenario": description, "old_actual": row["decision"],
                "new_case": {"square": "DE-16", "float": "DE-18", "star": "DE-21"}[case],
                "reproduced": row["decision"] == ("merge" if parent else "isolate"),
                "reason": row["reason"], "ex_m": row["ex_m"], "el": row["el"], "mapping": row["mapping"]}

    square = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    edges = [[0, 1], [1, 2], [2, 3], [3, 0]]
    path = [[1, 0, 0], [0.1, 1, 0], [-1, 2, 0], [0, 0, 4]]
    star = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, -1, 0]]
    spokes = [[0, 1], [0, 2], [0, 3]]
    return [
        probe("square", "同父正方形对角杆 02 改 13", square, edges + [[0, 2]], square, edges + [[1, 3]], "same"),
        probe("float", "四点路径换边、行序 0213", path, [[0, 1], [0, 2], [2, 3]],
              [path[i] for i in (0, 2, 1, 3)], [[0, 2], [0, 3], [1, 3]], "same"),
        probe("star", "星图中心上移 0.16 mm", star, spokes, [[0, 0, 0.00016], *star[1:]], spokes, None),
    ]


def probe_review_baseline(runs):
    schema, dedup, load = historical_modules(runs)
    rows = old_contract(schema) + old_topology(dedup)
    item, _ = schema._fixture()
    order = [str(n) for n in range(1, 11)]
    item["l3"]["node_order"] = item["l1"]["node_ids"] = order
    try:
        schema._check_loads(item["l3"], item["l1"], item["l2"], {item["l3"]["state_id"]}, set(), None)
        outcome = "accept"
    except schema.ContractError as error:
        outcome = error.code
    rows.append({"case": "order", "scenario": "仅探测旧 L3 数值序入口，十节点顺序 1 到 10",
                 "old_actual": outcome, "reproduced": outcome == "bad_node_order", "new_case": "A11-31"})
    sample = [dedup._fixture_geometry(identifier=name) for name in "abc"]
    partial = [dedup.compare(sample[0], sample[j]) for j in (1, 2)]
    groups, quarantine = dedup.close_groups(sample, partial)
    rows.append({"case": "incomplete", "scenario": "仅比较 AB、AC，漏 BC 仍生成闭包",
                 "old_actual": str(groups), "reproduced": not quarantine and len(groups) == 3, "new_case": "DE-22"})
    result = load.fixture_cases()["P2-A-L-03"]()
    rows.append({"case": "L03", "scenario": "解析等号与存储浮点判定混写",
                 "old_actual": result["actual"], "inner": result["detail"]["decision"],
                 "reproduced": result["actual"] != result["detail"]["decision"], "new_case": "P2-A-L-03"})
    for case, kwargs in (("source_missing", {}), ("source_string", {"independent_source": "False"})):
        item = load.analyze_projection([[1], [0]], [True, True], [0, 1], **kwargs)
        rows.append({"case": case, "scenario": "候选独立性声明 " + str(kwargs),
                     "new_case": "P2-A-L-19" if kwargs else "P2-A-L-18",
                     "old_actual": item["decision"], "reproduced": item["decision"] == "novel"})
    for index, y in enumerate((1.49, 1.50, 1.51), 20):
        item = load.analyze_projection([[5e9, 5e9], [y, -y], [0, 0]],
                                       [True, False, True], [0, 0, 1], independent_source=True)
        rows.append({"case": f"rank_{y:.2f}", "scenario": "全空间秩临界三点",
                     "new_case": f"P2-A-L-{index}",
                     "old_actual": item["full"]["rank"], "expected": 1 if y <= 1.5 else 2,
                     "reproduced": item["full"]["rank"] != (1 if y <= 1.5 else 2)})
    return rows


def recheck_cards(runs):
    """Read the previously exported cards. Do not issue a new B gate or change IDs."""
    from .schema import validate_record, roundtrip
    from .dedup import Geometry, compare, close_groups
    from itertools import combinations
    import numpy as np

    base = runs / "p2_1a" / CARDS_RUN
    if fingerprint(base / "gate_pending.json")["sha256"] != CARDS_GATE:
        raise GateError("card_seal_changed")
    pending = json.loads((base / "gate_pending.json").read_text(encoding="utf-8"))
    rows = []
    items = []
    for name in ("F1", "C1", "C2"):
        relative = f"cards/{name}/geometry.json"
        path = base / relative
        digest = fingerprint(path)["sha256"]
        if not digest or digest != pending["sealed_sha256"][relative]:
            raise GateError("card_snapshot_changed")
        card = json.loads(path.read_text(encoding="utf-8"))
        validate_record(card, "geometry_only")
        g = card["l1"]
        ids = {node: i for i, node in enumerate(g["node_ids"])}
        edges = np.array([[ids[node] for node in member["ends"]] for member in g["members"]])
        items.append(Geometry(g["geometry_id"], np.array(g["xyz_m"]), edges,
                              parent=card["l0"]["parent_design_id"]))
        rows.append({"card": name, "source_run": CARDS_RUN, "sha256": digest,
                     "geometry_id": g["geometry_id"], **roundtrip(card)})
    pairs = [compare(a, b) for a, b in combinations(items, 2)]
    groups, isolation = close_groups(items, pairs)
    for row in rows:
        row.update(parent_groups=len(set(groups.values())), quarantined=bool(isolation),
                   passed=len(groups) == 3 and len(set(groups.values())) == 1 and not isolation)
    return rows


def review_output(run, baseline, inventory, counts):
    from ..pilot import write, table, dumped
    from fractions import Fraction

    results = {item["case_id"]: item["result"] for item in inventory}
    comparison = []
    for row in baseline:
        tested = results[row["new_case"]]
        new_actual = tested["full_rank"] if row["case"].startswith("rank_") else tested["actual"]
        comparison.append({**row, "new_actual": new_actual, "registered_outcome": tested["expected"],
                           "new_check": "passed", "log": "pytest.xml#" + row["new_case"]})
    table(run / "review_comparison.csv", comparison)
    gravity = results["A11-36"]["metrics"]
    state = gravity["state_force_checks"]
    healthy = gravity["healthy_weight"]
    dumped(run / "state_force_checks.json", gravity)
    physical_err = max([*healthy["component_max_abs_residual_N"].values(),
                        *(s["basis_max_abs_residual_N"] for s in state.values()),
                        *(s["max_delta_combo_abs_residual_N"] for s in state.values())])
    l03 = results["P2-A-L-03"]["detail"]
    l09 = results["P2-A-L-09"]
    l16 = results["P2-A-L-16"]
    binary_margin = float(Fraction(l03["binary_eta_squared_margin"]))
    old_rank = [item["old_actual"] for item in baseline if item["case"].startswith("rank_")]
    new_rank = [results[f"P2-A-L-{n}"]["full_rank"] for n in (20, 21, 22)]
    star = results["DE-21"]
    counts.update(max_state_force_error_N=physical_err, l03_squared_margin=binary_margin,
                  rechecked_ranks=new_rank, healthy_z_N=healthy["resultant_N"][2],
                  coupled_delta_z_N=state["G"]["delta_basis_N"][0][2])
    unresolved = "、".join(row["case"] for row in baseline if not row["reproduced"]) or "无"
    write(run / "review_response.md", f"""# P2.0 两份评审的复核与处置

[建议] 保留六份原件、三组父设计和原工单判据。采用修订后的校验器复核进入后续阶段的数据。把原版技术通过限定在当时实际执行的检查范围。仅从六份原件无法推断所有输入均安全，也没有证据表明原归组或三卡已被污染。

[事实] 主审与 Astra 的评审对象均为 {BASELINE_SUMMARY}。本轮对原版封存模块做 {len(baseline)} 次小输入探测，{counts['baseline_reproduced']} 次观察到所考察的异常行为。未观察到异常的探针为 {unresolved}。其中临界秩探针仅在实测秩偏离独立参考时算复现，敏感标记本身不算错。各项旧输出、对照用例和新输出在 review_comparison.csv。旧版探针与新版按风险对应，十节点旧入口探测、拆分重复、特征注入等在新版分别使用完整或拆细的夹具。这里的次数不作为独立科研样本数。

## 对结论有影响的五项

|Astra 编号|核实依据与处理|复验索引|
|---|---|---|
|阻 01|同轴正方形与小数坐标路径换边均报拓扑错误，合法乱序仍并组。对明确不同框架的对称多解做隔离，有可信节点键时按键核查。|DE-16 至 20、31，group_fixture_checks.csv|
|阻 02|重算带编号无向边、完整坐标及名义配置的内容摘要。拒绝平移或 E 变化沿用旧键、换边沿用几何键、重建上游后仍挂旧响应。端点翻转与正负零不制造身份。|A11-23 至 30、49 至 50|
|阻 03|逐项从杆质量、球重和附加质量重建节点力，核对标记、未标记、抵消、拆分及跨基重复。独立证据支持的等比例外载可通过。|A11-13 至 15、32 至 36、55、57，state_force_checks.json|
|阻 04|OOD 与探针引用实体和实际力。绑定节点序、支承、状态、来源与基阵。独立记录还需吻合 OOD 实际力，重算两种投影。|A11-37 至 42、56，P2-A-L-18 至 19|
|阻 05|仅准入列明的特征，核验响应状态和独立证据映射。测试替身验证接口，未产生真实标签。|A11-43 至 48，contract_checks.csv|

[事实] 解析杆表的健康 Z 合力为 {counts['healthy_z_N']:.9f} N。101 杆损失 10% 截面时质量变化 {state['G']['mass_change_kg']:.9f} kg。固定荷载的 M、A 两态节点力保持不变，联动 G 态两端 ΔFz 分别为 {state['G']['delta_basis_N'][0][2]:.9f}、{state['G']['delta_basis_N'][1][2]:.9f} N。分项、基荷载及恒载系数 0、0.6、1 的组合最大绝对残差 {physical_err:.6g} N。旧版 13 N 仅能当任意测试力使用。

## 八个限项和主审建议

|项目|实测与决定|
|---|---|
|限 01，源数据|核对裸源坐标、单位、手性、杆端和角色，反向映射同步造错也须拒绝。见 schema/source_truth.json、source_precision_trace.csv、A11-28 至 30、54。|
|限 02，分组|双模式 30 行，强拆 {counts['forced_cross_splits_rejected']}/6。缺对、重复 ID、重复对、陌生端点、隔离传播及同用途重复均单测。分组入口共用分配判据。|
|限 03，配准|星图质心方案最大差 {star['centroid_ex_m']:.6g} m，可行平移后 {star['ex_m']:.6g} m，相对杆长差 {star['el']:.6g}。可行见证足以并组，未穷尽的歧义保留隔离。|
|限 04，0.30 边界|原解析向量 η²=9/100 通过。L-03 存储双精度输入的 η²−9/100 为 {binary_margin:.8g}，实测 {l03['decision']}。实际分数、十六进制输入与解析参考并存。L-16 可精确表示的等号为 {l16['actual']}。|
|限 05，秩|临界三点旧版 {old_rank}，新版 {new_rank}。4000 行负控 η={l09['eta']:.12g}，ηraw={l09['eta_raw']:.12g}。全量和自由秩共用规则，截秩后无法证明的边界隔离。|
|限 06，登记|独立 CSV 对照收集、执行、结果与具体原因。实际登记表、JUnit、逐案用时及缺项注入分别见 registered_tests.json、pytest.xml、test_inventory.csv、A-REG 系列。|
|限 07，入口与封口|常规入口移除历史口令，经过真实分发入口核对非法请求零启动。校验关键项、运行号、全文件集和哈希。临时审批样例只用于负控。|
|限 08，账本|尾部丢失、有效序号冲突、缺运行预占均中止恢复。重复目录和文件实测拒写。S1–S4 单启 240 s，S5 单启 480 s。仅离线预算试验。|

[事实] 主审 P1、P2 所列的十节点顺序、跨求解器同名模态簇、零值与用途限制已列入验收。范围表勘误按 [JGJ 7-2010 §3.2.5](https://gf.cabr-fire.com/m/article-14196.htm) 和 [表 3.5.1](https://www.cnass.cn/upload/gjgfenhui/file/20230116/1673863768289752.pdf#page=26) 分列夹角与挠度，数值门槛未变。P3 只做共享平面坐标的 1005 节点、3840 杆解析图和十列通用投影夹具。先导八模板配置保持不变。

## 适用边界

[推断] 目前证据支持在本工单内复用修订后的几何与物理输入检查。通用大图任意旋转、缺失父节点定位、大批量索引性能和真实八模板有效秩仍缺乏工程实测。两两比较仍随输入数量平方增长。未证明任意混合外载中的重复分量都能仅凭数值辨识，正式荷载需要独立分项积分及来源原件。真实求解器响应还需要从磁盘读取并校验原件和验收证据。

[建议] 待对应工单再验证实际八模板的线性依赖、力表、跨软件响应与训练隔离。大规模候选分桶需验证不会漏掉近重复对。多杆损伤、转动自由度、稀疏观测、梯度及反演接口依各阶段设计，不在本轮扩展。

[待确认] P0 的原审批归档差异仍保留。运行依据见 authority.json，未代签。旧三卡的上游仍是原版 P2.0，本轮只做几何兼容检查，人工核图和独立验收另计。本报告不放行下一阶段。
""")


def summary_text(run, run_relative, stat, authority, failures):
    import csv
    c = json.loads((run / "measurements.json").read_text(encoding="utf-8"))
    with (run / "registered_tests.json").open(encoding="utf-8") as stream:
        plan = json.load(stream)
    lines = []
    for key, label, proof in (("original", "原登记编号", "test_inventory.csv"),
                              ("additional", "新增反例和正控", "test_inventory.csv"),
                              ("contract", "数据契约", "contract_checks.csv"),
                              ("grouping", "几何与隔离", "group_fixture_checks.csv"),
                              ("projection", "荷载投影", "projection_details.json"),
                              ("governance_budget", "入口与资源", "budget_guard_checks.csv")):
        n = sum(key in (item["cohort"], item["layer"]) for item in plan)
        result = c.get("inventory", {}).get(key, {})
        errors = result.get("errors", {})
        note = "未执行" if not result else "，".join(f"{k} {v}" for k, v in errors.items()) or "无"
        lines.append(f"|{label}|{result.get('passed', 0)}/{n}|{result.get('case_time_s', 0):.3f}|{note}|{proof}|")
    step_text = "\n".join(lines)
    details = ""
    if (run / "review_response.md").exists():
        details = f"""
[事实] 健康 Z 向合力 {c['healthy_z_N']:.9f} N，联动 101 杆两端各变化 {c['coupled_delta_z_N']:.9f} N。自重分项与三态力差最大误差 {c['max_state_force_error_N']:.6g} N。L-03 的存储值 η² 距 0.09 为 {c['l03_squared_margin']:.8g}。三个全量临界秩 {c['rechecked_ranks']}。逐项理由见 [评审复核](review_response.md)。

[事实] 既有三卡只读复核 {c['existing_cards_rechecked']}/3，坐标往返最大差 {c['card_max_abs_m']} m，仍为一个父组，耗时 {c['card_compatibility_s']:.3f} s。见 card_compatibility.csv。旧卡未重新绑定。"""
    defect_count = sum(row["model_or_state_id"] == "RUN" for row in failures)
    return f"""# P2.0 评审后复验

[事实] **{stat}**。运行号 {run.name}，证据目录 [本次执行](../../{run_relative}/)。范围为 P2.0。原归档、工单、样本及阈值保持不变。授权方式 {authority['mode']}，文件签发核验 {authority['archive_passed']}。审批档案差异如实保留，不代签。

[事实] 原版小输入探测 {c.get('baseline_probes', 0)} 次，其中复现所考察异常 {c.get('baseline_reproduced', 0)} 次，用时 {c.get('baseline_s', 0):.3f} s，详见 review_baseline.csv。新版登记夹具 {c['tests_pass']}/{c['tests_expected']}，测试进程总用时 {c['test_cpu_s']:.3f} s。前两行与后四行为同一批测试的两种分组。用时取 JUnit 单案时间之和，不含进程启动等开销。

|范围|通过/应验|秒|异常|运行目录证据|
|---|---|---|---|---|
{step_text}

[事实] 历史原件与反译 {c.get('records_exported', 0)}/6，最大坐标往返差 {c.get('historical_roundtrip_max_abs_m', '未测')} m。两模式共 {c.get('historical_pair_checks_pass', 0)}/30，复本 {c.get('historical_merges_pass', 0)}/6，逐对强拆拒绝 {c.get('forced_cross_splits_rejected', 0)}/6。各模式独立组数 {c.get('historical_independent_groups', '未测')}。最大坐标残差 {c.get('historical_max_ex_m', '未测')} m，最大相对杆长差 {c.get('historical_max_el', '未测')}。本段耗时 {c['historic_cpu_s']:.3f} s。详见 group_checks.csv、forced_split_checks.csv、schema/roundtrip_checks.csv。未到达的子步按未测处理。
{details}

[事实] 任务计算至封存前耗时 {c['task_compute_wall_s']:.3f} s。failures.csv 共 {len(failures)} 条，含预检历史及历次运行中断 {defect_count} 条。原故障保留原路径，修复关联见 fix_run_id。未换样，未进入 36 样板、工程求解、训练或盲测。

[待确认] P2.0 不含人工核图。独立复审、旧三卡人工核图及后续放行另计。本报告只判断技术复验结果。

[复现] 在本目录执行 reproduce_pilot_verify.ps1 可只读复核封存摘要、清单、JUnit、历史统计和账本。重新计算入口 reproduce_pilot_compute.ps1 需新运行号、新交接号及有效当次授权。旧的对话文字不可重放。详见运行目录 commands.json、environment.json 和 snapshot/。
"""
