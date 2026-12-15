"""Write the two measured-data reports from the preserved acceptance run."""
from __future__ import annotations

import json
import sys
from xml.etree import ElementTree

from neutral_load_combo_schema import HERE, json_payload

FIELDS = ("displacement", "axial", "reaction")
MIB = 1024 ** 2


def comparisons(row):
    direct = row["combinations"]["C06"]["shared_direct"]
    return [*row["basis"].values(), *row["combinations"].values(), direct]


def write_results(data):
    scale = data["baseline_free_scale_probe"]
    max_u = max(x["u_relative_l2"] for x in scale["invariance"].values())
    max_e = max(x["kinematic_strain_relative_l2"] for x in scale["invariance"].values())
    raw_columns = ["ID", *data["basis_order"]]
    matrix_rows = [[combo, *(f"{x:g}" for x in row)] for combo, row in
                   zip(data["combination_ids"], data["coefficient_matrix"], strict=True)]
    worst_rows, direct_rows = [], []
    precision = []
    for name, result in data["mothers"].items():
        paired = comparisons(result)
        worst = [max(x["python_vs_apdl"][key]["relative_l2"] for x in paired) for key in FIELDS]
        near = max(x["python_vs_apdl"]["near_zero_axial"]["max_abs_n"] for x in paired)
        fresh = max(x["python_fresh_vs_superposition"][key]["relative_l2"]
                    for x in result["combinations"].values() for key in FIELDS)
        force, moment = [max(v[key]["relative_l2"] for x in paired for v in x["equilibrium"].values())
                         for key in ("force", "moment")]
        worst_rows.append([name, result["nodes"], result["members"],
                           *(f"{v:.3e}" for v in (*worst, near, force, moment, fresh))])
        direct = result["combinations"]["C06"]["shared_direct"]
        errors = direct["python_vs_apdl"]
        direct_rows.append([name, direct["shared_node_dof_count"],
                            *(f"{errors[key]['relative_l2']:.3e}" for key in FIELDS),
                            errors["near_zero_axial"]["count"], f"{errors['near_zero_axial']['max_abs_n']:.3e}"])
        for item in result["apdl_axial_precision_diagnostic"].values():
            precision.append(item)
    matched = sum(x["equal_after_binary32_cast_count"] for x in precision)
    checked = sum(x["active_count"] for x in precision)
    precision_sentence = (
        f"[事实] MAPDL 轴力输出取 LINK180 的 SMISC,1。将 MAPDL 位移通过轴向本构恢复的轴力与导出轴力"
        f"分别量化至 binary32，在大于 1e-8 N 的 {checked} 项中有 {matched} 项相等。"
        "误差量级与结果输出精度相容。验收始终使用未修正的 MAPDL 轴力。[原始日志与诊断](metrics.json)"
    )
    labels = ["无锚定（位移与运动学应变）", "已知且不可吸收的自重", "已知支反力", "第二期已知荷载增量"]
    anchor_rows = []
    for name, entry in zip(labels, scale["scenarios"].values(), strict=True):
        anchor_rows.append([name, entry["likelihood_rank"], f'{entry["likelihood_fisher_min_eigenvalue"]:.4g}',
                            f'{entry["unanchored_scale_direction_rayleigh"]:.4g}',
                            f'{entry["profiled_likelihood_scale_information"]:.4g}',
                            f'{entry["prior_only_fraction_width_removed_vs_broad"]:.1%}',
                            f'{entry["posterior_to_informative_prior_width_ratio"]:.3%}'])
    test_count = data["verification_tests"]["passed"]
    report = f"""# P1-A3a 执行报告

2026-11-30 ｜ Executor（Sol）｜ Phase 1 V2.0 已批准工单

[事实] 仅对 gr1_01、airport_roof、grid_625 执行 ANSYS Mechanical APDL 2021 R2 线性静力求解，每个母几何 7 个基本工况与 1 个独立直接组合，均为 0 错误、0 警告。跨端误差验收全部直接通过，JSON 往返与重新求解最大数值差为 0。{test_count} 项验收测试全部通过。[机器记录](metrics.json) · [验收测试](tests/test_p1_a3a.py)

## 7 个基本荷载与组合系数

[事实] 各 JSON 的 physics.basis 发布按 (node, dof) 预汇总的完整稀疏力向量，单位 N，省略项为 0。恒载 D 包含等效节点自重和附加恒载。按名义截面、密度和长度计算杆重，两端各分一半，自重只进入 D，并关闭求解器重力加载。附加恒载与屋面活载 Lr 按上层节点分配，雪载覆盖低 X 半跨。四向风包含方向相关的水平力和向上分量。荷载幅值和分布为对账用合成工况，新建网架采用 9×9 上弦网格、16 m×16 m 平面、1.4 m 层高。三个母几何的基本力向量矩阵在全 DOF 和自由 DOF 均为秩 7。[gr1_01 向量](gr1_01.json) · [airport_roof 向量](airport_roof.json) · [grid_625 向量](grid_625.json)

[事实] 组合系数采用 ASCE/SEI 7-22 §2.4.1 的 ASD 组合子集和 §2.3.1 的单条 LRFD 恒载式 C04。活荷载按屋面活载 Lr 处理，与雪载在本表互斥。四个风向分别代入 W。下表矩阵为 20×7，秩 {data['coefficient_matrix_rank']}。[ICC 组合式](https://www.iccsafe.org/wp-content/uploads/DemystifyingLoads_24IBC_ASCE7-22_EC-85122-Part1.pdf) · [FEMA/NIST 风组合式](https://www.fema.gov/sites/default/files/documents/fema_asce-7-22-tornado-loads-design-guide_012023.pdf)

{table(raw_columns, matrix_rows)}

## APDL、稀疏 Python 与中性 JSON 对账

[事实] APDL 以 LINK180 和稀疏直接求解输出七个基本工况。C06 在每个母几何上清空数据库后重新建模，使用 FCUM,ADD 在 APDL 内逐项施加 D、0.75Lr 和 0.45W+X，保留共享 DOF 的重复贡献。Python 从往返 JSON 重新组装独立的刚度及右端，重新分解并直接求解所有 20 条组合。APDL 侧的 20 条组合由七个基响应重构，C06 另有直接求解，用于与重构及 Python 直解交叉比较。[求解脚本](verify_multiload_three_way.py) · [625 杆命令流](_ansys_tmp/grid_625/solve.inp)

[事实] 位移、轴力、支反力均以 APDL 参考响应的 L2 范数归一化，下限分别为 1e-12 m、1e-6 N 和 1 N。近零杆按 |N_APDL| < 1e-3 max|N_APDL| 筛选，报告最大绝对误差与 L2 绝对误差（N），辅助分档用全杆轴力范数。合力以 max(∑‖fᵢ‖₂, 1 N) 归一化，合力矩绕全局原点，以 max(L_char∑‖fᵢ‖₂, 1 N·m) 归一化，L_char 为 X/Y 最大平面跨度。公差分档为 ≤1e-6 通过、(1e-6, 1e-5] 告警并逐项归因、>1e-5 硬阻断。整体合力、矩另执行 1e-10 专项门槛，Python 直解与叠加另执行 1e-12 门槛。[逐项原始分母、绝对误差与分档](metrics.json)

[事实] 下表取每母几何 7 个基本工况、20 条重构组合及 C06 直解的最大值。合力与矩列取两端最大值。Python 列取 20 条组合直解与重构的三通道最大相对差。

{table(["母几何", "节点", "杆件", "位移相对差", "轴力相对差", "支反力相对差", "近零杆最大绝对差 N", "合力残差", "合矩残差", "Python 直解与叠加"], worst_rows)}

[事实] 以下仅比较 C06 的 APDL 与 Python 独立直接解。

{table(["母几何", "共享节点–DOF 数", "位移相对差", "轴力相对差", "支反力相对差", "近零杆数", "近零杆最大绝对差 N"], direct_rows)}

{precision_sentence}

[事实] 复核时在 gr1_01 的 85 号杆上分别施加 25% 截面损失和模量损失。两种情况下 Python 的 C06 位移相对健康态均变化约 5.48%，修订前 APDL 命令流均保持相同。现 APDL 在生成命令流和创建求解目录之前拒绝非空损伤标签。两种机制仍可通过 Schema 并用于 Python，三端对账的验证范围为健康态。三份健康态命令流逐份与原始归档一致，本次复验使用原始求解日志和结果。 [APDL 入口](verify_multiload_three_way.py) · [回归测试](tests/test_p1_a3a.py)

[事实] Schema 冻结当前 3 DOF、SI 及 (node, dof) 力数据。BEAM188 的 6 DOF、弹性支座与均匀温差为预留字段。P1-A1 的实际 codec 测试确认 member_id/mechanism/ratio、机制编码与刚度、质量因子对应。几何与荷载基指纹阻断跨切分，样例均为 unassigned。计算使用指定 truss Python，清除 PYTHONUTF8，BLAS 和 APDL 单线程。受检归档和代码 SHA-256 在执行前后相同。[Schema](neutral_load_combo_schema.py) · [验收测试](tests/test_p1_a3a.py) · [环境与哈希](metrics.json)

## 无初始健康基线与力纲锚定

[事实] 在 gr1_01 上以 0.125、0.5、1.5、2、3、8 缩放 K 和未知荷载 F，分别重新分解后求解。位移与运动学应变最大相对变化为 {max_u:.3e}、{max_e:.3e}。反演采用 s=log(c)、K=exp(s)K₀、F_unknown=exp(s)F_var(w₀+η)，η 为其余六个荷载基的自由幅值修正。位移、应变用固定独立合成观测噪声白化，各取无锚定信号 RMS 的 2%。支反力取 5%，位移增量取 2%。固定自重由该模型质量重算，其自由 DOF 荷载在未知基外的范数比例为 {scale['self_weight_unabsorbed_free_force_fraction']:.2%}，白化观测空间比例为 {scale['self_weight_unabsorbed_whitened_observation_fraction']:.2%}。[探针实现](baseline_free_scale_probe.py) · [观测尺度及完整谱](metrics.json)

[事实] 似然 Fisher 取白化 Jacobian 的 JᵀJ。尺度 Rayleigh 值沿无锚定时的单位零方向，剖面尺度信息由投影掉 η 的灵敏度平方给出。高斯先验对 s 的标准差由 0.70 收紧到 0.35，单独把 95% 区间宽度压缩 50%。后验列使用同一 0.35 先验，报告局部线性化后验宽度除以先验宽度。三种锚定为独立合成对照。

{table(["条件", "似然秩", "最小特征值", "尺度 Rayleigh 值", "剖面尺度信息", "仅先验缩减", "后验/先验宽度"], anchor_rows)}

[推断] 若首期形状以设计理想态作参考，扫描残差包含实建初始几何偏差和荷载变形，两者可在单期数据的位移通道混淆。初始几何还可能改变刚度和应变投影。已知增量的同测点两期差分可抵消时不变的加性偏差，实际模型还需核实两期支承、刚度和观测坐标的一致性。自重锚定要求独立核实质量且未知荷载基无法吸收该自重响应，反力锚定要求反力测读能约束共同缩放方向。[探针边界与输入](metrics.json)

[待确认] 初始几何误差和各锚点噪声在具体工程中的水平有待实测。本次计算使用合成观测与名义几何。

## 交付

[事实] 625 杆实测计时、磁盘占用、实测加速比，以及 2,000 杆和 300–500 母几何的复杂度外推见算力账本。MST 指南给出同一模型一次导出所需的五类交付字段。[算力账本](phase2_compute_budget.md) · [MST 五必导指南](mst_export_guide.md)
"""
    (HERE / "report.md").write_text(report, encoding="utf-8")


def table(columns, rows):
    line = lambda vals: "| " + " | ".join(map(str, vals)) + " |"
    return "\n".join([line(columns), line(["---"] * len(columns)), *(line(row) for row in rows)])


def budget(data):
    mother = data["mothers"]["grid_625"]
    timings = mother["timing"]
    apdl, python = timings["apdl"], timings["python"]
    phases = apdl["vendor_phase_s_rounded_to_0_1"]
    apdl_scalable = sum(value for name, value in phases.items() if name != "obtaining a license")
    apdl_scalable += apdl["deck_render_and_write_s"] + apdl["parse_s"] + apdl["reconstruct_20_s"]
    apdl_fixed = apdl["equivalent_workload_s"] - apdl_scalable
    factor = 2000 / mother["members"]
    py_core = python["python_equivalent_workload_s"]
    bytes_total = apdl["scratch_logical_bytes"] + mother["neutral_json_bytes"]
    apdl_2k = [apdl_fixed + apdl_scalable * factor ** p for p in (1., 2.)]
    py_2k = [py_core * factor ** p for p in (1., 2.)]
    disk_2k = bytes_total * factor
    data["compute_budget"] = {
        "workload": "7 basis solves, 20 in-memory reconstructions, 1 fresh shared-node direct audit",
        "measured_reference": {"mother": "grid_625", "members": mother["members"], "saved_case_bytes": bytes_total},
        "extrapolation": {
            "members": 2000, "assumed_time_complexity_exponents": [1, 2],
            "apdl_fixed_s": apdl_fixed, "apdl_scalable_at_625_s": apdl_scalable,
            "per_mother_apdl_s": apdl_2k, "per_mother_python_s": py_2k, "per_mother_saved_bytes": disk_2k,
            "phase2_mothers": [300, 500], "phase2_apdl_serial_s": [300 * apdl_2k[0], 500 * apdl_2k[-1]],
            "phase2_python_serial_s": [300 * py_2k[0], 500 * py_2k[-1]],
            "phase2_saved_bytes": [300 * disk_2k, 500 * disk_2k],
        },
    }
    measurements = [
        ["APDL 命令流生成和写入", apdl["deck_render_and_write_s"]],
        ["APDL 进程墙钟（含许可、组装、求解与结果导出）", apdl["process_wall_s"]],
        ["APDL 文本解析", apdl["parse_s"]],
        ["APDL 20 条组合重构", apdl["reconstruct_20_s"]],
        ["APDL 同工作量合计", apdl["equivalent_workload_s"]],
        ["Python K 与 7 个右端组装", python["assembly_and_7_rhs_s"]],
        ["Python LU 分解一次", python["factor_s"]],
        ["Python 7 个右端求解与响应恢复", python["solve_and_recover_7_rhs_s"]],
        ["Python 20 条组合重构", python["reconstruct_20_s"]],
        ["Python 主流程小计", python["python_one_factor_7_rhs_plus_reconstruct_20_s"]],
        ["Python C06 重新组装、分解、直解", python["python_fresh_shared_direct_s"]],
        ["Python 同工作量合计", py_core],
    ]
    budget_doc = f"""# Phase 2 线性静力求解算力账本

## 625 杆单母几何实测

[事实] grid_625 有 {mother['nodes']} 节点、{mother['members']} 杆、{mother['free_dofs']} 自由 DOF，完整 K 有 {mother['stiffness_nnz']} 个非零元。APDL 2021 R2 与 SciPy {data['environment']['scipy']} 单线程。同工作量计算包括 7 个基工况、20 条内存重构、1 条独立组装直解。APDL 冷启动含许可证与结果文件读写，Python 是已启动解释器内存路径。额外 19 条 Python 独立直解、JSON 复验和报告生成属于本探针验收工作，未计入速度比。[实测分项](metrics.json)

{table(["实测环节", "墙钟 s"], [[name, f"{value:.6f}"] for name, value in measurements])}

[事实] 本次同工作量墙钟比为 **{timings['apdl_to_python_matched_workload_ratio']:.1f}×**。APDL 日志中许可 {phases['obtaining a license']:.1f} s、实际 solution 阶段 {phases['computing solution']:.1f} s，日志精度为 0.1 s。该比值反映单次运行路径及其固定开销，原始配对输入与输出均有存档。[APDL 计时原文](_ansys_tmp/grid_625/solve.out) · [实测计时](metrics.json)

[事实] APDL 求解目录留存文件逻辑字节数 {apdl['scratch_logical_bytes']:,} B，母几何中性 JSON {mother['neutral_json_bytes']:,} B，合计 {bytes_total:,} B（{bytes_total/MIB:.3f} MiB）。Python 静力响应本次在内存中处理。磁盘账按留存文件统计。未采集求解期间临时磁盘峰值。[实测记录](metrics.json)

## 2,000 杆与 Phase 2 外推

[推断] 假设网架拓扑、杆/自由 DOF 比例、荷载数量和运行路径近似。令 r=2000/625={factor:.1f}，以 r¹ 和 r² 对可随模型规模变化的耗时做情景估计。APDL 以日志中除许可外的各阶段加上命令流生成、解析与重构作为可扩展耗时（基准 {apdl_scalable:.3f} s），以实测总耗时减该值作为固定开销（基准 {apdl_fixed:.3f} s）。Python 同工作量耗时全部按该因子扩展。保留文件体积按杆数线性估算。300–500 个母几何用同一 2,000 杆情景并串行累加。

{table(["外推场景", "APDL 串行", "Python 串行", "两类文件保留量"], [
    ["1 个 2,000 杆母几何", f"{apdl_2k[0]:.2f}–{apdl_2k[1]:.2f} s", f"{py_2k[0]:.4f}–{py_2k[1]:.4f} s", f"{disk_2k/MIB:.2f} MiB"],
    ["300–500 个 2,000 杆母几何", f"{300*apdl_2k[0]/3600:.2f}–{500*apdl_2k[1]/3600:.2f} h", f"{300*py_2k[0]:.1f}–{500*py_2k[1]:.1f} s", f"{300*disk_2k/1024**3:.2f}–{500*disk_2k/1024**3:.2f} GiB"],
])}

[待确认] 2,000 杆上的稀疏填充、进程调度与许可耗时分布仍需独立授权后测量。外推范围为复杂度情景，并且只覆盖本文静力工作量。每个会改变 K 的损伤状态或支承状态需重新分解。模态、训练、结果持久化扩展、并发和高峰磁盘按实际工作量另计。
"""
    (HERE / "phase2_compute_budget.md").write_text(budget_doc, encoding="utf-8")


def main():
    path = HERE / "metrics.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    suites = ElementTree.parse(sys.argv[1]).getroot().findall("testsuite")
    tests = dict.fromkeys(("tests", "errors", "failures", "skipped"), 0)
    for suite in suites:
        for key in tests:
            tests[key] += int(suite.get(key, "0"))
    if not tests["tests"] or any(tests[key] for key in ("errors", "failures", "skipped")):
        raise RuntimeError("Reports require a complete, successful acceptance run")
    data["verification_tests"] = {"file": "tests/test_p1_a3a.py", "passed": tests["tests"]}
    budget(data)
    write_results(data)
    path.write_text(json_payload(data), encoding="utf-8")


if __name__ == "__main__":
    main()
