"""Render the P1-A4 results and attach the actual pytest outcome."""
from __future__ import annotations

from xml.etree import ElementTree

from physics_loss_sanity import HERE, RESIDUALS, read_json, require_environment, sha, write_json

ARMS = ("Exact-FE", "Arm-0", "Arm-1", "Arm-2")
ROUTES = {
    "neutral": "三臂在预登记口径下无明显差异，保留中性快筛结论",
    "arm2_core_arm0_arm1_controls": "软约束未过联合快筛门槛，Arm-2 为后续复验核心候选，Arm-0 与 Arm-1 为标准对照",
    "transition_keep_arm1_arm2": "中等梯度保真过渡区，保留 Arm-1 与 Arm-2 并行复验",
    "strong_keep_arm1_arm2": "保留 Arm-1 与 Arm-2 双强竞争复验",
}


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in
                     [headers, ["---"] * len(headers), *rows])


def num(x, precision=3):
    return "—" if x is None else f"{x:.{precision}g}"


def report_tables(metrics):
    scores = metrics["scores"]
    gradients = metrics["gradient_summary"]
    training = metrics["frozen_training"]["arms"]
    accuracy, residual_rows, grads, resource_rows, timing_rows = [], [], [], [], []
    for arm in ARMS:
        trained = training.get(arm)
        resource_rows.append([arm, trained["parameters"] if trained else 0,
                              f"{trained['cuda_peak_allocated_bytes']/2**20:.2f}" if trained else "—",
                              f"{trained['cuda_peak_reserved_bytes']/2**20:.2f}" if trained else "—",
                              f"{trained['training_wall_s']:.3f}" if trained else "—",
                              f"{trained['end_to_end_s']:.3f}" if trained else "—"])
    for split in ("L0", "L1"):
        for arm in ARMS:
            score = scores[split][arm]
            accuracy.append([split, arm, score["cases"], num(score["displacement"]["rmse"]),
                             num(score["axial"]["rmse"]), num(score["healthy_loaded_displacement_rmse_m"]),
                             " / ".join(num(x) for x in score["healthy_loaded_signed_xyz_bias_m"])])
            residual_rows.append([split, arm, *[num(score["residual_max"][key]) for key in RESIDUALS]])
            for point, label in (("healthy_right", "健康点右导"), ("interior_0.10_central", "10% 内点中心")):
                gradient = gradients[split][arm][point]
                grads.append([split, arm, label, gradient["cosine"]["n"],
                              num(gradient["cosine"]["median"], 5), num(gradient["amplitude_ratio"]["median"], 5),
                              gradient["fe_below_floor"], gradient["candidate_below_floor"],
                              num(gradient["max_fd_audit_relative_error"])])
    for label, case in metrics["timings"].items():
        for arm in ARMS:
            med = case[arm]["median"]
            values = ([med["assembly_rhs_s"], None, med["decomposition_s"], med["solve_recovery_s"], None,
                       None, med["adjoint_s"]] if arm == "Exact-FE" else
                      [med["assembly_graph_s"], med["rhs_normalize_s"], None, None, med["network_s"],
                       med["physics_s"], med["backward_s"]])
            if arm != "Exact-FE":
                values.append(med["dimensional_recovery_s"])
            else:
                values.append(None)
            values.extend([med["forward_chain_s"], med["full_chain_s"], case[arm]["p90"]["full_chain_s"]])
            timing_rows.append([f"{label} ({case['members']} 杆)", arm,
                                *["—" if x is None else f"{1000*x:.3f}" for x in values]])
    return [
        ("正演 RMSE 与健康态零损失偏置",
         table(["划分", "臂", "工况数", "自由位移 RMSE m", "轴力 RMSE N", "有载健康位移 RMSE m",
                "有载健康 XYZ 有符号偏置 m"], accuracy)),
        ("四项物理残差",
         table(["划分", "臂", "约束位移 L2 m", "自由平衡", "约束反力", "轴力本构"], residual_rows)),
        ("真实逐杆位移梯度",
         table(["划分", "臂", "导数点", "有效 cos 数", "中位 cos", "中位幅值比", "FE 低于底限",
                "预测低于底限", "抽核差分最大相对误差"], grads)),
        ("单线程 CPU 全链路计时",
         table(["工况", "臂", "组装／构图¹", "荷载归一化", "分解", "直接解＋恢复", "GNN 前向",
                "物理层", "伴随／反传", "输出还原", "前向全链", "含梯度全链", "含梯度 P90"], timing_rows)),
        ("训练预算、参数量与显存",
         table(["臂", "可训练参数", "CUDA 峰值实分配 MiB", "CUDA 峰值保留 MiB", "臂内计时 s",
                "子进程端到端 s"], resource_rows)),
    ]


def main():
    require_environment()
    path = HERE / "metrics.json"
    metrics, manifest = read_json(path), read_json(HERE / "sealed_extrap_manifest.json")
    junit = HERE / "test_results.xml"
    suite = ElementTree.parse(junit).find("testsuite")
    result = {name: int(suite.attrib[name]) for name in ("tests", "errors", "failures", "skipped")}
    assert result["tests"] > 0 and not any(result[x] for x in ("errors", "failures", "skipped"))
    metrics["pytest"] = {**result, "wall_s": float(suite.attrib["time"]), "junit_sha256": sha(junit)}
    write_json(path, metrics)
    apdl = metrics["preflight"]["apdl_archive"]
    t = apdl["timing"]
    apdl_text = (f"[事实] 归档 MAPDL 2021 R2 单线程、grid_625/C06 的监控墙时为 "
                 f"{t['C06_single_solve_monitor_wall_s']*1000:.3f} ms。"
                 f"同一归档启动的 8 工况端到端为 {t['archived_8_case_end_to_end_s']:.3f} s"
                 f"（命令流 {t['deck_render_and_write_s']:.3f} s、进程 {t['process_wall_s']:.3f} s、"
                 f"解析 {t['archived_parse_8_cases_s']:.3f} s）。C06 单独启停与导出的墙时没有独立归档。"
                 "表中 archived_C06 的 Python 四臂使用相同 C06 物理输入，未计入 L0/L1 评分。"
                 "本轮依工单 §2.2 仅复用 ANSYS 归档。 [原始监控](../p1_a3a_multiload_schema/_ansys_tmp/grid_625/a3a.mntr) · "
                 "[启动账本](../p1_a3a_multiload_schema/_ansys_tmp/grid_625/run_timing.json)")
    contents = ["# P1-A4 四臂物理耦合对照", ""]
    for heading, section in report_tables(metrics):
        contents += [f"## {heading}", "", section, ""]
        if heading == "四项物理残差":
            contents += ["[事实] 表中为各工况最大值。自由平衡分母为 max(‖F_f‖₂, 1e-12 N)，"
                         "支反力分母为 max(‖(Ku−F)_c‖₂, 1 N)，本构分母为 max(‖N_FE‖₂, 1e-6 N)。"
                         "Exact-FE 的反力与轴力分别由逐杆端点受力累加及杆轴投影独立恢复。", ""]
        if heading == "真实逐杆位移梯度":
            contents += ["[事实] 按差分两端的 Exact-FE 位移增量，以 max(1e-12 m, 1e-8‖u_h‖₂) 筛杆。"
                         "四臂均以相同扰动区间比较，增量比即差分斜率比。"
                         "抽核误差将差分斜率与 Exact-FE 解析切线或神经臂自动微分分别比较。", ""]
        if heading == "单线程 CPU 全链路计时":
            contents += ["[事实] 单位为 ms。每个相同物理输入预热 3 次，再计 21 次。"
                         "整链中位数来自逐次计时，包含组装或构图、前向与关于全杆损失向量的梯度。"
                         "¹ Exact-FE 的组装含右端，神经列的构图与右端归一化分开。"
                         "Exact-FE 每次仅在稀疏求解器内恢复一次轴力与反力，独立恢复在计时之外。"
                         "Arm-0/1 的推理不调用物理残差，Arm-1 在训练阶段使用软罚项。"
                         "Arm-2 用逐杆稀疏算子作用与对角预条件，刚度矩阵显式组装、分解、内层直接求解次数均为 0。", "",
                         apdl_text, ""]
    contents += ["[事实] 原始逐案、分母、全链路逐次计时及可复算摘要见 [metrics.json](metrics.json)。"]
    (HERE / "coupling_tradeoff_table.md").write_bytes(("\n".join(contents)+"\n").encode("utf-8"))

    route = metrics["split_route"]
    g = route["arm1_l1_rmse_improvement_vs_arm0"]
    seal = manifest["sealed_mother"]
    pre = metrics["preflight"]["exact_gate"]
    premax = {k: max(row[k] for row in pre.values()) for k in RESIDUALS}
    review_lines = []
    if metrics["post_review"]:
        revision = read_json(HERE / "post_review_revision.json")
        diagnostics = metrics["post_review"]
        old_arm1 = revision["before_l1_gradients"]["Arm-1"]["interior_0.10_central"]["cosine"]
        new_arm1 = metrics["gradient_summary"]["L1"]["Arm-1"]["interior_0.10_central"]["cosine"]
        new_arm2 = metrics["gradient_summary"]["L1"]["Arm-2"]["interior_0.10_central"]["cosine"]
        times = metrics["timings"]["L1_sealed"]
        pair = diagnostics["l1_c06_healthy_arm2_same_weights_single_step_residuals"]
        counts = diagnostics["original_training_schedule_loads"]
        review_lines = [
            "## 两份评审意见复核", "",
            f"[事实] 采纳第二位助理指出的三处缺口。梯度筛选改为对 Exact-FE 原始位移增量应用 P1-A1 底限。"
            f"L1 内点 Arm-1 有效杆数由 {old_arm1['n']} 改为 {new_arm1['n']}，"
            f"中位 cos 从 {num(old_arm1['median'], 6)} 改为 {num(new_arm1['median'], 6)}，分流方向保持一致。"
            "Arm-1 增加零载训练损失与反传测试。"
            f"按原采样代码重建 {counts['train']['count']} 个训练和 {counts['validation']['count']} 个验证输入，零载数均为 0。"
            "本次复评使用原权重和原 L1 文件，新增优化器更新为 0。"
            " [复核清单](post_review_revision.json) · [逐杆证据](metrics.json)", "",
            f"[事实] Exact-FE 计时移除第二次独立轴力和反力恢复，物理门槛的独立复核仍保留。"
            f"L1 含梯度全链中位耗时为 Exact-FE {1000*times['Exact-FE']['median']['full_chain_s']:.3f} ms"
            f"、Arm-2 {1000*times['Arm-2']['median']['full_chain_s']:.3f} ms。"
            "单线程 CPU 单工况上 Exact-FE 更快。批荷载应考虑稀疏分解复用，多损伤候选应纳入适用的低秩更新与迭代基线。"
            " [分项计时](coupling_tradeoff_table.md)", "",
            "[推断] 第一位助理关于训练不足的判断有依据。三臂第 2 轮训练损失均继续下降，现有误差不能代表收敛后的能力。"
            "工单将扩训上限写为两轮，文本未明确把它定义成两次调参运行，本探针按每臂两次完整遍历执行。"
            "L1 同时改变了跨度、拓扑和支承，现有对照无法单独归因训练不足、感受野或支承分布。", "",
            f"[事实] L1 图直径实测 {diagnostics['l1_graph_diameter_hops']} 跳，4 层骨干可传递的局部节点消息最多 4 跳。"
            f"健康态 K_ff 的 2-范数条件数为 {num(diagnostics['l1_healthy_kff_cond_2'])}，"
            f"本步对角预条件在最慢特征方向上的误差保留系数为 "
            f"{diagnostics['l1_healthy_jacobi_slowest_mode_one_step_factor']:.6f}。"
            f"在 L1/C06 健康态，持有同一 Arm-2 权重时，一步修正使自由平衡残差由 "
            f"{num(pair['before']['free_equilibrium'])} 降至 {num(pair['after']['free_equilibrium'])}。"
            f"反力与本构一致性残差在该对照中分别约为 {num(pair['after']['support_reaction'])} 和 "
            f"{num(pair['after']['axial_constitutive'])}。"
            f"修正后的 L1 内点梯度中位 cos 仅 {num(new_arm2['median'], 6)}。"
            "Arm-2 的分流标签给出复验顺序，当前架构的梯度仍未达标。 [同权重诊断](metrics.json)", "",
            "[推断] 由位移直接派生轴力与反力可满足本构和反力一致性，仍需对 Exact-FE 核对轴力、反力和位移精度。"
            "κ² 对应平方残差在位移空间的 Hessian。当前 Arm-1 用未平方范数，不能把 κ² 直接归为本轮误差的成因。"
            "势能耦合、受控步数的 PCG、多尺度消息和隐式伴随可供后续工单对照。"
            "隐式伴随的内存独立于展开步数，梯度精度仍取决于原问题与伴随方程的求解精度。", "",
        ]
    lines = [
        "# P1-A4 物理耦合轻量快筛", "",
        "## 单种子分流", "",
        f"[事实] {ROUTES[route['decision']]}。L1 的 Arm-1 逐杆 10% 内点梯度中位 cos 为 "
        f"{num(route['arm1_l1_interior_gradient_cos'], 6)}。相对 Arm-0，L1 位移及轴力 RMSE 改善率"
        f"分别为 {g['displacement']:+.2%}、{g['axial']:+.2%}。"
        f"三臂中性检查 {route['neutral_pass_count']}/{route['neutral_check_count']} 项落入预设差距界。"
        "改善率按 1−RMSE₁/RMSE₀ 计算。 [逐项对照](coupling_tradeoff_table.md)", "",
        "[推断] 分流采用单个外推母几何上的工程门槛，要求两项 L1 RMSE 各降低至少 5%。"
        "先验中性出口用 5% 相对差，cos 用 0.05 绝对差。其余先检查工单中 cos < 0.90 或 L1 改善不足的分流，"
        "然后按 0.95 区分过渡与双强。单个母几何与单个随机种子的结果只用于拟定后续复验优先级。", "",
        "## 物理前置与几何隔离", "",
        f"[事实] 训练前在独立平面三角桁架和 4 个 3D 验证母几何的 C06 上检查 Exact-FE。"
        f"按约束位移、自由平衡、支反力、杆件本构排序，最大值为 "
        f"{' / '.join(num(premax[key]) for key in RESIDUALS)}，均 ≤ 1e-10。"
        "训练标签及解封后的 L0/L1 全部工况在用于神经计算前逐例通过同一门槛。"
        f"重算归档 C06 的支反力相对差为 {num(apdl['checks']['reaction']['relative_l2'])}。"
        "2D/3D 新几何由稀疏 FE 及独立逐杆力恢复核验，APDL 对账范围为归档 grid_625/C06。"
        " [前置检查](preflight.json) · [机器记录](metrics.json)", "",
        f"[事实] L0 使用 20 个训练母几何、4 个验证母几何。L1 用独立种子 {manifest['independent_seed']} "
        f"生成一个 7×5 双坡错层异形承托网架（{seal['node_count']} 节点、{seal['member_count']} 杆）。"
        f"其平面参数为 {' × '.join(f'{x:.2f}' for x in seal['plan_axes_m'])} m，采用下弦支承。"
        "封存前校验几何与荷载基指纹，并用节点数和杆件数证明与各分区及归档几何非同构。"
        "每个训练子进程只读 L0 数据。三个权重的哈希冻结后，评测进程验证并读取 L1。"
        " [外推封存清单](sealed_extrap_manifest.json) · [权重冻结清单](frozen_checkpoints.json)", "",
        "## 单预算与可微物理形式", "",
        "[事实] 三臂共用初始化种子 642031、4 层 32 通道的边条件消息传递、相同批顺序和 Adam 配置。"
        "每臂两轮，每轮 240 次更新，每轮遍历 1,920 个训练工况。验证集只记损失，最终轮直接冻结。"
        "输入为归一化节点力、支座掩码、节点度、无量纲长度及刚度、损失比和边方向相对荷载／支承坐标轴的方向余弦。"
        "三臂位移、轴力及反力均乘回荷载范数，训练后双倍载与零载测试逐项通过。"
        "Arm-1 自由 DOF 平衡罚权为 0.1。Arm-2 用一次阻尼为 1/6 的 Jacobi 预条件 Richardson 修正，"
        "由同一位移增量恢复轴力和反力增量。此增量构造维持原预测的本构与反力一致性偏差，"
        "自由平衡残差可以变化。 [实现](coupling_ablation_probe.py)", "",
        "[事实] 静力数据只施加单杆模量损失，固定外载。梯度以 C06 为基准，逐杆改变一个损失分量。"
        "Exact-FE 用稀疏分解与秩一刚度变化求解析切线，神经臂对所有杆逐一做健康点右差分及 10% 内点中心差分，"
        "每母几何另抽三杆用自动微分对账。沿用 P1-A1 的数值底限、目标筛选和 cos/幅值计算。"
        "有载健康偏置为零损失输入下相对 Exact-FE 的位移误差，零载输出另由测试验证。"
        " [逐杆指标](metrics.json) · [P1-A1 口径](../p1_a1_sensitivity/verify_sensitivity_clean.py)", "",
        *review_lines,
        "## 全链路计时与验收", "",
        apdl_text, "",
        "[事实] 同工况、同 CPU 单线程 FP64 下比较冷组装/构图到完整梯度的链路。"
        "一张 GPU 上的 FP32 训练耗时与 CUDA 峰值另列，参数量和全链路分项见 [四臂表](coupling_tradeoff_table.md)。", "",
        f"[事实] 指定 truss Python {metrics['environment']['python_version']}，清除 PYTHONUTF8 并锁定单线程。"
        f"{result['tests']} 项 pytest 全部通过（{metrics['pytest']['wall_s']:.2f} s）。"
        "从仓库根目录调用 `run_p1_a4.ps1 -Stage Tests` 时使用下方入口的完整相对路径，脚本会设置六项线程环境变量。"
        "`-Stage Recheck` 使用冻结权重重评、运行测试并重生成报告。"
        " [验收测试](tests/test_p1_a4.py) · [JUnit](test_results.xml) · [执行入口](run_p1_a4.ps1)", "",
        "[待确认] 新母几何上无独立 APDL 结果，C06 单工况的 APDL 进程级端到端墙时无独立记录。"
        "多随机种子、跨多个外推母几何的变异范围仍待复验。", "",
    ]
    (HERE / "report.md").write_bytes(("\n".join(lines)+"\n").encode("utf-8"))


if __name__ == "__main__":
    main()
