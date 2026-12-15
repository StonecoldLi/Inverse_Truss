"""Render the P1-A2 experiment report from the measured results."""

CHANNELS = {"displacement": "纯位移", "joint": "位移＋频率"}

METRICS = {
    "heldout_false_alarm": "健康误警", "heldout_rejection_all": "整体拒答",
    "heldout_alarm_subthreshold_loss": "非零未超阈损失误警",
    "heldout_rejection_healthy": "健康拒答", "heldout_rejection_damaged": "超阈事件拒答",
    "heldout_detection_power": "超阈事件报警", "structure_brier": "结构超阈事件 Brier",
    "edge_brier": "逐杆超阈事件 Brier 均值", "true_member_95_interval_coverage": "真损伤杆 95% 区间覆盖",
    "true_region_95_interval_coverage": "真损伤分区 95% 区间覆盖",
    "effective_top3": "含拒答 Top-3 覆盖", "effective_top5": "含拒答 Top-5 覆盖",
    "raw_top3": "原始 Top-3 覆盖", "raw_top5": "原始 Top-5 覆盖",
}


def frac(item):
    if not item["N"]:
        return "0/0 [—]"
    lo, hi = item["interval_95"]
    return f'{item["successes"]}/{item["N"]} [{lo:.1%}, {hi:.1%}]'


def metric_cell(item, form):
    if not item["N"]:
        return "— | —"
    lo, hi = item["interval_95"]
    return f'{item["value"]:{form}} | [{lo:{form}}, {hi:{form}}]'


def answer_table(summary):
    result = []
    for channel, values in summary.items():
        result.extend([f"## 2D {CHANNELS[channel]}公平重评", "",
            "| 方法 | k | 受损 N | 原始杆件召回 | 含拒答杆件召回 | 含拒答全杆命中 | 含拒答全区命中 | 真损伤杆 MAE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for method, budgets in values["methods"].items():
            for k, rollup in budgets.items():
                m = rollup["all"]
                result.append(f'| {method} | {k} | {m["N"]} | {m["raw_topk_recall"]:.1%} | '
                              f'{m["effective_topk_recall"]:.1%} | {m["effective_all_targets"]:.1%} | '
                              f'{m["effective_all_regions"]:.1%} | {m["ungated_true_member_mae"]:.4f} |')
        result.append("")
    result.extend([
        "## 2D 按物理可观性分层的定位结果", "",
        "| 通道 | 方法 | k | 可定位 | 弱敏 | 不可观 |",
        "| --- | --- | ---: | --- | --- | --- |",
    ])
    for channel, values in summary.items():
        for method, budgets in values["methods"].items():
            for k, rollup in budgets.items():
                cells = []
                for label in ("observable", "weakly_identifiable", "unobservable_reject"):
                    m = rollup[label]
                    cells.append(f'{m["effective_topk_recall"]:.1%}（N={m["N"]}）' if m["N"] else "—（N=0）")
                result.append(f'| {CHANNELS[channel]} | {method} | {k} | {" | ".join(cells)} |')
    result.extend(["", "各单元格为含拒答的杆件召回及受损案数。", ""])
    return "\n".join(result)


def render(metrics, rows):
    data = metrics["2d"]
    n = metrics["split_counts"]
    counts = "／".join(str(n[k]) for k in ("0", "1", "2", "3"))
    full = data["checkpoints"]["usrp_gnn"]["training_cases"]
    probe = data["checkpoints"]["usrp_gnn_disponly"]["training_cases"]
    lines = [
        "# P1-A2 执行报告", "", "2026-11-30 ｜ Executor（Sol）｜ Phase 1 V2.0 复核修订", "",
        "## 两份复核意见的核验", "",
        "[事实] 助理一对 2D 划分、纯位移禁频、旧案回归和 FE 导数的核验可复现。"
        "助理二对 3D 阈值以下先验缺口和单机制异杆比较的两项反例均可复现，本轮据此修订。"
        "[原复核意见](../../P1-A2_P1-A3.md) · [回归与数值验证](metrics.json)", "",
        "[推断] 代理优化在 2D 的召回差距与 P1-A1 的导数诊断一致。"
        "筛杆签名、正演误差和优化也同时发生变化，整条管线的排序差距不足以单独量化导数失真的因果贡献。"
        "[P1-A1 诊断](../p1_a1_sensitivity/report.md) · [2D 对照](metrics.json)", "",
        "## 2D 母几何隔离与变化检测", "",
        f"[事实] 从 228 个 interpolation.test 母几何中整组剔除旧 6 案所属几何，冻结 24 个健康校准母几何"
        f"和 24 个评估母几何，每角色每拓扑 4 个。评估组 {sum(n.values())} 案，健康／单／双／三损伤为 {counts}。"
        "校准与评估相互隔离。与 full、probe30 两套 train/val 的案例号、母几何键和几何支承指纹交集均为 0。"
        "此前已发布部分检查点在完整 interpolation.test 的汇总结果，本次冻结子队列共享该归档 test 母库。"
        "[划分](frozen_2d_splits.json) · [既有测试索引](../../../stage_2/paper_evidence_index.md)", "",
        "[事实] P1-A1 复原的确定性标签捷径依赖 APDL 生成元数据。在线入口没有这些字段。"
        "[P1-A1 记录](../p1_a1_sensitivity/report.md)", "",
        "[事实] 同一 2D 案例各方法共享配对健康参考和当期位移噪声。位移 σ 是健康自由位移 RMS 的 0.5%，"
        "频率 σ 是 0.001 对数频率。报警用白化投影后最大的正向标准化匹配得分，阈值为健康校准组的 95% 次序统计量。"
        "拒答由观测得分与冻结阈值决定，真值标签随后用于离线评分。[机器记录](metrics.json)", "",
        "| 通道 | 健康误警与 95% 区间 | 受损报警与 95% 区间 | 离线可定位／弱敏／不可观 | 离线可分区 | 秩／杆数中位数 | 满秩母几何 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for channel, v in data["summary"].items():
        o = v["offline_counts"]
        tiers = "／".join(str(o.get(k, 0)) for k in ("observable", "weakly_identifiable", "unobservable_reject"))
        lines.append(f'| {CHANNELS[channel]} | {frac(v["health_false_alarm"])} | {frac(v["damage_detection"])} | '
                     f'{tiers} | {v["sparse_region_offline_n"]} | {v["rank_median"]:g}／{v["member_count_median"]:g} | '
                     f'{v["full_rank_geometries"]}/24 |')
    if metrics["timing_seconds"].get("2d_reused_after_review"):
        lines.extend(["[事实] 本轮 3D 修订复用已核验的 2D 逐案重评和冻结划分，复查了原资产哈希。"
                      "[复用和耗时记录](metrics.json)", ""])
    lines.extend([
        "",
        "[事实] 2D 健康误警区间采用 Wilson，受损报警区间按拓扑分层重抽母几何，每次保留几何内全部受损变体。"
        "[汇总记录](metrics.json)", "",
        "[事实] 检测距离采用相对健康态的白化投影差。干扰方向为共同荷载倍率与共同支座柔化，后者用中位杆件"
        "轴向刚度的 10,000 倍作为支承弹簧刚度。稀疏间距使用健康雅可比的有界异杆替换，保持其他损伤固定。"
        "2D 分区按杆件中点分三段水平跨度。检测与间距使用三个噪声单位为离线阈值。连续恢复有效秩计入 15%"
        " 参数扰动能产生至少一个噪声单位的奇异方向。[分级实现](screen_observability.py)", "",
        answer_table(data["summary"]), "",
        f"[事实] usrp_gnn_disponly 和 paired_joint_probe30 各用 {probe:,} 个训练案，"
        f"usrp_gnn 和 forward_gnn_fw20 各用 {full:,} 个。纯位移 FE 与代理各用自己的位移签名筛杆并热启动，"
        "分别采用健康雅可比及 15% 单杆右割线。纯位移入口、优化和初始化均无频率字段或频率头调用。"
        "历史 forward_gnn_fw20 训练对共享编码器施加了两种输出监督。固定 k 为 3 或 5，损伤数只用于离线统计。"
        "含拒答召回将受损拒答计为漏识，真损伤杆 MAE 不受门控。机器记录含逐物理层、逐损伤数及优化收敛计数。"
        "[公平重评代码](fair_rebenchmark_2d.py) · [逐案记录](metrics.json)", "",
        "## 旧 6 案回归", "",
    ])
    old = metrics["old_6_offline_regression"]["10680"]
    lines.extend([
        f"[事实] 010680 的 37 号杆原静载归档位移差 L₂ 为 {old['original_static']['raw_original_static_l2_m']:.3g} m。"
        "补充的水平静载分布在各自由 X 向节点，范数与归档荷载相同。旧 6 案只进入回归。"
        "[逐案回归](metrics.json)", "",
        "| 010680 观测条件 | 检测 SNR | 最近异杆间距 | 离线分级 |",
        "| --- | ---: | ---: | --- |",
    ])
    for key, title in (("original_static", "原静载"), ("plus_independent_load", "原静载＋独立水平载"),
                       ("plus_modes", "原静载＋前 8 阶频率")):
        r = old[key]
        lines.append(f'| {title} | {r["T_det"]:.4g} | {r["delta_sep_member"]:.4g} | {r["offline_tier"]} |')
    p = metrics["3d"]["gr1_01"]["near_collision"]
    fmt = lambda values: "／".join(f"{x:.6f}" for x in values)
    lines.extend([
        "", "## 3D 近碰撞杆与精确网格", "",
        f"[事实] gr1_01 在节点 {p['node_id']} 的单个 Z 向静位移读数上，杆 {p['members'][0]}、"
        f"{p['members'][1]} 的 FE 响应在严重度 {fmt(p['matched_severity'])} 处重合。"
        f"该受控闭集固定荷载和支承，比较健康与两杆截面损失，位移 σ 为 {p['sigma_m']:.3g} m。"
        f"按健康／第一杆／第二杆顺序，截断 Laplace 权重为 {fmt(p['mixture_weights_H0_member1_member2'])}，"
        f"16,001 点每杆精确 FE 网格权重为 {fmt(p['grid_weights_H0_member1_member2'])}，"
        f"最大偏差 {p['maximum_weight_error']:.3g}。[精确网格对照](metrics.json)", "",
        "## 3D 损失先验与超阈事件", "",
        "[事实] 两结构各在 50% 自由节点 XYZ、三荷载、前八阶频率和归一振型、1% 噪声下运行。"
        "同一结构的 120 个健康校准事件和 160 个留出事件使用独立随机流。固定先验赋健康 0.5 概率，"
        "有损状态均匀抽取单杆、两种机制以及 0 至 0.8 的连续严重度。超阈事件为 d > 0.05。"
        "每个候选在阈值两侧分别作截断 Laplace 积分，局部近似不稳定时回退数值积分。"
        "逐杆、分区及结构事件概率均由超阈段的后验质量得到，严重度区间纳入零点质量和阈值以下的连续质量。"
        "五根候选通过全严重度支持上的白化投影切线预筛。"
        "[后验与逐案记录](metrics.json)", "",
        "## 3D 健康阈值冻结与留出评估", "",
        "[事实] 修订后使用新种子。报警规则预设 P(d > 0.05 | y) 必须超过 0.5，"
        "同时超过独立健康组的 95% 次序统计量，定位还须通过同组冻结的逐杆概率阈值。"
        "留出评分以真实 d > 0.05 为超阈标签，Brier 使用超阈后验概率。"
        "Top-3/5 在真值超阈事件上计算，严重度区间覆盖使用所有非零损失事件。"
        "[分母和阈值](metrics.json)", "",
    ])
    for name, r in metrics["3d"].items():
        t = r["thresholds"]
        p5 = "在 5% 以内" if r["heldout_false_alarm_point_pass"] else "高于 5%"
        ci5 = "在 5% 以内" if r["heldout_false_alarm_ci_upper_pass"] else "高于 5%"
        lines.extend([
            f"### {name}", "",
            f"[事实] 固定先验留出组含健康 {r['holdout_counts']['healthy']}、非零未超阈 "
            f"{r['holdout_counts']['subthreshold_loss']}、超阈 {r['holdout_counts']['exceeds_threshold']} 例。",
            f"校准组报警 {r['calibration_alarm_count']}/120，冻结对数赔率阈值 {t['alarm_log_odds']:.5g}，"
            f"健康次序统计量 {t['health_log_odds_order_statistic']:.5g}，"
            f"最大逐杆概率阈值 {t['location_probability']:.5g}。留出误警点估计{p5}，95% 区间上界{ci5}。"
            "比例采用 Wilson 区间，Brier 采用按抽样事件重采样 4,000 次的百分位区间。"
            "[留出估计](metrics.json)", "",
            "| 指标 | N | 估计 | 95% 抽样区间 |", "| --- | ---: | ---: | --- |",
        ])
        for key, label in METRICS.items():
            m = r["test_metrics"][key]
            form = ".5f" if "brier" in key else ".1%"
            lines.append(f'| {label} | {m["N"]} | {metric_cell(m, form)} |')
        lines.append("")
        diagnostics = r["coverage_diagnostics"]
        lines.extend([
            f"[事实] 在全部非零损失留出事件中，真杆未进入前五候选为 "
            f"{frac(diagnostics['omitted_true_member'])}。"
            f"真杆进入前五后，杆件严重度区间覆盖为 "
            f"{frac(diagnostics['true_member_coverage_when_retained'])}。"
            "方括号为 95% Wilson 抽样区间。[候选与覆盖明细](metrics.json)", "",
        ])
    review = metrics["3d"]["gr1_01"]["review_noiseless_fixture"]
    reviewed_rod = next(prob for rod, prob in review["members"].items() if int(rod) == review["truth_member"])
    lines.extend([
        "## 3D 5% 阈值独立压力测试", "",
        f"[事实] gr1_01 的 59 号杆 4% 截面损失无噪声复现中，旧模型给该杆的超阈概率为 0.999993。"
        f"修订后该杆超阈概率 {reviewed_rod['probability_exceeds_threshold']:.4g}，"
        f"结构超阈概率 {review['p_exceeds_threshold']:.4g}，非零未超阈后验概率 "
        f"{review['p_subthreshold_nonzero_loss']:.4g}，线上状态为{'报警' if review['alarm'] else '未报警'}。"
        "[无噪声回归](metrics.json)", "",
        "[事实] 各结构另用独立随机流生成 120 个边界事件。2%、4%、5%、6%、8% 各 24 例，截面和模量机制各占一半。"
        "5% 等值属于超阈事件的阴性组。下表的报警率、平均超阈概率和结构 Brier 均含 95% 抽样区间，"
        "使用与固定先验留出一致的冻结阈值。[逐例边界记录](metrics.json)", "",
        "| 结构 | 真值损失 | N | 报警率 | 95% 区间 | 平均超阈概率 | 95% 区间 | 结构 Brier | 95% 区间 |",
        "| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | --- |",
    ])
    for name, result in metrics["3d"].items():
        for band in result["boundary_holdout"]["summary_by_depth"]:
            lines.append(f'| {name} | {band["truth_depth"]:.0%} | {band["alarm_rate"]["N"]} | '
                         f'{metric_cell(band["alarm_rate"], ".1%")} | '
                         f'{metric_cell(band["mean_event_probability"], ".1%")} | '
                         f'{metric_cell(band["structure_brier"], ".5f")} |')

    applicable = [r for r in rows if r["status"] == "evaluated"]
    count_drops = lambda name: sum(int(r[f"n_sparse_{name}_same_mechanism"]) - int(r[f"n_sparse_{name}"])
                                   for r in applicable)
    fixture = metrics["3d"]["airport_roof"]["mechanism_review_fixture"]
    lines.extend([
        "", "[推断] 两个结构的严重度区间均有欠覆盖。即使真杆进入候选集，仍有漏覆盖。"
        "阈值附近的漏报和误报与健康样本误警率刻画不同事件。"
        "抽样区间描述同一母几何内的合成事件波动，单测点的两候选平衡对应已知荷载和支承的受控闭集。"
        "[留出记录](metrics.json)", "",
        "## 3D 仿真完备性", "",
        f"[事实] 扫描 {len(rows)} 个结构和观测条件组合。每行记录自由节点分母、整数测点数量、"
        "全局 XYZ 中实际自由轴向、布点、荷载以及相对和绝对噪声。节点数采用最近整数，使用健康几何上嵌套的最大最小"
        "距离布点。gr1_01 的 1% 档均标为 not_implementable。纯模态实际静力荷载数为 0。"
        "每档使用 7 个归档损伤组合及其等 EA 模量重放，共 14 例精确 FE 响应。检测用精确差分，"
        "异杆和分区间距对截面、模量两类有界单杆替换取最小值。有效秩与稀疏定位独立记账。"
        "[完备性表](completeness_curve.csv)", "",
        f"[事实] airport_roof 在四测点、2% 噪声的纯模态档，53 号杆 15% 模量损失的最近异杆间距由 "
        f"{fixture['same_mechanism']['delta_sep_member']:.3f} 降至 "
        f"{fixture['unknown_mechanism']['delta_sep_member']:.3f}，竞争对手为 52 号截面损失杆，分级下调至弱可辨识。"
        f"遍历 {len(applicable)} 个可实现条件，跨机制竞争使杆件和分区定位分别减少 "
        f"{count_drops('member')} 与 {count_drops('region')} 个条件内案例。"
        "纯模态的一载和三载名义档对应相同读数，两档均计入条件汇总。"
        "[同机制对照列](completeness_curve.csv) · [反例](metrics.json)", "",
        "| 结构 | 名义比率 | 测点／自由节点 | 纯静位移 | 纯模态 | 动静联合 |",
        "| --- | ---: | ---: | --- | --- | --- |",
    ])
    for name in metrics["3d"]:
        for rate in (100, 50, 25, 10, 5, 1):
            subset = [r for r in rows if r["structure"] == name and r["nominal_rate_pct"] == rate
                      and r["relative_noise"] == .01 and r["static_loads_design"] == 3]
            show = ["—" if r["status"] != "evaluated" else
                    f'{r["n_detectable"]}／{r["n_sparse_member"]}／{r["n_sparse_region"]}' for r in subset]
            lines.append(f'| {name} | {rate}% | {subset[0]["sensor_count"]}／{subset[0]["free_node_denominator"]} | '
                         f'{" | ".join(show)} |')
    a = [c for r in metrics["3d_derivative_checks"].values() for c in r.values()]
    lines.extend([
        "",
        "[事实] 上表为 1% 噪声与三荷载设计，单元格为可检测／可定位杆／可定位分区的案例数，每档分母 14。"
        "模型振型在当前测量轴向上归一并与健康符号对齐，精确候选按健康质量内积匹配低阶模态。"
        "本次不同工况的定位结果给出各自的测点率边界，未确定跨噪声、荷载和通道的统一临界率。"
        "[工况与有效秩](completeness_curve.csv) · [逐难例](metrics.json)", "",
        "## 数值验证与复现", "",
        f"[事实] 两结构两机制的静力解析切线与中心差分最大相对误差 {max(c['static_relative_error'] for c in a):.3g}，"
        f"单重模态为 {max(max(c['modal_relative_errors']) for c in a):.3g}。"
        "弱方向模态用两侧独立特征求解及中心模态投影恢复增量，以减小特征值直接相减的消差。"
        "两种差分误差均可在机器记录中核对。归档 APDL 的 16 个案例均检查三荷载位移和前八阶频率。"
        "SciPy 1.15.3 位于本探针的 vendor 目录，使用指定 truss Python。"
        "[验证与耗时](metrics.json) · [测试](tests/test_p1_a2.py)", "",
        "~~~powershell",
        "Remove-Item Env:PYTHONUTF8 -ErrorAction SilentlyContinue",
        "$env:OMP_NUM_THREADS='1'",
        "$env:OPENBLAS_NUM_THREADS='1'",
        "& 'D:/anaconda/envs/truss/python.exe' -B './Phase_1/probes/p1_a2_identifiability_prob/run_p1_a2.py'",
        "& 'D:/anaconda/envs/truss/python.exe' -B -m pytest -q -p no:cacheprovider './Phase_1/probes/p1_a2_identifiability_prob/tests/test_p1_a2.py'",
        "~~~", "",
    ])
    return "\n".join(lines)
