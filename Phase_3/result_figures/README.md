# Phase 3 示例图

两张图使用 Phase 3 的**数值开发记录**。T04-A 和 T04-B 沿用同一批 30 张母图，母图是重抽样单位。

## 测点与有效前三覆盖

![几何测点比例从 1% 增至全点时，有效前三由 0/360 增至 40/360](sensor_coverage.png)

T04-A 用 A0 双载位移差分，比较几何分散布局的六个名义测点档。每档使用相同的 360 个损伤案例，10% 和 25% 刚度折减各 180 例。有效前三要求已报警、最多给出三个候选且包含真杆。未报警、拒答和漏筛均计入分母。横轴是六个档位，按类别等距排列。误差线为原表 95% 母图重抽区间。全点位移覆盖率为 11.11%，本轮各档均未达到研究设定的定位与误警联合目标。[矢量 PDF](sensor_coverage.pdf)

## 三折开发校准的健康误警

![F1、C1、C2 报警率分别为 1.67%、10.00% 和 2.50%，汇总为 4.72%](false_alarm_by_family.png)

T04-B 的 `geo10` 冻结方案在原 30 张开发图上轮换拟合、定阈和评价。各结构族有 10 张母图和 120 个健康案例。合并结果为 17/360（4.72%），95% 母图重抽区间为 2.50%–7.22%，跨越图中 5% 目标线。结构族分列只显示点估计。该结果适用于原开发三折，独立新图的报警和路由仍待验证。[矢量 PDF](false_alarm_by_family.pdf)

## 重绘与数据来源

从仓库根目录运行以下命令。默认生成 300 dpi PNG 和矢量 PDF，添加 `--svg` 可输出可编辑 SVG。

```bash
python -m pip install "matplotlib==3.10.9"
python -B Phase_3/result_figures/plot_phase3.py
```

[figure_data.csv](figure_data.csv) 含 10 行汇总，区间列使用比例单位。持有本地原始归档时，给绘图命令添加 `--stage Phase_3/stage_1` 可重提取汇总。测点曲线取 T04-A `results.csv` 中 A0、主档和几何布局的六行。误警分族来自 T04-B `cases.csv` 的 `geo10` 健康行，汇总区间来自冻结方案的 `results.csv`。

阶段结论见 [K4a 测点判定](../stage_1/T04-A_Review_KR/decision.md)和 [K4b 开发校准判定](../stage_1/T04-B_Review_KR/decision.md)。
