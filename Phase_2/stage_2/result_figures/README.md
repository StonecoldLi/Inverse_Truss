# Phase 2 结果图

图表使用冻结的 Phase 2 汇总结果，供对照正演精度、泛化范围与求解成本。独立样本单位是母几何组。图上的误差指标 E 等权汇总自由位移、杆件轴力与约束反力的相对 L₂ 误差。

## 尺度与正演误差

![0a-P 在五个尺度档的误差折线，S4 和 S5 为训练尺度外推](scale_error.png)

0a-P 在 40 个未见母几何组上各用 30 个模板荷载，三个种子先按母几何组汇总。五个尺度档依次有 7、7、8、9、9 个母几何组。色块标出训练尺度之外的 S4–S5，折线连接尺度档汇总值。误差线为原表 95% 分层自助区间。[矢量 PDF](scale_error.pdf)

## 荷载泛化

![相同 0a-P 权重在 A、C、D 场景的相对误差为 15.14%、71.44%、102.94%](load_generalization.png)

A 是 40 个新几何的模板荷载测试。C 和 D 分别在 9 个已知、40 个未见几何上各施加一条独立竖向集中力。A 和 D 复用同一批母几何组。误差线为 A 和 D 的 95% 分层自助区间，C 只显示点估计。图中结论对应这一类集中力。[矢量 PDF](load_generalization.pdf)

## 物理罚项对照

![相对 0b-P，平衡残差罚项增加 19.36 个百分点，势能罚项减少 2.84 个百分点](physics_penalties.png)

在 A 场景的同一批 40 个母几何组上，以 0b-P 为基线比较 1a-P 平衡残差罚项与 1b-P 势能罚项。差值为方法 E 减基线 E，单位为百分点。误差线是 2,000 次按几何族与尺度分层、整母几何组配对重抽得到的 95% 区间。[矢量 PDF](physics_penalties.pdf)

## 定容差 PCG 开发计时

![同容差开发计时，零初值 Classic-PCG 用时 70.02 秒，神经热启动 Arm-2 用时 87.45 秒](pcg_timing.png)

在 CPU 上以相同的相对容差 10⁻⁶ 比较累计前向耗时。每种方法处理 320 次请求和 4,960 个右端项，耗时包括初始化和响应恢复。[矢量 PDF](pcg_timing.pdf)

## 重绘与数据来源

使用 Python 3.10 和 Matplotlib。从仓库根目录运行以下命令，输出 300 dpi PNG 和矢量 PDF。添加 `--svg` 可额外导出可编辑 SVG。

```bash
python -m pip install "matplotlib==3.10.9"
python -B Phase_2/stage_2/result_figures/plot_phase2.py
```

[figure_data.csv](figure_data.csv) 保存 12 行图表汇总。尺度和荷载误差来自 A–D 汇总，罚项差值来自配对重抽表，计时来自开发集累计前向计时表。持有本地原始汇总时，可用 `--tables Phase_2/stage_2/04/tables` 重新提取。三份源表分别为 `ABCD.csv`、`paired.csv` 和 `cost_totals.csv`。

研究条件和边界见 [Phase 2 总评](../phase2_overview_20261216.md)与 [Gate 2 技术交接](../05/GATE2.md)。
