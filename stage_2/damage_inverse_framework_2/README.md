# 二维桁架损伤概率反演框架 v2

本框架读取 `../test_1/dataset_v2/case_*` 中的 ANSYS 输出；不读取或复用旧版 `test_3` 的模型权重、分组和划分。目标不是只给每根杆件一个二值标签或一个“精确损伤值”，而是输出其截面损失比例的离散概率分布。

## 问题定义

对每根物理杆件输出 `p_state_0.00, p_state_0.05, …, p_state_0.50`，对应无损伤和 v2 数据中 7 档截面损失比例。`p_damage = 1 - p_state_0.00`；`expected_damage`、标准差与 5/50/95 分位数只是这个分布的摘要。多损伤情况是多根杆件各自给出边缘分布，并非对“所有杆件联合组合”建模；不同杆件的不确定性可能相关，不能把边缘概率简单相乘成结构联合概率。

输入为二维节点坐标、约束、载荷、相同几何组的健康基准响应及当前频率/位移观测。直接反演模型绝不把当前 `area`、`E`、`damage_ratio`、`damage_type`、`axial_force` 或 `damage_label.txt` 作为输入特征。标签和真实值只用于监督训练、测试及可选的真值导出。当前数据来自同一 APDL 生成器，预测概率仅在这一模拟分布内可讨论校准，不能直接当作真实桥梁的可靠度。

参考 `../References/Toward Reusable Surrogate Models Graph-Based Transfer Learning on Trusses.pdf` 的图表示与跨拓扑代理建模思想。该文核心任务是从几何、约束和载荷预测位移的**前向代理**；这里的概率反演、状态分布、校准及前向代理搜索是针对本数据的扩展，**不是该论文原有算法的复现**。

另参考 `../References/Phy-GCN A physics-constrained graph convolutional network incorporating structural dynamic response features for structural damage indentification and localization.pdf` 对动力响应物理特征与稀疏传感器的讨论，以及 `../References/Structural damage detection framework based on graph convolutional network directly using vibration data.pdf` 的图模型损伤定位思路。但这两篇分别使用加速度/时序振动等信息，而本批文件只有静态位移与频率摘要，故本代码并未声称复现其方法或物理约束。

## 三条比较路线

| 方法 | 配置/命令 | 作用 | 概率解释 |
| --- | --- | --- | --- |
| 图消息传递 + 8 类分布 | `distribution_gnn.json` | 主模型，利用相邻杆件及整体频率 | 验证集温度校准后的监督概率 |
| 无消息传递的边 MLP + 同一分布 | `distribution_mlp.json` | 结构消融基线，判断图传播是否确实有益 | 同上 |
| 前向图代理 + 反演优化 | `forward_gnn.json` 与 `surrogate_invert` | 学习损伤场→响应，再反推多杆损伤状态 | **未经校准的优化可信度**，只有指定代理误差/先验并验证校准后才可称后验概率 |

额外的 `distribution_gnn_robust.json` 在训练时模拟部分传感器与测量噪声，用于鲁棒性实验，不应与全观测模型在不同观测条件下直接比较。

直接模型的主要损失是 8 类 NLL（严格概率评分）和 Brier；另加小权重排序项提升稀疏损伤定位。最佳权重依据验证 NLL 而非训练损失保存，然后仅在验证集上拟合温度参数。测试集完全不参与训练、模型选择或校准。报告 `state_nll`、`state_brier`、`damage_average_precision`、`damage_auroc`、`damage_ece_10bin`、损伤程度误差和区间覆盖；固定阈值 F1 只作辅助。

## 在 VS Code PowerShell 终端使用

以下命令从工作区根目录（同时含 `test_1` 和 `damage_inverse_framework_2` 的目录）运行。你已有 `truss` 环境和 PyTorch/PyG，可只安装本地包，不重装依赖：

```powershell
conda activate truss
python -m pip install -e .\damage_inverse_framework_2 --no-deps
python -c "import torch, torch_geometric, truss_inverse2; print(torch.__version__, torch_geometric.__version__)"
python -m unittest discover -s .\damage_inverse_framework_2\tests -v
```

若已有 `splits/*.json`，不必重新生成；换一批数据时必须重建分组划分，不能沿用旧数据的 case ID。

```powershell
python -m truss_inverse2.cli.audit_data .\test_1\dataset_v2 --deep --output .\damage_inverse_framework_2\audit_report.json
python -m truss_inverse2.cli.make_splits .\test_1\dataset_v2 .\damage_inverse_framework_2\splits
```

先比较主模型和 MLP。下面是**正式训练命令**，不会在安装或测试时自动执行：

```powershell
python -m truss_inverse2.cli.train --config .\damage_inverse_framework_2\configs\distribution_gnn.json
python -m truss_inverse2.cli.train --config .\damage_inverse_framework_2\configs\distribution_mlp.json
python -m truss_inverse2.cli.evaluate --checkpoint .\damage_inverse_framework_2\runs\distribution_gnn\best.pt --dataset-root .\test_1\dataset_v2 --split .\damage_inverse_framework_2\splits\interpolation.json --partition test --output .\damage_inverse_framework_2\runs\distribution_gnn\test_metrics.json
python -m truss_inverse2.cli.evaluate --checkpoint .\damage_inverse_framework_2\runs\distribution_mlp\best.pt --dataset-root .\test_1\dataset_v2 --split .\damage_inverse_framework_2\splits\interpolation.json --partition test --output .\damage_inverse_framework_2\runs\distribution_mlp\test_metrics.json
```

对某个工况输出每根杆件的完整分布：

```powershell
python -m truss_inverse2.cli.predict --checkpoint .\damage_inverse_framework_2\runs\distribution_gnn\best.pt --dataset-root .\test_1\dataset_v2 --case-id 7 --output .\damage_inverse_framework_2\runs\distribution_gnn\case_000007_distribution.csv --include-truth
```

`--include-truth` 只用于 ANSYS 测试集人工核对；真实推断时不加。`best.pt` 保存模型、训练配置、维度、完整 history 和验证集温度；同目录 `history.json` 便于画训练/验证曲线。不要直接拿旧版 `damage_inverse_framework/runs/*.pt` 加载，本框架的特征和输出维度已经改变。

### 前向代理路线

```powershell
python -m truss_inverse2.cli.train --config .\damage_inverse_framework_2\configs\forward_gnn.json
python -m truss_inverse2.cli.evaluate_forward --checkpoint .\damage_inverse_framework_2\runs\forward_gnn\best.pt --dataset-root .\test_1\dataset_v2 --split .\damage_inverse_framework_2\splits\interpolation.json --partition val --output .\damage_inverse_framework_2\runs\forward_gnn\val_metrics.json
```

只有当验证集前向代理误差足够低，才进行代理反演。下面两个 `sigma` 应根据 `evaluate_forward` 的验证残差（同一归一化单位）设置，示例数字**不是已拟合结果**：

```powershell
python -m truss_inverse2.cli.surrogate_invert --checkpoint .\damage_inverse_framework_2\runs\forward_gnn\best.pt --dataset-root .\test_1\dataset_v2 --case-id 7 --output .\damage_inverse_framework_2\runs\forward_gnn\case_000007_surrogate.csv --displacement-sigma 0.02 --log-frequency-sigma 0.01 --include-truth
```

可用 `python -m truss_inverse2.cli.evaluate_surrogate --help` 在同一测试划分上计算代理反演指标，但每个工况都需要多次梯度搜索，远慢于直接模型。它输出的状态权重受先验、代理误差和优化局部极小值影响，**不能与校准后的直接模型概率无条件等价比较**。
若仅用 `--max-cases N` 做试算，直接模型的 `evaluate` 也应使用同一个 `--max-cases N` 和划分，并核对两份报告中的 `case_ids` 一致；完整结论仍应在整个测试集上报告。

### 泛化实验

`splits/topology_k_transfer.json` 将第 k 类拓扑作为目标域。零样本试验可按如下方式在其他拓扑上训练、在目标拓扑上测试，输出路径需与普通插值模型分开：

```powershell
python -m truss_inverse2.cli.train --config .\damage_inverse_framework_2\configs\distribution_gnn.json --split .\damage_inverse_framework_2\splits\topology_6_transfer.json --train-key source_train --val-key source_val --output .\damage_inverse_framework_2\runs\topology_6_zero_shot\best.pt
python -m truss_inverse2.cli.evaluate --checkpoint .\damage_inverse_framework_2\runs\topology_6_zero_shot\best.pt --dataset-root .\test_1\dataset_v2 --split .\damage_inverse_framework_2\splits\topology_6_transfer.json --partition target_test
```

健康基准属于每个测试几何组的可用观测，不作为训练样本混入其他划分；如果实际场景没有同几何健康基准，就不能直接沿用当前 paired 模型。进一步应测试不同载荷、噪声、传感器稀疏性、APDL 参数范围外以及独立实测数据，这些并未由 12,000 个同源模拟工况证明。

## 代码结构与局限

- `src/truss_inverse2/io.py`、`dataset.py`：读取 v2 目录，按 `(structure_type, geometry_group_id)` 匹配健康响应，构造物理杆件图；反向消息边的方向特征取负。
- `models.py`、`forward.py`：两种直接分布模型与可微前向代理。
- `losses.py`、`calibration.py`、`metrics.py`：概率训练、验证集温度校准与阈值无关评估。
- `surrogate_inversion.py`：固定前向网络后的多起点变分搜索。
- `cli/`：数据审查、划分、训练、测试和反演导出。

现有反演 CLI 面向此批带标签的 ANSYS 文件；虽然标签不进入预测特征，尚未提供从无标签现场测量文件直接导入的适配器。离散状态假设仅覆盖 v2 中的截面损失档位；若未来改为杨氏模量退化、混合损伤机制或连续程度，应扩展状态空间或改用连续分布头并重新训练。频率模态可能交换顺序，单纯按频率序号配对会造成假信号，实测应用前需要模态匹配和传感器规范化。
