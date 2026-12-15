# 二维桁架响应反演框架

本工程针对 `test_3/dataset` 的 6000 个 ANSYS 二维桁架算例，完成“结构响应 -> 损伤杆件及损伤率”的数据适配、模型、训练、迁移、评估和代理反演代码。代码默认只读取现有二维数据，不会调用 ANSYS，也不会在安装或检查时自动训练。

## 1. 结论与推荐路线

这批数据适合做损伤反演，但应区分三个问题：

1. **配对反演（推荐先做）**：同一几何组内，损伤工况与健康工况具有完全相同的拓扑、载荷和边界。模型输入健康/当前位移及其差值、健康频率与频率比，输出每根杆的损伤概率和损伤率。该任务信噪比最高，共有 1200 个几何组、6000 个健康/损伤样本。
2. **绝对响应反演**：只输入当前工况的位移和频率，不要求同组健康基准。更接近没有基线的应用，但会更依赖训练分布，且可辨识性弱于配对路线。
3. **正向代理 + 优化反演**：先训练可微代理
   `geometry, boundary, load, candidate_damage -> displacement, frequency`，再冻结代理，对未知损伤向量做多起点、带稀疏先验的梯度优化。这条路线最接近 Whalen 和 Mueller 的图代理思想，也最方便加入先验和物理约束。

建议先比较 `inverse_gnn_paired`、`inverse_edge_mlp_paired` 和 `inverse_gnn_absolute`，确认图消息传递和健康基准各自带来的增益；随后再训练正向代理并做优化反演。

## 2. 数据如何变成图

- 节点：ANSYS 节点/桁架铰结点。
- 物理边：一根 LINK180 杆件。数据中“一根杆 = 一个单元 = 一个损伤标签”，可直接做边级定位。
- 基础节点特征：无量纲坐标、UX/UZ 约束、已知静力荷载。
- 响应节点特征：测点 UX/UZ、测点掩码；配对模式另含健康响应和响应差。
- 基础边特征：无量纲长度和方向余弦。
- 全局响应：前 8 阶无量纲对数频率；配对模式另含对数频率比。
- 输出：每根物理杆的损伤概率，以及位于 `[0, 0.6]` 的损伤率。

位移按

`u* = u E_ref A_ref / (F_ref L_ref)`

无量纲化；频率按

`f* = f L_ref sqrt(rho / E_ref)`

后取对数。坐标以结构包围盒中心平移并除以最大尺度。这样可减弱不同尺寸、荷载和拓扑之间的量纲偏移。

逆模型**刻意不读取**受损后的 `area`、`E`、`damage_type`、`axial_force` 和 `element_modal_energy`。前三者直接或近似暴露标签，后两者通常也不是现实测量输入。正向代理把损伤率作为输入是其任务定义所必需的，不属于泄漏。

## 3. 模型

### EdgeDamageGNN：主逆模型

采用带边特征的 `TransformerConv` 残差块。节点完成消息传递后，对每根物理杆构造与端点顺序无关的表示：

`[h_i+h_j, |h_i-h_j|, h_i*h_j, edge_geometry, global_response]`

再用双头解码器输出定位概率和条件损伤率。损失由加权 BCE、损伤杆 Smooth-L1、全边损伤率误差和弱稀疏正则组成。加权 BCE 用于处理每图仅 0-3 根损伤杆的类别不平衡。

### EdgeMLPBaseline：非图对照

输入、边解码器和损失与主模型一致，但不进行邻域消息传递。若 GNN 没有稳定超过它，说明当前响应特征或数据切分比图拓扑更主导，不能把结果简单归因于 GNN。

### ForwardSurrogate：可微正向代理

把候选边损伤率加入消息边特征，同时预测所有节点位移和前 8 阶频率。固定自由度的位移在网络输出端被硬置零；频率损失包含保持阶次递增的软约束。训练后，`truss-invert` 优化

`J(d) = w_u ||u_hat(d)-u_obs||^2 + w_f ||log f_hat(d)-log f_obs||^2 + lambda_0 sum(1-exp(-d/tau)) + lambda_l R_level(d)`

其中平滑 L0 项鼓励少量损伤杆但不会持续压低大损伤的幅值；可选的 `R_level` 才会把结果拉向现有的 0/0.1/0.2/0.3/0.5 档位，默认权重为 0，以免虚假限制连续损伤泛化。多起点用于缓解非凸性。CSV 会同时写出估计值和合成观测的真值，便于先用 ANSYS 算例验证。

## 4. 防止数据泄漏的切分

绝不能把 6000 个 case 随机逐条切分。同一 `(structure_type, geometry_group_id)` 的五个变体共享几何、编号、载荷和健康基准；逐条随机切分会使测试结果虚高。

`truss-make-splits` 提供：

- `interpolation.json`：每种拓扑内部按完整几何组分层切分。
- `topology_1_transfer.json` 至 `topology_6_transfer.json`：留一拓扑测试，包含 source train/val、少量 target fine-tune/val 和完全未见的 target test。

论文中的基础迁移策略是对目标小样本继续训练全部参数，本工程的 `transfer_strategy="all"` 对应该策略；也可改为 `decoder_only` 或 `last_block` 做消融。

已完成的全量深度审计见 `audit_report.json`：6000 个算例和 1200 个五变体组均完整，组内几何/杆件/荷载一致，所有算例的前 8 阶频率均为正且严格递增。节点数范围 12-40，杆件数范围 21-79。需注意 `dataset_schema.txt` 为空，且 `dataset_manifest.txt` 只有 5999 个非空行；框架因此直接扫描 6000 个 case 目录并读取各表首行，不依赖这两个根目录文件。

## 5. 安装与只读检查

建议使用独立的 Python 3.10-3.12 环境。请根据本机 CUDA 版本先安装 PyTorch，再安装本工程；`torch-geometric` 的当前核心算子通常可直接通过 pip 安装。

从本工作区根目录运行：

```powershell
python -m venv .venv-truss
.\.venv-truss\Scripts\python.exe -m pip install --upgrade pip
.\.venv-truss\Scripts\python.exe -m pip install -e ".\damage_inverse_framework[dev]"
.\.venv-truss\Scripts\Activate.ps1

truss-audit .\test_3\dataset --deep
truss-make-splits .\test_3\dataset .\damage_inverse_framework\splits
```

数据集默认在首个训练 epoch 后缓存为内存中的 PyG 图，避免每个 epoch 重复打开数万份小文件；配置 `cache_in_memory=false` 可降低内存占用。使用多进程 DataLoader 时每个 worker 都有独立缓存，因此默认 `num_workers=0` 更适合当前 6000 个小图。

只做语法和真实数据烟雾测试：

```powershell
.\.venv-truss\Scripts\python.exe -m pytest .\damage_inverse_framework\tests -q
```

## 6. 训练命令（当前未执行）

```powershell
# 推荐的配对边级 GNN
truss-train --config .\damage_inverse_framework\configs\inverse_gnn_paired.json

# 无消息传递对照
truss-train --config .\damage_inverse_framework\configs\inverse_edge_mlp_paired.json

# 不使用健康基准
truss-train --config .\damage_inverse_framework\configs\inverse_gnn_absolute.json

# 位移-only / 频率-only 消融
truss-train --config .\damage_inverse_framework\configs\inverse_gnn_paired_displacement_only.json
truss-train --config .\damage_inverse_framework\configs\inverse_gnn_paired_frequency_only.json

# 正向代理
truss-train --config .\damage_inverse_framework\configs\forward_surrogate.json
```

直接逆模型预测某个合成观测：

```powershell
truss-predict `
  --checkpoint .\damage_inverse_framework\runs\inverse_gnn_paired\best.pt `
  --dataset-root .\test_3\dataset --case-id 6000 `
  --output .\damage_inverse_framework\runs\case_006000_direct.csv
```

用正向代理做稀疏优化反演：

```powershell
truss-invert `
  --checkpoint .\damage_inverse_framework\runs\forward_surrogate\best.pt `
  --dataset-root .\test_3\dataset --case-id 6000 `
  --sensor-fraction 0.5 --restarts 8 --steps 1000 `
  --output .\damage_inverse_framework\runs\case_006000_optimized.csv
```

## 7. 泛化与迁移实验

推荐按以下顺序记录结果，每项至少使用 3-5 个随机种子：

1. **同拓扑新几何**：`interpolation.json` 测试集。
2. **响应模态消融**：分别设置 `include_displacements` / `include_frequencies`，比较位移、频率、联合输入。
3. **健康基准消融**：paired 对比 absolute。
4. **拓扑零样本**：用 `source_train/source_val` 训练，在 `target_test` 直接评估。
5. **拓扑小样本迁移**：目标拓扑暴露 5、10、20 个几何组，比较从头训练、全参数微调、仅解码器微调。
6. **传感器稀疏性**：训练时随机保留 35%-100% 自由节点，测试 100%、50%、25%、10%。
7. **噪声鲁棒性**：配置中的 `displacement_noise_std` 是相对位移 RMS 的高斯噪声，`frequency_noise_std` 是对数频率噪声。
8. **损伤组合外推**：只用单损伤训练、双/三损伤测试；或留出某个损伤率测试。此实验允许共享几何时，必须明确标成“已知几何上的损伤组合外推”，不能与新几何泛化混在一起。

核心指标应至少包括边级 Precision/Recall/F1、整图损伤集合完全正确率、按真实损伤数取 Top-k 的定位召回率和损伤率 MAE。由于健康边远多于损伤边，不能只报告 accuracy。

评估任意分区示例：

```powershell
truss-evaluate `
  --checkpoint .\damage_inverse_framework\runs\inverse_gnn_paired\best.pt `
  --dataset-root .\test_3\dataset `
  --split .\damage_inverse_framework\splits\interpolation.json `
  --partition test
```

传感器/噪声稳健性无需改检查点，可在评估命令后追加 `--sensor-fraction 0.25 --displacement-noise-std 0.02 --frequency-noise-std 0.005`。

留出 6 类拓扑时，先用 `pretrain_source_topologies_1_to_5_template.json` 训练源模型，再用 `transfer_topology_6_template.json` 微调。其他拓扑只需替换 split 路径和输出路径。

## 8. 可辨识性边界

- 静力点位移反演必须知道对应荷载及边界；若荷载未知，荷载缩放与刚度损伤会混淆。
- 在线弹性杆模型中，相同比例的截面积折减和弹性模量折减产生相同的 `EA` 折减，仅靠静力位移/轴力无法区分损伤类型。当前数据默认只用截面损伤，因此本工程预测“等效刚度/截面损伤率”，不虚构类型可辨识性。
- 少量频率是全局量，可能定位出多个等价损伤解；与点位移联合、增加测点、加入振型/MAC 或模态柔度差会更可靠。
- 模态阶次在较大损伤或跨拓扑时可能发生交换。当前仅使用排序频率；若后续加入振型，应先用 MAC 做健康-损伤模态匹配。
- 正向代理反演的精度受代理误差下限限制。必须先在独立测试集验证正向位移/频率误差，再解释优化所得损伤。

## 9. 文件结构

```text
damage_inverse_framework/
  configs/                  四种基础实验和迁移模板
  src/truss_inverse/
    io.py                   APDL 文本与元数据读取
    dataset.py              配对/绝对/正向图数据构造
    splits.py               几何组防泄漏切分
    models/                 Edge-GNN、Edge-MLP、正向代理
    losses.py               反演与正向多任务损失
    metrics.py              类别不平衡友好的定位指标
    training.py             训练、早停、检查点、迁移冻结
    cli/                    审计、切分、训练、评估、预测、优化反演
  tests/test_real_data.py   基于 test_3 的数据与模型烟雾测试
```

本实现吸收了参考文献中三点最适合当前数据的思想：以图直接表示结构并跨拓扑共享参数；从仿真源域预训练后对目标域小样本微调；让真实拓扑和动力响应共同参与损伤定位。它没有照搬固定节点顺序的 CNN，也没有把尚未存在的加速度时程伪装成当前数据输入。

## 10. 文献方法与本实现的对应关系

- **Toward Reusable Surrogate Models**：原文用节点坐标、支座和荷载预测节点位移，并验证跨拓扑全参数微调。本工程保留“任意节点数/拓扑 + 共享消息传递”的核心，将 FeaStNet 更新为支持杆件方向/长度/候选损伤属性的 TransformerConv，并增加边级反演头和频率头。
- **Damage identification of truss bridges based on feature transferable digital twins** 与 **transfer-learning-based structural damage identification...**：支持“仿真源域预训练、少量目标测量微调”的路线。本工程已提供留一拓扑 source/target 划分及全参数/部分参数微调；真正的仿真到实验域适配应等实验数据到位后再加入 MMD/LMMD 或对抗域适配，当前不凭空构造目标域。
- **Phy-GCN**：强调真实连接拓扑和动力约束。本工程使用实际杆件连接、方向和长度做消息边，并硬施加固定自由度零位移、软施加频率阶次约束；这属于轻量物理引导，而不是声称复现其完整质量-阻尼-刚度残差。
- **Structural damage detection framework...**：证明传感器位置图与响应联合建模有价值，但该文输入为振动时程。本数据没有加速度时程，因而当前实现使用节点位移和全局模态频率，不伪造时序输入。
- **CNN-BiLSTM 空间钢桁架方法**：其输入为 FRF；现有 APDL 数据没有阻尼和 FRF，因此只把它作为未来获得 FRF 后的时频基线，而不作为当前主模型。
