# 二维桁架 ANSYS 数据生成 v2

代码：`Truss_GNN_Dataset_Generator_Enhanced_v2.inp`。原版 `.inp` 与 `test_3/dataset` 不会被修改；v2 输出到运行目录下的 `dataset_v2/`。

## 设计与边界

- 6 种原有二维拓扑和 4 种尺寸档保持不变；一个几何组包含 8 个算例：1 个健康、3 个单杆、2 个双杆、2 个三杆。8 个算例共用几何、支座和荷载。
- 单杆位置按“拓扑 × 尺寸档”轮转。默认每种拓扑 200 个几何组，即 `CASES_PER_TYPE=1600`，总计 9600 例；按当前种子和拓扑，理论排程覆盖全部 24 个拓扑尺寸档的所有杆号。这个覆盖是生成规则的计算结果，并不等同于 9600 例已全部完成有限元求解。
- 双杆分别生成有公共节点和无公共节点的组合；三杆包括全连通、两两分散，以及“两杆相邻 + 第三杆远离”的混合组合（变体 8 按组号奇偶交替）。每次从独立随机起点遍历候选杆件，不再按固定编号间隔 `+7` 选杆。
- 截面损伤档位为 5%、10%、15%、20%、30%、40%、50%；默认仍只启用截面折减（`DAMAGE_MODEL_MODE=1`）。另外两种材料/混合模式保留兼容，但建议先做单一损伤机理的反演。
- 每组随机选 1–3 个不同荷载节点，桥架竖向荷载连续分布于 20–100 N，塔架水平荷载绝对值连续分布于 10–100 N；同组健康/损伤荷载严格相同。

这些设计提高**已有六类拓扑内部**的损伤位置、组合、程度和荷载多样性；它们不能证明跨全新拓扑、真实测量噪声、不同边界条件或任意多根损伤的泛化。

## 运行与校验

建议用英文路径作为 MAPDL 工作目录；本次测试使用 ANSYS 2021 R2 的 Windows 批处理模式。先在 `.inp` 顶部选择 `END_CASE`：`48` 是每种拓扑 1 个完整八例组的快速测试，`384` 是每种拓扑 8 个完整组、覆盖 24 个尺寸档的扩展测试，`0` 是默认完整 9600 例。若改动 `CASES_PER_TYPE`，必须是 8 的倍数；正式运行前请确认 `END_CASE=0`。

分段续跑时保持全部配置和随机种子不变，先运行 `START_CASE=1, END_CASE=48`，再在**同一工作目录**运行 `START_CASE=49, END_CASE=96` 等连续区间；v2 会保留已有 manifest 并追加新行。`START_CASE=1` 遇到已有 `dataset_v2/dataset_manifest.txt` 会拒绝覆盖。不要跳号、重叠区间或在续跑时修改生成参数；每段结束后运行验证器，最终整套数据需按总例数再次验证。

在 VS Code PowerShell 终端中，进入放置 v2 `.inp` 的英文工作目录后运行：

```powershell
& 'D:\Program Files\ANSYS Inc\v212\ansys\bin\winx64\ANSYS212.exe' -b -j truss_v2 -np 2 -i Truss_GNN_Dataset_Generator_Enhanced_v2.inp -o truss_v2.out
```

回到本仓库目录验证导出文件（修改路径为实际工作目录）：

```powershell
python .\validate_truss_v2.py 'D:\truss_v2_run\dataset_v2' --expected-cases 9600
```

验证器检查：manifest/文件数量、有限数值与正频率、损伤标签与实际面积/弹性模量的一致性、杆号唯一性、相邻/分散组合规则、同组几何与荷载配对一致性，并汇总单杆位置覆盖等统计。短测把 `--expected-cases` 改为 48 或 384。

## 后续反演使用提醒

从 `dataset_v2/` 构造训练/验证/测试集时，必须按 `(type, group)` 整组切分，不能把健康组和同组损伤例分到不同集合。模型输入只应包括部署时已知的结构几何、名义材料、边界、荷载和可测响应；`damage_label.txt`、`element_response.txt` 中的真实受损面积、模量、损伤率、内力仅供监督或质量检查，不能当成反演输入。不同严重度或成员覆盖更充分的实验可在独立工作目录提高 `CASES_PER_TYPE`（例如 3200/类型、共 19200 例）；不要直接覆盖已有数据。

现有反演框架的案例读取器和分组逻辑可读取这些表头，但 `damage_inverse_framework/src/truss_inverse/cli/audit_data.py` 明确写死了旧版 5 个变体，因此它不能直接审计 v2；请用此处的 `validate_truss_v2.py`。正式把 v2 作为训练输入前，还需要重新生成分组划分，并核查所有依赖旧数据分布的评估设定。

小样本运行通过，只说明命令流和标签导出正常；对损伤的可辨识性及模型反演精度仍要另做物理基线、分组测试和噪声/测点实验。

## 本机验证记录（2026-09-16）

- ANSYS Mechanical APDL 2021 R2，批处理静力 + 前 8 阶模态；最终 v2 逻辑用 `END_CASE=96` 跑了 96 例、12 个八例组，覆盖六种拓扑、组号奇偶两种三杆变体 8。求解日志 0 警告、0 错误；`validate_truss_v2.py --expected-cases 96` 通过。正式文件相对已测副本只把 `END_CASE=96` 恢复为 `0`，并改进了烟测注释。
- 增加混合三杆模式前，另用 `END_CASE=384` 跑过 384 例、48 个八例组，覆盖全部 24 个“拓扑 × 尺寸档”；同样 0 警告、0 错误，验证器按该旧版 schema 检查通过。这个测试补充了尺寸覆盖证据，但不能代替对最终版本完整 9600 例的运行。
- 默认 200 组/拓扑的单杆轮换排程经独立计算，全部 24 个尺寸档都覆盖各自所有杆件。**完整 9600 例尚未生成，也没有开始模型训练。**
- 续跑逻辑另经 `1–48`、`49–96` 两段实际求解测试：manifest 最终为 1 个表头 + 96 条记录，验证器通过；尝试再次从 `START_CASE=1` 启动时命令流主动退出，manifest 保持不变。注意这个保护使用 APDL 提示消息，批处理进程仍可能返回退出码 0，应检查日志与 manifest/验证器结果。

APDL 命令依据：[参数函数 `NINT`](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_apdl/Hlp_P_APDL3_9.html)、[文件存在查询 `/INQUIRE`](https://ansyshelp.ansys.com/public/Views/Secured/corp/v252/en/ans_cmd/Hlp_C_INQUIRE.html)、[文件追加 `*CFOPEN`](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_CFOPEN.html)。
