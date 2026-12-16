# 05　接口与 Gate 2

**交给后续检验的首选为精确可微 FE。** 静力支持多杆候选，模态限已知单杆。七种方法沿用原有权重和分组。此处只新增开发核验，没有训练、重选、访问留出响应或重开终测。

[复核意见与修正](review/README.md) · [Gate 2 判断与三个目标](GATE2.md) · [05 验证及失败](RESULTS.md) · [逐域适用范围](results/applicability.csv) · [七法历史数字](evidence/README.md) · [ANSYS 与 MST](evidence/engineering.md) · [复现回执](results/run.json)

## 一个入口

在项目根目录的 PowerShell 中执行。默认只读，核验 05 的文件摘要、上游封存、分母、物理检查、负例与提交顺序，实际运行一次最小静力示例，核算历史标量和模态存档。使用现有 truss 环境，无需 GPU 或 ANSYS 许可。

```powershell
$python = 'D:\anaconda\envs\truss\python.exe'
& $python -B .\Phase_2\stage_2\05\run.py
```

在命令末尾加 `reproduce` 可重建 05 的名义包、示例和验证表。只更新本目录的派生成果，运行秒数、时间戳及相应摘要会变化。各子任务命令及环境版本在[运行回执](results/run.json)。复算后再次执行默认命令。需要独立复核时，可把本目录连同原有相对路径下的上游资料放在副本中操作。

## 单独调用

进入 `Phase_2/stage_2/05`。运行 `python -B example.py` 或 `python -B example.py 0a`。下面的精确静力示例只需 [gate.py](gate.py)、[records05.py](records05.py)、[配置](design.json)、[名义包](nominal/)、NumPy 和 SciPy。

```python
from gate import nominal_model, forward, Mask, layout, observe, jvp, vjp
import numpy as np
a = nominal_model("dev_C1_S3_01")
mask = Mask(a, layout(a, "sparse"), covariance=np.eye(36)*1e-8, baseline_visible=True)
h = forward(a, "H", {}, "C06")
p = forward(a, "G", {"1035": 0.1}, "C06")
delta = observe(p, mask, baseline=h)
col = jvp(p, {"1035": 1.0}, mask)
gradient = vjp(p, delta, mask)
print(col @ delta, gradient[a.members["1035"]])
dKff, dM, dF = p.matrix_jvp({"1035": 1.0})
```

示例以显示单位计算半平方和，两个内积约为 0.00017609143。真实任务可把 `delta` 换成目标函数对观测的导数。加噪见[示例](example.py)。[模态示例](modal/example.py)可单独运行，名义包也可直接传入 `from modal import solve_modal` 后的 `solve_modal(a.x, "1035", "G", 0.1)`。模态测点是原序全局自由分量的零基下标，跨候选比较先用 `s = candidate.aligned_to(reference)`，再用同一个 `s` 计算观测、JVP 和 VJP。近重根输出见[模态约定](modal/README.md)。

|方法参数|可调用范围|限制|
|---|---|---|
|`FE`|稀疏 LU，u/N/R、观测、候选杆方向 JVP 和全杆伴随 VJP、K/M/F 导数|静力需可逆且平衡。模态用独立精确分支|
|`0a`|冻结 P/130 三直接头，含约束外力修正。支持观测及自身导数|学习结果无模态接口|
|`0b`、`1a`、`1b`|冻结位移头，经同一 u 恢复 N/R，支持观测及自身导数|两种罚项作用于训练。推断时不迭代修正|
|`Classic20`、`Arm2_20`|零初值或 0b 初值，Jacobi PCG，实际展开 20 步求导|提前停止时拒发定步导数。无模态接口|
|`Classic_tol`、`Arm2_tol`|同一平衡方程，容差 10⁻⁶，隐式切线和伴随|仅作近似正演与误差诊断。梯度核验有失败|
|`Classic_tight`、`Arm2_tight`|同方程，容差 10⁻¹²，重算真残差|仅在本次三图开发验证。未计入 04 或宣称加速|

**模型与单位**　`nominal_model` 只接收[登记图](nominal/manifest.json)，可传 `packet` 做逐字段同一性核对。底层 `Model` 供重编号夹具使用。输入 SI，三平移，零位移支承，球和附加质量固定。`p.y` 顺序为自由位移 m、原序拉正轴力 N、约束反力 N。自由和约束下标为 `a.f`、`a.c`，物理编号到下标用 `a.nodes`、`a.members`。`p.K` 为自由块，`p.M` 为全一致质量含节点质量。仅 FE 模态分支用 M。状态绑定名义模型、机制、候选、力、精度、方法和种子，求解记录见 `p.trace`。

**候选与荷载**　同一机制可用杆号字典或原杆序向量，0 ≤ d < 1。H 不接受折减，求健康点方向要明确 M/A/G 并取 d=0。M 降 E，A/G 减 A，仅 G 更新自重。`load_spec` 接受 C06、八基名称、基系数字典如 `{"D":1.0,"W+X":0.6}`、集中力如 `("point","54","Z",-1000.)`。荷载系数在求导时固定。无未知载荷求导、混合机制识别或预应力接口。G 的重力变化只由候选和 D 的系数生成。

**观测**　每行如 `("u","54","Z","mm")` 或 `("N","1035","axial","kN")`，R 限约束自由度。位移可选 m/mm，力可选 N/kN。`mask.points` 计物理点，`len(mask.rows)` 计分量。`full/sparse/u_only/force` 是四种预设。协方差按显示单位和行序给定，`noise_seed` 控制可重复加性高斯噪声，缺省无噪。`baseline_visible` 仅接受 Python 或 NumPy 标量布尔值，缺省关闭，字符串、数字、NaN 和数组均拒收。显式允许健康基线且模型、方法、种子和名义荷载均一致才可求差。转置积使用同一掩码的单位权重回填。固定噪声和基线的导数为零。联测未使用噪声。

## 独立评分和复核顺序

以下三步是完整复算中的联测部分。单跑会更新本地联测回执，之后可用 `run.py reproduce` 同步重建整套记录。

```powershell
& $python -B sealed_scoring.py prepare
& $python -B loop05.py
& $python -B sealed_scoring.py score
```

1. [评分端](sealed_scoring.py)准备私有真值和[公开观测](results/loop/public.npz)，绑定摘要。独立 FE 为乙载造标，甲载沿用既有开发响应。
2. [推断进程](loop05.py)只读允许的名义包、代码、固定权重与公开甲载增量。先落[九个决策](results/loop/steps.csv)，再计算乙载，写入[预测](results/loop/predictions.npz)和[提交记录](results/loop/commit.json)。项目内读入限制用于防误读。交付预测端时排除私有目录、开发诊断表和评分输出。文件摘要与审计钩子不提供对本机特权用户的安全防护。
3. `sealed_scoring()` 检查配置、公开包、决策、预测和真值摘要与先后次序，才生成[评分回执](results/loop/scored/receipt.json)。每次联测用单独的进程，训练和选轮无入口。

核对 03 原始实现可单跑 `arms/check.py`。只读核历史主表用 `evidence/audit.py`，核模态用 `modal/verify.py`，核本轮修正与原结果一致性用 `review/check.py`。分域表由 [domains.py](domains.py)基于已评分标量分组，未调用留出求解器。前四步路径和留出限制见[跟踪表](../../astra_phase2_tracker_v1.0_20261215.md)。
