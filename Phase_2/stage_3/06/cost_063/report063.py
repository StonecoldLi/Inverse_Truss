"""Render 06.3 evidence directly from checked files, without inference or fitting."""
from kernels063 import *
names=dict(lu='稀疏 LU',direct='B11-S',hard='硬恢复',potential='势能版')
task=dict(c06='C06',all='30 组合')
grid=read(P/'cost_grid.csv')
summary=read(P/'accuracy/summary.csv')
timing=read(P/'timing_summary.csv')
env=read(P/'accuracy/envelopes.csv')
rows=[]
def paragraph(s):
    rows.append(s.strip()+'\n')
def show(head,data):
    assert all(len(row)==len(head) for row in data)
    lines=[head,['---']+['---:']*(len(head)-1),*data]
    paragraph('\n'.join('|'+'|'.join(map(str,row))+'|' for row in lines))
def get(a,**kw):
    r,=[r for r in a if all(r[k]==str(v) for k,v in kw.items())]
    return r
def pct(a):
    z=float(a)
    return f'{z:.4%}' if abs(z)>1e-9 else f'{z*100:.2e}%'
paragraph("""# 06.3　七张开发图的正演精度与端到端耗时

**单个 C06 直接求解，固定结构的 30 组合优先用 LU 求 8 基再组合。** 在本机的七张图上，固定结构后这两条路径的请求耗时中位数分别为 1.257 和 2.661 ms。前者只求一个右端，后者在每次请求中重新求出八个基载响应。两条物理路径的 30 组合均有 210/210 个图载通过三通道联合参考线。三种学习方法分别为 0/630，缺少同精度加速证据。

本节只描述健康结构线弹性静力正演的开发样板。样本、精度与计时分别见[七图名册](cost_063/input_manifest.csv)、[逐键评分](cost_063/accuracy/cases.csv)、[计时原始记录](timing.csv)和[精度与时间对照表](cost_063/cost_grid.csv)。不据此改选模型或作跨族推断。

## 精度与失败

每个请求和路线分别计算。以 02 开发视图为参考，u 只取自由分量，N 保持端序和拉压号，R 只取约束分量。误差用差向量二范数除以真值范数与底限的较大值，底限依次为 10⁻¹² m、10⁻⁶ N、1 N。E 为三通道等权均值。相对误差≤2% 要求真值范数严格大于底限。单通道联合还须 R²≥0.99。三通道联合要求三者同时通过。仅作研究参考。

同图载的两条路线、LU 及三个模型的三种子全部有效才进入连续比较。7 图×30 载为 210 个唯一键，其中 7 个 C06 同时测单载。每路线 LU 分母为 7 和 210，各模型分母为 21 和 630。共 2×(7+210)×(1+3×3)=4,340 条评分行，全部共同成功，新增失败、近零和未定义 R² 均为 0。先图内均值再等权汇总母图，11、29、47 分列后求均值，命中数合计。每形态与尺度格仅一张母图，保留原值，不重抽区间。

下表为直接按请求加载的结果。两路线最大通道向量相对差 3.681×10⁻¹⁴，C06 单独求与批内求最大差 1.549×10⁻¹⁴。平衡列为自由残差范数与自由外力范数之比。图级 P95 取各图平均 E 的分位数后跨种子平均。""")
data=[]
for w,m in product(works,methods):
    r=get(summary,work=w,method=m,route='full',seed='0' if m=='lu' else 'mean')
    data.append([task[w]+' · '+names[m],*[pct(r[k]) for k in ('E_mean','u_mean','N_mean','R_mean','E_graph_P95')],
                 '%.4g'%float(r['equil_mean']),'/'.join(r[q+'_joint'] for q in Q),r['all_joint']+'/'+r['planned']])
show(['请求与方法','E','u','N','R','图级 P95','平衡','u/N/R 各自联合数','三通道联合'],data)
paragraph("""[按图、种子及路线](cost_063/accuracy/by_graph.csv)与[按方法汇总](cost_063/accuracy/summary.csv)同时列出中位数、P95、原单位 RMSE 及两条参考线的分别和联合通过数。[逐图配对差](cost_063/accuracy/paired.csv)用参照误差减候选误差。相对改善不以近零的 LU 误差为分母。下表列 30 组合的图均 E 和固定结构下的每请求毫秒数。耗时均用各方法的在线八基路径，精度跨三种子，计时固定 11。""")
data=[]
for r in read(P/'input_manifest.csv'):
    block=[get(timing,tag=r['tag'],method=m,work='all',route='basis',cache='fixed') for m in methods]
    data.append([r['tag'],r['bars'],*[pct(z['E_all_seeds']) for z in block[1:]],*['%.3f'%float(z['median_ms']) for z in block]])
show(['开发图','杆数','直接 E','硬恢复 E','势能 E','LU ms','直接 ms','硬恢复 ms','势能 ms'],data)
paragraph("""**失败例和力学限制。** 30 组合中，直接头在 C1 S5 的 C19、种子 29 上 E 为 35.10%，轴力误差 48.82%。硬恢复在 F1 S5 的 C09、种子 47 上轴力误差 141.97%。C2 S5 的图均 E 从硬恢复 80.03% 升至势能版 81.94%。两种耦合预测都按位移回算 N 与 R，相容性差异最大 9.47×10⁻¹⁵。势能版自由残差仍为自由外力的 43.12 倍。保留 FE 参照及 06.2 原 D 判断。七图无法替代原 18 图主判。

**关键杆和包络。** 竖向位移取绝对峰值处的有符号量，按 FE 轴力绝对值取前 5% 并向上取整，等值按存档杆序。30 组合按拉、压方向分别检查 FE 极值为正的杆，控制组合允许在 max(10⁻⁶ N, 10⁻⁸×极值绝对值) 内并列，预测须同号。极值位置允许受数值并列影响。见[关键杆有符号误差](cost_063/accuracy/critical/)、[逐杆包络](cost_063/accuracy/members/)及[控制命中](cost_063/accuracy/envelopes.csv)。逐杆明细只存 30 组合直接路径，两个路线均计分。下表百分比先按图计算再平均，括号为原始计数，分母为有效杆方向与种子，不能当作独立样本。""")
data=[]
for m in methods:
    r=get(summary,work='all',method=m,route='full',seed=0 if m=='lu' else 'mean')
    a=[names[m],'%.4g'%float(r['critical_MAE_mean'])]
    for sign in ('tension','compression'):
        records=[z for z in env if z['route']=='full' and z['method']==m and z['sign']==sign]
        a.append('{:.2%}（{}/{}）'.format(np.mean([float(z['control_rate']) for z in records]),
            sum(int(z['control_hits']) for z in records),sum(int(z['eligible']) for z in records)))
    data.append(a)
show(['30 组合','关键杆 MAE / N','拉力控制命中','压力控制命中'],data)
paragraph("""## 时间比较

每行覆盖 7 图。首请求为每图首次调用的跨图中位数。正式列先取每图 20 次的中位数，再取七图中位数。尾部列对每图 20 次取 P95，再取七图中位数。单位均为 ms/请求，30 组合一批返回 30 组 u、N、R。首请求单列，5 次预热不计入正式统计。""")
data=[]
for r in grid:
    data.append([task[r['work']]+' · '+names[r['method']], '8→'+('1' if r['work']=='c06' else '30') if r['route']=='basis' else ('1' if r['work']=='c06' else '30'),
                 *['%.3f'%float(r[k]) for k in ('cold_first_ms','cold_median_ms','fixed_first_ms','fixed_median_ms','fixed_p95_ms')]])
show(['请求与方法','右端→输出','无缓存首请求','无缓存正式','建缓存首请求','复用正式','复用 P95'],data)
paragraph("""固定结构时，7/7 图的 C06 用一个右端的 LU 时间较短，7/7 图的 30 组合用八基 LU 时间较短。无缓存时，30 组合有 6/7 图的八基 LU 时间较短。F1 S1 是例外，两条路径分别为 5.60 ms（八基）和 5.20 ms（全量）。由此不能把固定结构的时间套用到每次都换图的场景。

### 每批工作和计时边界

- [设备和线程](cost_063/device.json)为 i7-12700H，Windows，Python 3.10.21、NumPy 2.2.6、SciPy 1.15.3，CPU FP64。单进程固定逻辑 CPU 2，两套 OpenBLAS 运行时均核为一线程。无 GPU 调用，设备间传输为 0。模型以种子 11 为统一计时样板，三种子的结构和计算形状相同，未实测另两种子的时间。
- 每图 4 方法×2 请求×2 路径×2 缓存方式，独立保留 16 个固定缓存。每一轮以 6300 加图序号为随机种子生成的序列交错运行 32 个配置。共 224 次首请求、1,120 次预热和 4,480 次正式计时。逐次计时后比对输出摘要，5,824/5,824 与相应预测完全相同。正式请求 1,120 批 LU 共 13,160 个右端、560 次分解，模型 3,360 批不分解。首请求和预热另有 56 和 140 次分解，计时日志共 756 次。独立精度预测另有 28 批 LU、329 个右端、28 次分解。接口探针在正式进程外另有 2 次分解。[进程记录](cost_063/run_receipt.json)的工作集峰值 507.05 MiB 含所有并存缓存。
- 从查找结构开始，含文件读取和反序列化、必要的构图或组装分解、前向求解、恢复和组合，计至主存得到完整输出。无缓存每次重新读取几何、权重并新建算子。固定缓存首请求含创建成本，此后只复用几何、LU 因子或静态图、权重及所需恢复算子。每次重读该路径的力文件，八基文件含系数表，C06 取第 6 行。未清空系统文件缓存。首请求指进程内空应用缓存，不计启动解释器、导入、输入预制、输出落盘、校验、日志及销毁缓存。
- 刚度采用约束消元。B 为杆轴向相对位移矩阵，Aₙ=diag(EA/L)Bf。每次构建结构时 LU 对 BfᵀAₙ 只分解一次，SuperLU 对称模式、MMD_AT_PLUS_A、主元阈值 0、无均衡。每批一次 solve，右端数为 1、30 或 8。复用请求分解 0 次。LU 与耦合方法统一用 N=Aₙu、R=BcᵀN−Fc。B11-S 直接头在推理内输出三通道并减 Fc。八基路线对在线求出的三通道逐一左乘系数矩阵。
- 模型缓存全局基、16 组四层单跳传播的静态矩阵。局部力传播、门控、读出在每次请求内重算。按有向端点排序构造 4×4 块并转 CSR。对原 03 与 06 代码、端点回算和路线逐一核验，见[预测校验](cost_063/prediction_checks.csv)。缓存中无荷载响应、模型输出或监督统计。固定训练参数为 S、H+、130 图、20k 步、索引 199，硬恢复 λ=0，势能版 λ=0.001。

[分项表](cost_063/timing_summary.csv)列出每图每路径的均值、中位数、P95、每响应时间、实际分解次数与对应精度。以下为 F1 S5 的八基转 30 组合，按正式 20 次取均值，单位 ms。I/O 已合并几何、权重和载荷。组装含计算 EA/L。查找与少量调度开销在总计内，setup 是构建区间，不能与其子项再相加。""")
data=[]
for m,c in product(methods,('cold','fixed')):
    r=get(timing,tag='dev_F1_S5_01',method=m,work='all',route='basis',cache=c)
    data.append([names[m]+(' · 无缓存' if c=='cold' else ' · 复用'),
         *['%.3f'%float(r['mean_'+k+'_ms']) for k in ['io','assembly','factor','graph','solve','infer','recovery','combine']],
         '%.3f'%float(r['mean_ms'])])
show(['F1 S5','I/O','组装','分解','构图','求解','推理','恢复','组合','总计'],data)
paragraph("""## 一次性成本与摊销

[输入预制](cost_063/input_prep.csv)首次共 907.343 ms，含共享准备 3.734 ms，以及七图读取、对齐、核验、写盘和摘要。28 个文件共 5,802,588 字节，含两种工作量与两条路线，不能按单次请求重复收费。[部署表](cost_063/deploy.csv)从 06.2 权重登记表逐项验签，直接头回溯 04 首选路径。仅提取固定轮数值参数，九份合计 176.409 ms。trained_here 字段沿用 06.2 的来源标记。06.3 新增更新 0 次。

[历史成本账](cost_063/training_ledger.csv)复用[原训练明细](energy_062/training_costs.csv)。累计作业含少量管理开销。池墙时另含启动、读缓存、验证和落盘。最后一列为示例，只把种子 11 的一次正式作业均摊到 1,000 次同模型请求。""")
data=[]
for r in read(P/'training_ledger.csv')[1:]:
    data.append([names[r['method']],*['%.3f'%float(r[k]) if r[k] else '未记录' for k in
                ['training_sum_s','validation_sum_s','job_sum_s','pool_wall_s','convert11_ms','job11_s']]])
show(['方法','三次训练累计 s','验证累计 s','作业累计 s','三进程墙时 s','提取 11 / ms','训练摊销 ms/请求'],data)
paragraph("""[03 资源小试](../03/resource_review.csv)用合成目标、16 载、零更新，不能代替在线请求。[03 作业账](../03/timing_ledger.csv)未记录 B11 独立池墙时。直接头与硬恢复监督统计的完整预处理墙时缺失，未补估。06.2 另有势能统计预处理 2.197+11.996 s 和顺序筛选 9.869 s。跨次历史耗时受实现和运行负载影响。

[摊销表](cost_063/amortization.csv)按同一图、同一请求类型的 1、20、1,000 和 10,000 次情景计算。每请求在线均摊为（实测首请求＋后续次数×正式均值）除以请求次数。另列种子 11 作业、权重提取和逐图预制各自的均摊。多图部署应按模型总调用次数分摊训练和提取，输入按图分摊，共享准备只收一次。这些情景未包含全部历史训练库生产成本，不能据此声称全流程加速。

## 输入和复核入口

[基载](cost_063/basis_checks.csv)按健康态、母图、节点和杆件 ID、端序、xyz 及自由与约束位置对齐。D=C01 与四向风取 02 输入并与旧健康输入逐项核同，Lr、S_half、S_full 只取旧开发 main_x。按[原系数表](../../stage_2/02/coefficients.csv)检查全部 30 个[组合](cost_063/combo_checks.csv)，完整力最大分量差 1.819×10⁻¹² N。[35 组检查](cost_063/input_tests.csv)含错序、重复 ID、反向风、漏约束载与错组合。

离线评分只在预测落盘后读取七图参考。实际先完成独立预测和评分核验，再由计时进程核通过标记并只比较预测摘要。03 直接头 630 个重合键和 06.2 三臂各 270 个重合键的归一化复核差最大 3.443×10⁻¹⁵。[评分核验](cost_063/accuracy/checks.json)和[回放检查](cost_063/accuracy/replay.csv)可复查。复现命令及分流见 [RESULTS.md](RESULTS.md)。""")
save('accuracy_cost.md',('\n'.join(rows)).encode('utf-8'))

